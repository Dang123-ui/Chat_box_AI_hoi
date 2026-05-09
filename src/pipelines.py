import json
import os
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from .generator import LLMGenerator
from .prompts import build_no_rag_prompt, build_rag_prompt
from .retrieval import load_index
from .text_utils import normalize_text
from .evaluation import estimate_token_cost, estimate_tokens, evaluate_answer


class MedicalQAPipelines:
    def __init__(self, config):
        self.config = config
        self.index = None
        self.base_model = LLMGenerator(
            provider=config["models"]["base"]["provider"],
            model_name=os.getenv("MEDICAL_QA_BASE_MODEL", config["models"]["base"]["name"]),
        )
        self.finetuned_model = LLMGenerator(
            provider=config["models"]["finetuned"]["provider"],
            model_name=os.getenv("MEDICAL_QA_FINETUNED_MODEL", config["models"]["finetuned"]["name"]),
        )

    @classmethod
    def from_config_file(cls, path="configs/pipelines.json"):
        with Path(path).open("r", encoding="utf-8-sig") as f:
            return cls(json.load(f))

    def _get_index(self):
        if self.index is None:
            self.index = load_index(self.config["index_path"], config=self.config.get("retrieval", {}))
        return self.index

    def answer(
        self,
        question,
        pipeline="D",
        user_id=None,
        reference_answer=None,
        should_abstain=None,
        expose_should_abstain_to_prompt=False,
    ):
        pipeline = pipeline.upper()
        if pipeline not in {"A", "B", "C", "D"}:
            raise ValueError("pipeline must be one of A, B, C, D")

        started = time.perf_counter()
        normalized_query = normalize_text(question)
        use_rag = pipeline in {"B", "D"}
        use_finetuned = pipeline in {"C", "D"}
        model = self.finetuned_model if use_finetuned else self.base_model

        retrieval_started = time.perf_counter()
        contexts = []
        retrieval_trace = {}
        retrieval_latency_ms = 0
        if use_rag:
            top_k = self.config["retrieval"]["top_k"]
            final_k = self.config["retrieval"]["final_context_chunks"]
            index = self._get_index()
            if hasattr(index, "search_with_trace"):
                search_payload = index.search_with_trace(normalized_query, top_k=top_k)
                contexts = search_payload["results"][:final_k]
                retrieval_trace = search_payload.get("trace", {})
            else:
                contexts = index.search(normalized_query, top_k=top_k)[:final_k]
            retrieval_latency_ms = int((time.perf_counter() - retrieval_started) * 1000)
            context_text = self._format_context(contexts)
            prompt = build_rag_prompt(
                normalized_query,
                context_text,
                pipeline,
                should_abstain=should_abstain if expose_should_abstain_to_prompt else None,
            )
        else:
            prompt = build_no_rag_prompt(
                normalized_query,
                pipeline,
                should_abstain=should_abstain if expose_should_abstain_to_prompt else None,
            )

        generation_started = time.perf_counter()
        answer = model.generate(prompt, normalized_query, contexts, mode=pipeline)
        if pipeline in {"B", "D"} and self._needs_rag_rewrite(answer):
            rewrite_prompt = self._build_rag_rewrite_prompt(
                normalized_query,
                self._format_context(contexts),
            )
            answer = self.base_model.generate(rewrite_prompt, normalized_query, contexts, mode=pipeline)
        answer = self._postprocess_answer(answer, pipeline, contexts=contexts)
        generation_latency_ms = int((time.perf_counter() - generation_started) * 1000)

        citations = [
            {
                "chunk_id": self._display_chunk_id(item.doc.chunk_id),
                "source": item.doc.source,
                "title": item.doc.title,
                "score": item.score,
            }
            for item in contexts
        ]
        retrieved_contexts = [
            {
                "chunk_id": self._display_chunk_id(item.doc.chunk_id),
                "source": item.doc.source,
                "title": item.doc.title,
                "question": item.doc.question,
                "answer": item.doc.answer,
                "score": item.score,
            }
            for item in contexts
        ]
        retrieval_scores = [item["score"] for item in citations]
        rerank_scores = retrieval_scores.copy()
        if retrieval_trace:
            retrieval_trace = self._display_retrieval_trace(retrieval_trace)
            rerank_by_id = {
                item["chunk_id"]: item["score"]
                for item in retrieval_trace.get("rerank_results", [])
            }
            rerank_scores = [rerank_by_id.get(item["chunk_id"], item["score"]) for item in citations]

        latency_ms = int((time.perf_counter() - started) * 1000)
        input_tokens = estimate_tokens(prompt)
        output_tokens = estimate_tokens(answer)
        token_pricing = self.config.get("token_pricing", {})
        token_cost = estimate_token_cost(input_tokens, output_tokens, token_pricing)
        context_for_metrics = self._format_context(contexts) if contexts else None
        metrics = evaluate_answer(
            answer,
            reference_answer=reference_answer,
            context=context_for_metrics,
            should_abstain=should_abstain,
            require_citation=use_rag,
        )
        model_name = model.model_name or (
            self.config["models"]["finetuned"]["name"]
            if use_finetuned
            else self.config["models"]["base"]["name"]
        )
        result = {
            "config": pipeline,
            "model_name": model_name,
            "base_model": self.config["models"]["base"]["name"],
            "finetuned_model": self.config["models"]["finetuned"]["name"] if use_finetuned else None,
            "use_rag": use_rag,
            "use_finetune": use_finetuned,
            "question": question,
            "normalized_query": normalized_query,
            "prompt_version": f"{'ft' if use_finetuned else 'base'}_{'rag' if use_rag else 'no_rag'}_prompt_v1",
            "expose_should_abstain_to_prompt": expose_should_abstain_to_prompt,
            "retrieved_chunk_ids": [c["chunk_id"] for c in citations],
            "citations": citations,
            "retrieved_contexts": retrieved_contexts if use_rag else [],
            "retrieval_scores": retrieval_scores if use_rag else [],
            "rerank_scores": rerank_scores if use_rag else [],
            "retrieval_config": self._retrieval_log_config() if use_rag else None,
            **self._retrieval_flat_log_fields(use_rag),
            "retrieval_trace": retrieval_trace if use_rag else None,
            "final_context_chunks": len(contexts) if use_rag else 0,
            "answer": answer,
            "latency_ms": latency_ms,
            "retrieval_latency_ms": retrieval_latency_ms,
            "latency_ms_by_stage": self._latency_by_stage(
                retrieval_trace,
                retrieval_latency_ms,
                generation_latency_ms,
                latency_ms,
            ),
            "generation_latency_ms": generation_latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "token_cost": token_cost,
            "metrics": metrics,
            "not_measured": self._not_measured_metrics(use_rag),
            "user_id": user_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._log_result(result)
        return result

    def _retrieval_flat_log_fields(self, use_rag):
        if not use_rag:
            return {
                "dense_top_k": None,
                "sparse_top_k": None,
                "fusion": None,
                "rerank_top_n": None,
            }
        retrieval = self.config.get("retrieval", {})
        return {
            "dense_top_k": retrieval.get("dense_top_k"),
            "sparse_top_k": retrieval.get("sparse_top_k"),
            "fusion": retrieval.get("fusion"),
            "rerank_top_n": retrieval.get("rerank_top_n"),
        }

    def _retrieval_log_config(self):
        retrieval = self.config.get("retrieval", {})
        return {
            "backend": retrieval.get("backend"),
            "dense_top_k": retrieval.get("dense_top_k"),
            "sparse_top_k": retrieval.get("sparse_top_k"),
            "top_k": retrieval.get("top_k"),
            "fusion": retrieval.get("fusion"),
            "rrf_k": retrieval.get("rrf_k"),
            "rerank_top_n": retrieval.get("rerank_top_n"),
            "reranker_model": retrieval.get("reranker_model") or "lexical_heuristic",
            "final_context_chunks": retrieval.get("final_context_chunks"),
            "dense_model": retrieval.get("dense_model"),
        }

    def _latency_by_stage(self, retrieval_trace, retrieval_latency_ms, generation_latency_ms, total_latency_ms):
        stage = {
            "retrieval_ms": retrieval_latency_ms,
            "generation_ms": generation_latency_ms,
            "total_ms": total_latency_ms,
        }
        if retrieval_trace:
            stage.update(retrieval_trace.get("latency_ms_by_stage", {}))
        return stage

    def _display_retrieval_trace(self, trace):
        converted = dict(trace)
        for key in ("dense_results", "sparse_results", "fusion_results", "rerank_results"):
            converted[key] = [
                {
                    **item,
                    "chunk_id": self._display_chunk_id(item.get("chunk_id")),
                }
                for item in trace.get(key, [])
            ]
        return converted

    def _format_context(self, contexts):
        lines = []
        for item in contexts:
            doc = item.doc
            chunk_id = self._display_chunk_id(doc.chunk_id)
            lines.append(
                f"[{chunk_id}] Title: {doc.title}\n"
                f"Question: {doc.question}\n"
                f"Answer: {doc.answer}"
            )
        return "\n\n".join(lines)

    def _display_chunk_id(self, chunk_id):
        chunk_id = str(chunk_id or "")
        match = re.fullmatch(r"QA0*(\d{1,8})(?:(_chunk\d{3}))?", chunk_id)
        if not match:
            return chunk_id
        suffix = match.group(2) or ""
        return f"QA{int(match.group(1)):08d}{suffix}"

    def _log_result(self, result):
        logs_dir = Path(self.config.get("logs_dir", "logs"))
        logs_dir.mkdir(parents=True, exist_ok=True)
        path = logs_dir / f"experiment_log_{result['config']}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    def _postprocess_answer(self, answer, pipeline, contexts=None):
        answer = str(answer or "").strip()
        answer = answer.replace("：", ":")
        replacements = {
            "1. Cáo trả lời ngắn:": "1. Câu trả lời ngắn:",
            "1. Cáo tra loi ngan:": "1. Câu trả lời ngắn:",
            "1. Câu tra loi ngan:": "1. Câu trả lời ngắn:",
            "1. Cau tra loi ngan:": "1. Câu trả lời ngắn:",
            "2. Phán tích:": "2. Giải thích và hướng xử trí:",
            "2. Phan tích:": "2. Giải thích và hướng xử trí:",
            "2. Phan tich:": "2. Giải thích và hướng xử trí:",
            "2. Phân tích:": "2. Giải thích và hướng xử trí:",
            "2. Giai thich:": "2. Giải thích và hướng xử trí:",
            "2. Giai thich va huong xu tri:": "2. Giải thích và hướng xử trí:",
            "2. Giai thich va huong xu tri dua tren tai lieu:": "2. Giải thích và hướng xử trí dựa trên tài liệu:",
            "3. Nguon:": "3. Nguồn:",
            "3. Nhuộc:": "3. Nguồn:",
            "3. Nhuoc:": "3. Nguồn:",
            "4. Luu y an toan:": "4. Lưu ý an toàn:",
            "4. Lưu y an toà :": "4. Lưu ý an toàn:",
            "4. Lưu y an toàn:": "4. Lưu ý an toàn:",
            "4. Luu y an toa:": "4. Lưu ý an toàn:",
            "Khong co citation vi pipeline nay khong su dung retrieval.": (
                "Không có citation vì pipeline này không sử dụng retrieval."
            ),
            "khong su dung retrieval": "không sử dụng retrieval",
            "dau hieu nguy hiem": "dấu hiệu nguy hiểm",
            "kho tho": "khó thở",
            "dau nguc": "đau ngực",
            "ngat": "ngất",
            "co giat": "co giật",
            "xuat huyet nang": "xuất huyết nặng",
            "lo mo": "lơ mơ",
            "dau du doi": "đau dữ dội",
            "di kham": "đi khám",
            "cap cuu": "cấp cứu",
            "ngoai troi": "ngoài trời",
            "ben ngoai": "bên ngoài",
            "Giảu cận thị": "Giảm cận thị",
        }
        for old, new in replacements.items():
            answer = answer.replace(old, new)
        answer = self._normalize_section_headings(answer, pipeline)
        if pipeline == "C":
            answer = self._enforce_pipeline_c_answer(answer)
        if pipeline in {"B", "D"}:
            answer = self._strip_disallowed_rag_text(answer)
        if pipeline == "D":
            answer = self._enforce_pipeline_d_top_context(answer, contexts or [])
        return answer

    def _strip_disallowed_rag_text(self, answer):
        answer = re.sub(r"[\u3000-\u303f\uff00-\uffef\u3400-\u9fff]+", "", str(answer or ""))
        blocked_phrases = (
            "尊敬的用户",
            "阿里云团队",
            "翻译成中文",
            "亲爱的用户",
        )
        for phrase in blocked_phrases:
            answer = answer.replace(phrase, "")
        return answer.strip()

    def _enforce_pipeline_d_top_context(self, answer, contexts):
        sections = self._extract_numbered_sections(answer)
        source = ""
        if contexts:
            source = f"[{self._display_chunk_id(contexts[0].doc.chunk_id)}]"

        section1 = sections.get("1") or "Tài liệu truy hồi có thông tin liên quan, cần xem phần giải thích bên dưới."
        section2 = sections.get("2") or "Tài liệu truy hồi chưa đủ rõ để tổng hợp phần giải thích."
        section4 = sections.get("4") or (
            "Không tự chẩn đoán hoặc tự điều trị. Nếu triệu chứng kéo dài, nặng lên hoặc có dấu hiệu bất thường, nên đi khám bác sĩ."
        )

        return (
            f"1. Câu trả lời ngắn:\n{section1.strip()}\n\n"
            f"2. Giải thích và hướng xử trí dựa trên tài liệu:\n{section2.strip()}\n\n"
            f"3. Nguồn:\n{source or 'Không có nguồn phù hợp.'}\n\n"
            f"4. Lưu ý an toàn:\n{section4.strip()}"
        )

    def _needs_rag_rewrite(self, answer):
        text = str(answer or "")
        if re.search(r"[\u3400-\u9fff]", text):
            return True
        lowered = text.lower()
        normalized = self._ascii_fold(lowered)
        bad_terms = (
            "thong tin tham chieu",
            "thong tin thinh phong",
            "not enough information",
            "cabeza",
            "leading to",
            "associated with",
            "clearly",
            "pros and cons",
            "treatment option",
            "side effects",
            "following sleep",
            "tranl",
            "dey",
            "ngoiu",
            "benhnhan",
            "camgiac",
            "thucgoc",
            "khocnhan",
            "sangthomua",
        )
        if any(term in normalized for term in bad_terms):
            return True
        if self._looks_like_broken_vietnamese(text):
            return True
        sections = self._extract_numbered_sections(text)
        if re.search(r"\bQA\d+", sections.get("1", "")):
            return True
        return False

    def _looks_like_broken_vietnamese(self, text):
        normalized = self._ascii_fold(text.lower())
        suspicious_patterns = (
            r"\b[a-z]*[a-z]{9,}[a-z]*\b",
            r"\b(tranl|dey|thucgoc|camgiac|benhnhan|nguoiu|nghi ngoiu)\b",
            r"\b\w*(?:nhan|giac|thong|ngay|ngu)\w{4,}\b",
        )
        suspicious_hits = 0
        for pattern in suspicious_patterns:
            suspicious_hits += len(re.findall(pattern, normalized))
        compact_words = re.findall(r"\b[a-z]{12,}\b", normalized)
        return suspicious_hits >= 2 or len(compact_words) >= 3

    def _ascii_fold(self, text):
        text = unicodedata.normalize("NFD", str(text or ""))
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        return text.replace("đ", "d")

    def _extract_numbered_sections(self, answer):
        sections = {}
        for match in re.finditer(r"(?ims)^\s*([1-4])\.\s*(.*?)(?=^\s*[1-4]\.\s*|\Z)", str(answer or "")):
            number = match.group(1)
            body = match.group(2).strip()
            body = re.sub(r"(?is)^[^\n:：]{0,120}[:：]\s*", "", body, count=1).strip()
            sections[number] = body
        return sections

    def _build_rag_rewrite_prompt(self, question, context):
        return f"""
Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt.

NHIỆM VỤ:
- Viết lại câu trả lời RAG dựa trên đúng các chunk trong CONTEXT bên dưới.
- Chỉ dùng thông tin trong CONTEXT, ưu tiên tổng hợp 3 chunk đầu tiên.
- Không dùng kiến thức ngoài CONTEXT để khẳng định chắc chắn.
- Không viết tiếng Trung, không dùng chữ Hán, không chèn tiếng Anh không cần thiết.
- Không trộn các từ ngoại ngữ lạc ngữ cảnh như cabeza, leading, associated, clearly, pros and cons, side effects.
- Nếu CONTEXT có chữ Trung/Hán hoặc ngoại ngữ lạ, bỏ qua đoạn đó và chỉ dùng phần tiếng Việt.
- Không viết cụm "Thông tin tham chiếu".
- Không liệt kê mã QA trong mục 1 hoặc mục 2.
- Viết đúng chính tả tiếng Việt và đúng tên đề mục.
- Mục 1 phải trả lời thẳng câu hỏi bằng 1-2 câu tự nhiên.
- Mục 2 phải giải thích và hướng xử trí dựa trên nội dung các chunk.
- Mục 3 ghi nguồn từ chunk_id trong CONTEXT.
- Mục 4 ghi lưu ý an toàn ngắn gọn.

FORMAT BẮT BUỘC:
1. Câu trả lời ngắn:
2. Giải thích và hướng xử trí dựa trên tài liệu:
3. Nguồn:
4. Lưu ý an toàn:

CONTEXT:
{context}

CÂU HỎI:
{question}

TRẢ LỜI:
""".strip()

    def _replace_or_append_section(self, answer, section_number, heading, body):
        next_number = section_number + 1
        pattern = re.compile(
            rf"(?ims)^\s*{section_number}\.\s*.*?:\s*.*?(?=^\s*{next_number}\.\s*.*?:|\Z)"
        )
        replacement = f"{heading}\n{body.strip()}\n\n"
        if pattern.search(answer):
            return pattern.sub(replacement, answer, count=1).strip()
        return f"{answer.rstrip()}\n\n{replacement}".strip()

    def _normalize_section_headings(self, answer, pipeline):
        heading2 = (
            "2. Giải thích và hướng xử trí dựa trên tài liệu:"
            if pipeline in {"B", "D"}
            else "2. Giải thích và hướng xử trí:"
        )
        heading_by_number = {
            "1": "1. Câu trả lời ngắn:",
            "2": heading2,
            "3": "3. Nguồn:",
            "4": "4. Lưu ý an toàn:",
        }

        def replace_heading(match):
            number = match.group("number")
            rest = match.group("rest").strip()
            heading = heading_by_number[number]
            return f"{heading}\n{rest}" if rest else heading

        for number in ("1", "2", "3", "4"):
            answer = re.sub(
                rf"(?im)^\s*(?P<number>{number})\.\s*[^\n:：]{{0,100}}[:：]\s*(?P<rest>.*)$",
                replace_heading,
                answer,
            )
        return answer

    def _enforce_pipeline_c_answer(self, answer):
        source_text = "Không có citation vì pipeline này không sử dụng retrieval."
        safety_default = (
            "Nếu triệu chứng kéo dài, nặng lên hoặc ảnh hưởng sinh hoạt, bạn nên đi khám bác sĩ "
            "hoặc đến cơ sở y tế gần nhất để được đánh giá trực tiếp."
        )

        # Pipeline C khong co RAG, nen muc 3 luon phai la Nguon co dinh.
        section3 = re.search(r"(?im)^\s*3\.\s*.*?:", answer)
        section4 = re.search(r"(?im)^\s*4\.\s*.*?:", answer)

        if section3:
            before_source = answer[: section3.start()].rstrip()
            if section4 and section4.start() > section3.start():
                safety = answer[section4.end() :].strip() or safety_default
            else:
                safety = safety_default
            answer = (
                f"{before_source}\n\n"
                f"3. Nguồn:\n{source_text}\n\n"
                f"4. Lưu ý an toàn:\n{safety}"
            ).strip()
        else:
            answer = (
                f"{answer.rstrip()}\n\n"
                f"3. Nguồn:\n{source_text}\n\n"
                f"4. Lưu ý an toàn:\n{safety_default}"
            ).strip()

        # Neu model sinh nham heading 2 thanh noi khac, sua ve heading chuan.
        answer = re.sub(
            r"(?im)^\s*2\.\s*(phán tích|phân tích|giai thich|giải thích)\s*:",
            "2. Giải thích và hướng xử trí:",
            answer,
        )
        answer = re.sub(
            r"(?im)^\s*1\.\s*(cáo|cau|câu)\s+tr[aả]\s+l[ờo]i.*?:",
            "1. Câu trả lời ngắn:",
            answer,
        )
        return answer

    def _not_measured_metrics(self, use_rag):
        if use_rag:
            return []
        return ["Recall@k", "MRR", "faithfulness-to-context", "citation accuracy"]
