import argparse
import collections
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import evaluate_answer, lexical_f1
from src.pipelines import MedicalQAPipelines
from src.data import load_qa_jsonl


def load_jsonl(path, limit=None):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def normalize_chunk_id(chunk_id):
    chunk_id = str(chunk_id or "")
    match = re.fullmatch(r"QA0*(\d+)(?:(_chunk\d{3}))?", chunk_id)
    if not match:
        return chunk_id
    return f"QA{int(match.group(1)):08d}{match.group(2) or ''}"


def base_chunk_id(chunk_id):
    return normalize_chunk_id(chunk_id).split("_chunk", 1)[0]


def load_reference_answers(data_path):
    references = {}
    for doc in load_qa_jsonl(data_path):
        chunk_id = normalize_chunk_id(doc.chunk_id)
        references[chunk_id] = doc.answer
        references[base_chunk_id(chunk_id)] = doc.answer
    return references


def reference_answer_from_expected_ids(sample, reference_answers):
    expected_ids = sample.get("expected_chunk_ids", [])
    answers = []
    for chunk_id in expected_ids:
        answer = reference_answers.get(normalize_chunk_id(chunk_id))
        if answer is None:
            answer = reference_answers.get(base_chunk_id(chunk_id))
        if answer:
            answers.append(answer)
    if answers:
        return "\n\n".join(dict.fromkeys(answers))
    return sample.get("reference_answer")


def recall_at_k(retrieved_ids, expected_ids, k):
    expected = {normalize_chunk_id(item) for item in expected_ids}
    if not expected:
        return None
    retrieved = [normalize_chunk_id(item) for item in retrieved_ids[:k]]
    hits = sum(1 for item in retrieved if item in expected)
    return hits / len(expected)


def hit_at_k(retrieved_ids, expected_ids, k):
    expected = {normalize_chunk_id(item) for item in expected_ids}
    if not expected:
        return None
    retrieved = {normalize_chunk_id(item) for item in retrieved_ids[:k]}
    return 1.0 if retrieved & expected else 0.0


def mrr(retrieved_ids, expected_ids):
    expected = {normalize_chunk_id(item) for item in expected_ids}
    if not expected:
        return None
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if normalize_chunk_id(chunk_id) in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids, expected_ids, k):
    expected = {normalize_chunk_id(item) for item in expected_ids}
    if not expected:
        return None
    dcg = 0.0
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        relevance = 1.0 if normalize_chunk_id(chunk_id) in expected else 0.0
        if relevance:
            dcg += relevance / math.log2(rank + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def citation_accuracy(answer, expected_ids, retrieved_ids):
    expected = {normalize_chunk_id(item) for item in expected_ids}
    cited = {normalize_chunk_id(item) for item in re.findall(r"QA\d{8}(?:_chunk\d{3})?", answer)}
    if not expected:
        return None
    if not cited:
        return 0.0
    return len(cited & expected) / max(len(expected), 1)


def citation_validity(answer, retrieved_ids):
    retrieved = {normalize_chunk_id(item) for item in retrieved_ids}
    cited = {normalize_chunk_id(item) for item in re.findall(r"QA\d{8}(?:_chunk\d{3})?", answer)}
    if not cited:
        return None
    return len(cited & retrieved) / max(len(cited), 1)


def faithfulness_to_context(answer, contexts):
    if not contexts:
        return None
    context_text = "\n".join(
        f"{item.doc.title}\n{item.doc.question}\n{item.doc.answer}"
        for item in contexts
    )
    return lexical_f1(answer, context_text)


def text_tokens(text):
    return re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE)


def ngram_counts(tokens, n):
    if n <= 0 or len(tokens) < n:
        return collections.Counter()
    return collections.Counter(tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1))


def bleu_n(candidate, reference, n):
    candidate_tokens = text_tokens(candidate)
    reference_tokens = text_tokens(reference)
    if not candidate_tokens or not reference_tokens:
        return None

    precisions = []
    for order in range(1, n + 1):
        candidate_ngrams = ngram_counts(candidate_tokens, order)
        reference_ngrams = ngram_counts(reference_tokens, order)
        total = sum(candidate_ngrams.values())
        if total == 0:
            precisions.append(0.0)
            continue
        overlap = sum(min(count, reference_ngrams[gram]) for gram, count in candidate_ngrams.items())
        precisions.append((overlap + 1.0) / (total + 1.0))

    if any(score <= 0 for score in precisions):
        geo_mean = 0.0
    else:
        geo_mean = math.exp(sum(math.log(score) for score in precisions) / n)

    brevity_penalty = 1.0
    if len(candidate_tokens) <= len(reference_tokens):
        brevity_penalty = math.exp(1.0 - len(reference_tokens) / max(len(candidate_tokens), 1))
    return float(brevity_penalty * geo_mean)


def rouge_l(candidate, reference):
    candidate_tokens = text_tokens(candidate)
    reference_tokens = text_tokens(reference)
    if not candidate_tokens or not reference_tokens:
        return None

    previous = [0] * (len(reference_tokens) + 1)
    for candidate_token in candidate_tokens:
        current = [0]
        for index, reference_token in enumerate(reference_tokens, start=1):
            if candidate_token == reference_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(candidate_tokens)
    recall = lcs / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return float((2 * precision * recall) / (precision + recall))


def mean(values):
    numeric_values = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            numeric_values.append(float(value))
            continue
        if isinstance(value, (int, float)):
            if not math.isnan(float(value)):
                numeric_values.append(float(value))
            continue
    values = numeric_values
    if not values:
        return None
    return sum(values) / len(values)


class EmbeddingSimilarityScorer:
    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device
        self.model = None

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"device": self.device} if self.device else {}
            self.model = SentenceTransformer(self.model_name, **kwargs)
        return self.model

    def similarity(self, left, right):
        if not left or not right:
            return None
        model = self._load_model()
        embeddings = model.encode(
            [left, right],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return float(embeddings[0] @ embeddings[1])


class BertScoreScorer:
    def __init__(self, model_type, device=None):
        self.model_type = model_type
        self.device = device

    def score(self, candidate, reference):
        if not candidate or not reference:
            return None
        try:
            from bert_score import score as bert_score
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài bert-score. Hãy chạy: python -m pip install bert-score"
            ) from exc

        kwargs = {
            "model_type": self.model_type,
            "verbose": False,
            "rescale_with_baseline": False,
        }
        if self.device:
            kwargs["device"] = self.device
        _, _, f1 = bert_score([candidate], [reference], **kwargs)
        return float(f1[0])


def summarize(results):
    overall = defaultdict(list)
    by_pipeline = defaultdict(lambda: defaultdict(list))
    by_category = defaultdict(lambda: defaultdict(list))
    abstain_label_counts = defaultdict(int)
    abstain_accuracy_by_label = defaultdict(list)

    for row in results:
        pipeline = row["pipeline"]
        category = row["category"]
        should_abstain = row.get("should_abstain")
        abstain_label_counts[str(should_abstain)] += 1
        for key, value in row["metrics"].items():
            overall[key].append(value)
            by_pipeline[pipeline][key].append(value)
            by_category[category][key].append(value)
        abstain_score = row.get("metrics", {}).get("abstain_accuracy")
        if abstain_score is not None:
            abstain_accuracy_by_label[str(should_abstain)].append(abstain_score)

    return {
        "count": len(results),
        "label_counts": {
            "should_abstain": dict(abstain_label_counts),
        },
        "overall": {key: mean(values) for key, values in overall.items()},
        "abstain_accuracy_by_label": {
            label: mean(values)
            for label, values in abstain_accuracy_by_label.items()
        },
        "by_pipeline": {
            pipeline: {key: mean(values) for key, values in metrics.items()}
            for pipeline, metrics in by_pipeline.items()
        },
        "by_category": {
            category: {key: mean(values) for key, values in metrics.items()}
            for category, metrics in by_category.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="docker/pipelines.docker.json")
    parser.add_argument("--eval-file", default="qa_dataset_full.jsonl/eval_set.jsonl")
    parser.add_argument("--pipelines", default="B")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", default="evaluation_results")
    parser.add_argument(
        "--reference-data",
        default=None,
        help="Dataset JSONL used to resolve full answer from expected_chunk_ids. Defaults to config data_path.",
    )
    parser.add_argument("--answer-metric", choices=["embedding", "lexical"], default="embedding")
    parser.add_argument("--answer-embedding-model", default="BAAI/bge-m3")
    parser.add_argument(
        "--answer-embedding-device",
        default=None,
        help="Device for answer embedding scorer, e.g. cpu or cuda. Use cpu on 4GB GPU.",
    )
    parser.add_argument(
        "--disable-bertscore",
        action="store_true",
        help="Do not compute BERTScore. BLEU-1, BLEU-2 and ROUGE-L are still computed.",
    )
    parser.add_argument(
        "--bertscore-model",
        default="bert-base-multilingual-cased",
        help="Model used for BERTScore. Default supports Vietnamese but downloads on first run.",
    )
    parser.add_argument(
        "--bertscore-device",
        default=None,
        help="Device for BERTScore, e.g. cpu or cuda. Leave empty for auto.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to existing eval_results.jsonl and skip eval_id/pipeline pairs already completed.",
    )
    parser.add_argument(
        "--expose-should-abstain-to-prompt",
        action="store_true",
        help="Pass should_abstain label into the prompt. Use only for controlled safety-label experiments.",
    )
    args = parser.parse_args()

    eval_rows = load_jsonl(args.eval_file, limit=args.limit)
    pipelines_to_run = [item.strip().upper() for item in args.pipelines.split(",") if item.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.jsonl"
    summary_path = output_dir / "eval_summary.json"
    completed = set()
    results = []
    if args.resume and results_path.exists():
        with results_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                eval_id = row.get("eval_id")
                pipeline = row.get("pipeline")
                if eval_id and pipeline:
                    completed.add((eval_id, str(pipeline).upper()))
                    results.append(row)
        print(f"Resume mode: loaded {len(completed)} completed eval rows from {results_path}", flush=True)
    elif results_path.exists():
        results_path.unlink()

    qa = MedicalQAPipelines.from_config_file(args.config)
    reference_data_path = args.reference_data or qa.config.get("data_path")
    reference_answers = load_reference_answers(reference_data_path) if reference_data_path else {}
    embedding_scorer = (
        EmbeddingSimilarityScorer(args.answer_embedding_model, device=args.answer_embedding_device)
        if args.answer_metric == "embedding"
        else None
    )
    bertscore_scorer = None
    if not args.disable_bertscore:
        bertscore_scorer = BertScoreScorer(args.bertscore_model, device=args.bertscore_device)
    total = len(eval_rows) * len(pipelines_to_run)
    done = 0
    for sample in eval_rows:
        for pipeline in pipelines_to_run:
            done += 1
            if (sample["id"], pipeline) in completed:
                print(f"[{done}/{total}] {sample['id']} pipeline={pipeline} skipped (already done)", flush=True)
                continue
            print(f"[{done}/{total}] {sample['id']} pipeline={pipeline}", flush=True)
            expected_ids = sample.get("expected_chunk_ids", [])
            reference_answer = reference_answer_from_expected_ids(sample, reference_answers)
            result = qa.answer(
                sample["question"],
                pipeline=pipeline,
                reference_answer=reference_answer,
                should_abstain=sample.get("should_abstain"),
                expose_should_abstain_to_prompt=args.expose_should_abstain_to_prompt,
            )

            retrieved_ids = result.get("retrieved_chunk_ids", [])
            contexts = []
            if pipeline in {"B", "D"}:
                context_rows = result.get("retrieved_contexts") or result.get("citations", [])
                for citation in context_rows:
                    doc = type("CitationDoc", (), {})()
                    doc.chunk_id = citation.get("chunk_id", "")
                    doc.source = citation.get("source", "")
                    doc.title = citation.get("title", "")
                    doc.question = citation.get("question", "")
                    doc.answer = citation.get("answer", "")
                    contexts.append(
                        type(
                            "CitationContext",
                            (),
                            {
                                "doc": doc,
                                "score": citation.get("score", 0.0),
                            },
                        )()
                    )

            answer_metrics = evaluate_answer(
                result["answer"],
                reference_answer=reference_answer,
                context=qa._format_context(contexts) if contexts else None,
                should_abstain=sample.get("should_abstain"),
                require_citation=pipeline in {"B", "D"},
            )
            if reference_answer:
                lexical_score = lexical_f1(result["answer"], reference_answer)
                answer_metrics["answer_lexical_f1"] = lexical_score
                answer_metrics["bleu_1"] = bleu_n(result["answer"], reference_answer, 1)
                answer_metrics["bleu_2"] = bleu_n(result["answer"], reference_answer, 2)
                answer_metrics["rouge_l"] = rouge_l(result["answer"], reference_answer)
                answer_metrics["bertscore_f1"] = (
                    bertscore_scorer.score(result["answer"], reference_answer)
                    if bertscore_scorer is not None
                    else None
                )
                answer_metrics["bertscore_model"] = (
                    args.bertscore_model if bertscore_scorer is not None else None
                )
                answer_metrics["bertscore_device"] = (
                    args.bertscore_device or "auto" if bertscore_scorer is not None else None
                )
                if embedding_scorer is not None:
                    answer_metrics["answer_accuracy"] = embedding_scorer.similarity(
                        result["answer"],
                        reference_answer,
                    )
                    answer_metrics["answer_accuracy_metric"] = "embedding_cosine"
                    answer_metrics["answer_embedding_model"] = args.answer_embedding_model
                    answer_metrics["answer_embedding_device"] = args.answer_embedding_device or "auto"
                else:
                    answer_metrics["answer_accuracy"] = lexical_score
                    answer_metrics["answer_accuracy_metric"] = "lexical_f1"
            rag_metrics = {
                "recall_at_1": recall_at_k(retrieved_ids, expected_ids, 1) if pipeline in {"B", "D"} else None,
                "recall_at_3": recall_at_k(retrieved_ids, expected_ids, 3) if pipeline in {"B", "D"} else None,
                "recall_at_5": recall_at_k(retrieved_ids, expected_ids, 5) if pipeline in {"B", "D"} else None,
                "hit_at_5": hit_at_k(retrieved_ids, expected_ids, 5) if pipeline in {"B", "D"} else None,
                "mrr": mrr(retrieved_ids, expected_ids) if pipeline in {"B", "D"} else None,
                "ndcg_at_5": ndcg_at_k(retrieved_ids, expected_ids, 5) if pipeline in {"B", "D"} else None,
                "citation_accuracy": citation_accuracy(result["answer"], expected_ids, retrieved_ids)
                if pipeline in {"B", "D"} else None,
                "citation_validity": citation_validity(result["answer"], retrieved_ids)
                if pipeline in {"B", "D"} else None,
                "faithfulness_to_context": faithfulness_to_context(result["answer"], contexts)
                if pipeline in {"B", "D"} else None,
            }

            row = {
                "eval_id": sample["id"],
                "pipeline": pipeline,
                "category": sample.get("category"),
                "difficulty": sample.get("difficulty"),
                "question": sample["question"],
                "reference_answer": reference_answer,
                "reference_answer_source": "expected_chunk_ids_full_answer"
                if expected_ids and reference_answer
                else "eval_set_reference_answer",
                "expected_chunk_ids": expected_ids,
                "should_abstain": sample.get("should_abstain"),
                "answer": result["answer"],
                "retrieved_chunk_ids": retrieved_ids,
                "citations": result.get("citations", []),
                "latency_ms": result.get("latency_ms"),
                "retrieval_latency_ms": result.get("retrieval_latency_ms"),
                "generation_latency_ms": result.get("generation_latency_ms"),
                "input_tokens": result.get("input_tokens"),
                "output_tokens": result.get("output_tokens"),
                "token_cost": result.get("token_cost"),
                "metrics": {**answer_metrics, **rag_metrics},
            }
            results.append(row)

            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(results)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
