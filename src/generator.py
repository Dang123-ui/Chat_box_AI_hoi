import json
import os
import socket
import time
import urllib.request
import urllib.error

from .text_utils import truncate_words


class LLMGenerator:
    def __init__(self, provider="extractive", model_name="extractive"):
        self.provider = os.getenv("MEDICAL_QA_PROVIDER", provider)
        self.model_name = self._resolve_model_name(model_name)

    def generate(self, prompt, question, contexts=None, mode="D"):
        contexts = contexts or []
        if self.provider == "remote_qwen":
            return self._generate_remote_qwen(prompt)
        if self.provider == "ollama":
            return self._generate_ollama(prompt)
        if self.provider == "openai_compatible":
            return self._generate_openai_compatible(prompt)
        return self._generate_extractive(question, contexts, mode)

    def _resolve_model_name(self, value):
        if isinstance(value, str) and value.startswith("env:"):
            env_name = value.split(":", 1)[1]
            return os.getenv(env_name, "")
        return value

    def _generate_extractive(self, question, contexts, mode):
        if mode in {"B", "D"}:
            if not contexts:
                return "Tôi chưa tìm thấy thông tin đủ trong tài liệu."
            best = contexts[0].doc
            answer = truncate_words(best.answer, max_words=180)
            source_lines = [
                f"- {item.doc.chunk_id}: {item.doc.title or item.doc.source} (score={item.score:.3f})"
                for item in contexts
            ]
            return (
                f"1. Câu trả lời ngắn: {answer}\n"
                f"2. Giải thích dựa trên tài liệu: Nội dung phù hợp nhất được truy hồi từ mục \"{best.title}\"; "
                "câu trả lời được rút ra trực tiếp từ trường đáp án của mẫu QA trong dataset.\n"
                "3. Nguồn:\n"
                + "\n".join(source_lines)
                + "\n4. Lưu ý nếu cần: Thông tin chỉ có giá trị tham khảo, không thay thế tư vấn của bác sĩ."
            )
        if mode == "C":
            return (
                "1. Câu trả lời ngắn: Tôi chưa có tài liệu truy hồi trong pipeline này để kết luận chắc chắn.\n"
                "2. Giải thích: Pipeline C kiểm tra hành vi của model đã tinh chỉnh khi không dùng RAG, vì vậy nên trả lời thận trọng khi thiếu bằng chứng.\n"
                "3. Lưu ý: Với câu hỏi y tế cụ thể, hãy dùng pipeline D hoặc hỏi bác sĩ/chuyên gia y tế."
            )
        return (
            "Tôi chưa đủ thông tin đáng tin cậy để trả lời chắc chắn. "
            "Bạn nên cung cấp thêm ngữ cảnh y tế hoặc chạy pipeline có RAG để truy hồi bằng chứng từ dataset."
        )

    def _generate_ollama(self, prompt):
        model = self.model_name
        payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as res:
            data = json.loads(res.read().decode("utf-8"))
        return data.get("response", "").strip()

    def _generate_remote_qwen(self, prompt):
        endpoint = (self.model_name or "").strip().rstrip("/")
        if not endpoint:
            raise RuntimeError(
                "Chưa cấu hình URL Colab cho remote_qwen. "
                "Hãy đặt COLAB_QWEN_BASE_URL hoặc COLAB_QWEN_FINETUNED_URL."
            )
        if "gradio.live" in endpoint or os.getenv("REMOTE_QWEN_API_STYLE", "gradio") == "gradio":
            return self._generate_gradio_qwen(endpoint, prompt)
        if not endpoint.endswith("/generate"):
            endpoint = f"{endpoint}/generate"

        payload = json.dumps(
            {
                "prompt": prompt,
                "max_new_tokens": int(os.getenv("REMOTE_QWEN_MAX_NEW_TOKENS", "512")),
                "temperature": float(os.getenv("REMOTE_QWEN_TEMPERATURE", "0.2")),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = int(os.getenv("REMOTE_QWEN_TIMEOUT", "300"))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                data = json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Colab Qwen API lỗi HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, socket.timeout) as exc:
            raise RuntimeError(f"Không gọi được Colab Qwen API tại {endpoint}: {exc}") from exc

        answer = data.get("answer") or data.get("response") or data.get("text")
        if not answer:
            raise RuntimeError(f"Colab Qwen API không trả về trường answer/response/text: {data}")
        return str(answer).strip()

    def _generate_gradio_qwen(self, base_url, prompt):
        base_url = base_url.rstrip("/")
        api_name = os.getenv("REMOTE_QWEN_GRADIO_API_NAME", "generate")
        timeout = int(os.getenv("REMOTE_QWEN_TIMEOUT", "300"))
        max_new_tokens = int(os.getenv("REMOTE_QWEN_MAX_NEW_TOKENS", "512"))
        temperature = float(os.getenv("REMOTE_QWEN_TEMPERATURE", "0.2"))
        top_p = float(os.getenv("REMOTE_QWEN_TOP_P", "0.9"))
        repetition_penalty = float(os.getenv("REMOTE_QWEN_REPETITION_PENALTY", "1.05"))

        call_url = f"{base_url}/gradio_api/call/{api_name}"
        payload = json.dumps(
            {"data": [prompt, max_new_tokens, temperature, top_p, repetition_penalty]},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            call_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                data = json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gradio Qwen API lỗi HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, socket.timeout) as exc:
            raise RuntimeError(f"Không gọi được Gradio Qwen API tại {call_url}: {exc}") from exc

        event_id = data.get("event_id")
        if not event_id:
            raise RuntimeError(f"Gradio không trả event_id: {data}")

        result_url = f"{base_url}/gradio_api/call/{api_name}/{event_id}"
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(result_url, timeout=30) as res:
                    body = res.read().decode("utf-8", errors="replace")
            except (urllib.error.URLError, socket.timeout):
                time.sleep(1.0)
                continue

            answer = self._parse_gradio_sse(body)
            if answer is not None:
                return answer
            time.sleep(1.0)

        raise RuntimeError(f"Gradio Qwen API quá thời gian chờ tại {result_url}")

    def _parse_gradio_sse(self, body):
        for line in body.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            raw = line.split("data:", 1)[1].strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(data, list) and data:
                return str(data[0]).strip()
            if isinstance(data, str):
                return data.strip()
        return None

    def _generate_openai_compatible(self, prompt):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as res:
            data = json.loads(res.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
