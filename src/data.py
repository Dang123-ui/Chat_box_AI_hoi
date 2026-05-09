import json
from dataclasses import dataclass
from pathlib import Path

from .text_utils import normalize_text


@dataclass
class QADocument:
    chunk_id: str
    title: str
    question: str
    answer: str
    content: str
    source: str


def load_qa_jsonl(path, limit=None):
    docs = []
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if limit is not None and len(docs) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            chunk_id = normalize_text(item.get("id") or f"QA{i:08d}")
            title = normalize_text(item.get("title", ""))
            question = normalize_text(item.get("question", ""))
            answer = normalize_text(item.get("answer", ""))
            content = normalize_text(item.get("content", ""))
            if not content:
                content = f"Tieu de: {title}\nCau hoi: {question}\nCau tra loi: {answer}"
            docs.append(
                QADocument(
                    chunk_id=chunk_id,
                    title=title,
                    question=question,
                    answer=answer,
                    content=content,
                    source=path.name,
                )
            )
    return docs
