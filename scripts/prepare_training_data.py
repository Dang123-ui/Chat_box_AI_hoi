import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_qa_jsonl


SFT_SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt. "
    "Pipeline C dùng model fine-tuned không RAG; Pipeline D dùng cùng model fine-tuned nhưng có thêm context RAG khi inference. "
    "Nếu không có context, trả lời theo kiến thức đã học và không bịa citation. "
    "Nếu có context/chunk_id, ưu tiên context và trích dẫn đúng chunk_id. "
    "Không thay thế bác sĩ, không chẩn đoán chắc chắn từ mô tả ngắn, không kê đơn cá nhân hóa."
)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare SFT-only training data for Pipeline C and D."
    )
    parser.add_argument("--data", default="qa_dataset_full.jsonl/qa_dataset_rag_preprocessed.jsonl")
    parser.add_argument("--out", default="training_data")
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()

    docs = load_qa_jsonl(args.data, limit=args.limit)
    out_dir = Path(args.out)

    sft_rows = []
    for i, doc in enumerate(docs, start=1):
        sft_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": doc.question},
                    {"role": "assistant", "content": doc.answer},
                ],
                "metadata": {
                    "id": f"sft_{i:06d}",
                    "source_chunk_id": doc.chunk_id,
                    "title": doc.title,
                    "training_method": "sft_lora_only",
                    "used_for": ["pipeline_c_no_rag", "pipeline_d_rag"],
                },
            }
        )

    output_path = out_dir / "sft_messages.jsonl"
    write_jsonl(output_path, sft_rows)
    print(f"Wrote {len(sft_rows)} SFT examples to {output_path}")
    print("Pipeline C/D fine-tuning method: SFT LoRA only. No PPO/DPO/RLHF files are generated.")


if __name__ == "__main__":
    main()
