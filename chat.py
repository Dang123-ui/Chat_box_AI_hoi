import argparse
import sys

from src.pipelines import MedicalQAPipelines


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["A", "B", "C", "D"], default="D")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    pipelines = MedicalQAPipelines.from_config_file()
    result = pipelines.answer(args.question, pipeline=args.pipeline)
    print(result["answer"])
    if result["citations"]:
        print("\nNguồn truy hồi:")
        for citation in result["citations"]:
            print(f"- {citation['chunk_id']} | {citation['title']} | score={citation['score']:.3f}")


if __name__ == "__main__":
    main()
