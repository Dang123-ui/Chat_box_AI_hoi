import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import build_and_save_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipelines.json")
    parser.add_argument("--limit", type=int, default=None, help="Use a smaller sample for quick experiments.")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    index = build_and_save_index(
        config["data_path"],
        config["index_path"],
        limit=args.limit,
        config=config.get("retrieval", {}),
    )
    count = index["docs"] if isinstance(index, dict) else len(index.docs)
    print(f"Built retrieval index: {count} documents -> {config['index_path']}")


if __name__ == "__main__":
    main()
