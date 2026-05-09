import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo


IGNORE_PATTERNS = [
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/",
    ".venv/",
    ".venv-*/",
    "venv/",
    "env/",
    ".env",
    "docker/.env",
    "*.env",
    "docker_data/",
    "qdrant_storage/",
    "qdrant_storage_server/",
    "rag_embedding_export/",
    "qa_dataset_full.jsonl/",
    "training_data/*.jsonl",
    "training_data/*.json",
    "SFT_QLORA_Adapter/",
    "Video/",
    "evaluation_results/",
    "~$*.docx",
    "*.tmp",
    "record_length_long_records.csv",
    "record_length_report.json",
    "index_version.json",
    "*.sqlite",
    "*.db",
    "*.pkl",
]


def main():
    parser = argparse.ArgumentParser(
        description="Upload this project to Hugging Face Hub without local data/secrets."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Hugging Face repo id, for example username/ai-hoi-medical-chatbot.",
    )
    parser.add_argument(
        "--repo-type",
        default="space",
        choices=["space", "model", "dataset"],
        help="Use 'space' for a demo project, 'model' for a code/model repo, or 'dataset' for data.",
    )
    parser.add_argument(
        "--space-sdk",
        default="docker",
        help="Space SDK when repo-type=space. Default: docker.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hugging Face repo as private.",
    )
    parser.add_argument(
        "--path",
        default=".",
        help="Project folder to upload. Default: current folder.",
    )
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise SystemExit(
            "Missing HF_TOKEN. Set it first, for example:\n"
            '$env:HF_TOKEN="hf_xxx"\n'
            "Then run this script again."
        )

    root = Path(args.path).resolve()
    if not root.exists():
        raise SystemExit(f"Path does not exist: {root}")

    create_kwargs = {
        "repo_id": args.repo_id,
        "repo_type": args.repo_type,
        "private": args.private,
        "exist_ok": True,
        "token": token,
    }
    if args.repo_type == "space":
        create_kwargs["space_sdk"] = args.space_sdk

    create_repo(**create_kwargs)

    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(root),
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Upload AI hoi medical chatbot project",
    )

    print("Uploaded successfully:")
    print(f"https://huggingface.co/{args.repo_id}")
    if args.repo_type == "space":
        print(f"https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
