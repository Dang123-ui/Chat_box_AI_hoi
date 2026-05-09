import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def upload_folder(repo_id, repo_type, folder_path, private=False):
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise SystemExit(
            "Missing HF_TOKEN. Set it first:\n"
            '$env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxx"\n'
        )

    folder = Path(folder_path).resolve()
    if not folder.exists():
        raise SystemExit(f"Path does not exist: {folder}")
    if not folder.is_dir():
        raise SystemExit(f"Path must be a folder: {folder}")

    create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
        token=token,
    )

    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"Upload {repo_type} artifacts",
    )

    prefix = {
        "dataset": "datasets",
        "model": "",
    }[repo_type]
    url = f"https://huggingface.co/{prefix + '/' if prefix else ''}{repo_id}"
    print("Uploaded successfully:")
    print(url)


def main():
    parser = argparse.ArgumentParser(
        description="Upload dataset or model artifacts to Hugging Face Hub."
    )
    parser.add_argument("--repo-id", required=True, help="Example: username/medical-qa-dataset")
    parser.add_argument("--repo-type", required=True, choices=["dataset", "model"])
    parser.add_argument("--path", required=True, help="Folder to upload.")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    upload_folder(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        folder_path=args.path,
        private=args.private,
    )


if __name__ == "__main__":
    main()
