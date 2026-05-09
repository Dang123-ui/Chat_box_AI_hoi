import argparse
import json
import re
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import QADocument
from src.retrieval import build_sqlite_index_from_docs, write_index_version


def _normalize_chunk_id(chunk_id):
    chunk_id = str(chunk_id or "")
    match = re.fullmatch(r"QA0*(\d{1,8})(?:(_chunk\d{3}))?", chunk_id)
    if not match:
        return chunk_id
    suffix = match.group(2) or ""
    return f"QA{int(match.group(1)):08d}{suffix}"


def _load_chunks(path):
    docs = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            docs.append(
                QADocument(
                    chunk_id=_normalize_chunk_id(item.get("chunk_id", "")),
                    title=item.get("title", ""),
                    question=item.get("question", ""),
                    answer=item.get("answer", ""),
                    content=item.get("content", ""),
                    source=item.get("source", ""),
                )
            )
    return docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="docker/pipelines.colab_embedding_import.json")
    parser.add_argument("--export-dir", default="rag_embedding_export")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--resume-from", type=int, default=None)
    parser.add_argument("--rebuild-sparse", action="store_true", help="Rebuild the SQLite sparse index even if it already exists.")
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild the Qdrant collection from zero.")
    parser.add_argument("--wait", action="store_true", help="Wait for Qdrant to finish each upsert operation.")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8-sig") as f:
        full_config = json.load(f)
    retrieval_config = full_config.get("retrieval", {})

    export_dir = Path(args.export_dir)
    manifest_path = export_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    chunks_path = export_dir / manifest.get("chunks_file", "chunks.jsonl")
    embeddings_path = export_dir / manifest.get("embeddings_file", "embeddings.npy")

    docs = _load_chunks(chunks_path)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if len(docs) != embeddings.shape[0]:
        raise ValueError(f"chunks={len(docs)} but embeddings rows={embeddings.shape[0]}")

    collection_name = retrieval_config.get("collection_name", "medical_qa")
    qdrant_url = retrieval_config.get("qdrant_url") or None
    qdrant_path = retrieval_config.get("qdrant_path", "qdrant_storage")
    bm25_path = retrieval_config.get("bm25_path", "docker_data/medical_qa_sparse.sqlite")
    vector_size = int(embeddings.shape[1])

    print(f"Chunks: {len(docs)}", flush=True)
    print(f"Embeddings: {embeddings.shape}", flush=True)
    print(f"Qdrant: {qdrant_url or qdrant_path}", flush=True)

    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.models import PointStruct

    client = QdrantClient(url=qdrant_url, timeout=args.timeout) if qdrant_url else QdrantClient(path=qdrant_path)
    collection_exists = client.collection_exists(collection_name)
    if collection_exists and args.recreate:
        client.delete_collection(collection_name)
        collection_exists = False
    if not collection_exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
        inserted = 0
    else:
        if args.resume_from is not None:
            # Re-upsert one previous batch to cover a timeout that may have happened mid-batch.
            inserted = max(0, args.resume_from - args.batch_size)
            print(f"Resuming from requested offset {inserted}.", flush=True)
        else:
            existing = client.count(collection_name=collection_name, exact=False).count
            # Re-upsert one previous batch to cover a timeout that may have happened mid-batch.
            inserted = max(0, existing - args.batch_size)
            print(
                f"Existing Qdrant collection found with about {existing} vectors. Resuming from {inserted}.",
                flush=True,
            )

    bm25_file = Path(bm25_path)
    if bm25_file.exists() and not args.rebuild_sparse:
        print(f"Sparse index already exists, skipping: {bm25_path}", flush=True)
    else:
        print(f"Building sparse SQLite index: {bm25_path}", flush=True)
        build_sqlite_index_from_docs(docs, bm25_path)

    for start in range(inserted, len(docs), args.batch_size):
        batch_docs = docs[start : start + args.batch_size]
        batch_vectors = embeddings[start : start + len(batch_docs)]
        next_inserted = start + len(batch_docs)
        print(f"Upserting {start}-{next_inserted}/{len(docs)} vectors into Qdrant", flush=True)
        points = []
        for doc, vector in zip(batch_docs, batch_vectors):
            points.append(
                PointStruct(
                    id=str(uuid5(NAMESPACE_URL, doc.chunk_id)),
                    vector=vector.astype("float32").tolist(),
                    payload={
                        "chunk_id": doc.chunk_id,
                        "title": doc.title,
                        "question": doc.question,
                        "answer": doc.answer,
                        "content": doc.content,
                        "source": doc.source,
                    },
                )
            )
        client.upsert(collection_name=collection_name, points=points, wait=args.wait)
        inserted = next_inserted
        print(f"Imported {inserted}/{len(docs)} vectors into Qdrant", flush=True)

    version_info = write_index_version(
        data_path=manifest.get("data_path", full_config.get("data_path", "")),
        config=retrieval_config,
        loaded_docs=manifest.get("loaded_records", len(docs)),
        indexed_docs=inserted,
        vector_size=vector_size,
        qdrant_path=qdrant_path,
        qdrant_url=qdrant_url,
        collection_name=collection_name,
        bm25_path=bm25_path,
    )
    print(f"Wrote {version_info['version_path']}", flush=True)


if __name__ == "__main__":
    main()
