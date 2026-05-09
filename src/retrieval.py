import math
import pickle
import sqlite3
import hashlib
import json
import platform
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from .data import load_qa_jsonl
from .text_utils import tokenize, normalize_text


@dataclass
class SearchResult:
    doc: object
    score: float


class BM25Index:
    def __init__(self, docs, doc_tokens, idf, avgdl, doc_lengths=None, k1=1.5, b=0.75):
        self.docs = docs
        self.doc_tokens = doc_tokens
        self.idf = idf
        self.avgdl = avgdl
        self.doc_lengths = doc_lengths or [sum(counts.values()) for counts in doc_tokens]
        self.k1 = k1
        self.b = b
        self.inverted = defaultdict(list)
        for doc_idx, counts in enumerate(doc_tokens):
            for term, tf in counts.items():
                self.inverted[term].append((doc_idx, tf))

    @classmethod
    def build(cls, docs):
        doc_tokens = [Counter(tokenize(f"{d.title} {d.question} {d.answer}")) for d in docs]
        doc_lengths = [sum(counts.values()) for counts in doc_tokens]
        df = Counter()
        for counts in doc_tokens:
            df.update(counts.keys())
        total = len(docs)
        idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        avgdl = sum(doc_lengths) / max(total, 1)
        return cls(docs, doc_tokens, idf, avgdl, doc_lengths=doc_lengths)

    def search(self, query, top_k=20):
        query_terms = tokenize(query)
        scores = defaultdict(float)
        for term in query_terms:
            postings = self.inverted.get(term, [])
            term_idf = self.idf.get(term, 0.0)
            for doc_idx, tf in postings:
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                scores[doc_idx] += term_idf * (tf * (self.k1 + 1)) / max(denom, 1e-9)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [SearchResult(self.docs[idx], score) for idx, score in ranked]


def build_and_save_index(data_path, index_path, limit=None, config=None):
    config = config or {}
    if config.get("backend") == "qdrant_hybrid":
        return build_qdrant_hybrid_index(data_path, config, limit=limit)
    if str(index_path).lower().endswith((".sqlite", ".db")):
        return build_sqlite_index(data_path, index_path, limit=limit)
    docs = load_qa_jsonl(data_path, limit=limit)
    index = BM25Index.build(docs)
    with Path(index_path).open("wb") as f:
        pickle.dump(index, f)
    return index


def load_index(index_path, config=None):
    config = config or {}
    if config.get("backend") == "qdrant_hybrid":
        return QdrantHybridIndex(config)
    if str(index_path).lower().endswith((".sqlite", ".db")):
        return SQLiteFTSIndex(index_path)
    with Path(index_path).open("rb") as f:
        return pickle.load(f)


class SQLiteFTSIndex:
    def __init__(self, index_path):
        self.index_path = str(index_path)
        self.conn = sqlite3.connect(self.index_path)
        self.conn.row_factory = sqlite3.Row

    def search(self, query, top_k=20):
        terms = [term for term in tokenize(query) if len(term) > 1][:12]
        if not terms:
            return []
        rows = self._search_fts(" ".join(f'"{term}"' for term in terms), top_k)
        if len(rows) < min(3, top_k):
            fts_query = " OR ".join(f'"{term}"' for term in terms)
            rows = self._search_fts(fts_query, top_k)
        results = []
        for row in rows:
            doc = _row_to_doc(row)
            rank_score = -float(row["rank"])
            question_score = _token_f1(query, doc.question)
            title_score = _token_f1(query, doc.title)
            combined = rank_score + 25.0 * question_score + 5.0 * title_score
            results.append(SearchResult(doc=doc, score=combined))
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

    def _search_fts(self, fts_query, top_k):
        sql = """
            SELECT chunk_id, title, question, answer, source,
                   bm25(qa_fts, 0.0, 3.0, 8.0, 1.0, 0.0) AS rank
            FROM qa_fts
            WHERE qa_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """
        return self.conn.execute(sql, (fts_query, top_k)).fetchall()


def _row_to_doc(row):
    from .data import QADocument

    return QADocument(
        chunk_id=row["chunk_id"],
        title=row["title"],
        question=row["question"],
        answer=row["answer"],
        content="",
        source=row["source"],
    )


def _token_f1(left, right):
    left_terms = set(tokenize(left))
    right_terms = set(tokenize(right))
    if not left_terms or not right_terms:
        return 0.0
    overlap = len(left_terms & right_terms)
    precision = overlap / len(left_terms)
    recall = overlap / len(right_terms)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def build_sqlite_index(data_path, index_path, limit=None):
    index_path = Path(index_path)
    if index_path.exists():
        index_path.unlink()
    conn = sqlite3.connect(str(index_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(
        """
        CREATE VIRTUAL TABLE qa_fts USING fts5(
            chunk_id UNINDEXED,
            title,
            question,
            answer,
            source UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        )
        """
    )

    inserted = 0
    batch = []
    for doc in load_qa_jsonl(data_path, limit=limit):
        batch.append(
            (
                doc.chunk_id,
                normalize_text(doc.title),
                normalize_text(doc.question),
                normalize_text(doc.answer),
                doc.source,
            )
        )
        if len(batch) >= 1000:
            conn.executemany(
                "INSERT INTO qa_fts(chunk_id, title, question, answer, source) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
            inserted += len(batch)
            batch.clear()
    if batch:
        conn.executemany(
            "INSERT INTO qa_fts(chunk_id, title, question, answer, source) VALUES (?, ?, ?, ?, ?)",
            batch,
        )
        inserted += len(batch)
    conn.commit()
    conn.close()
    return {"docs": inserted, "index_path": str(index_path)}


def build_sqlite_index_from_docs(docs, index_path):
    index_path = Path(index_path)
    if index_path.exists():
        index_path.unlink()
    conn = sqlite3.connect(str(index_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(
        """
        CREATE VIRTUAL TABLE qa_fts USING fts5(
            chunk_id UNINDEXED,
            title,
            question,
            answer,
            source UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        )
        """
    )

    inserted = 0
    batch = []
    for doc in docs:
        batch.append(
            (
                doc.chunk_id,
                normalize_text(doc.title),
                normalize_text(doc.question),
                normalize_text(doc.answer or doc.content),
                doc.source,
            )
        )
        if len(batch) >= 1000:
            conn.executemany(
                "INSERT INTO qa_fts(chunk_id, title, question, answer, source) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
            inserted += len(batch)
            batch.clear()
    if batch:
        conn.executemany(
            "INSERT INTO qa_fts(chunk_id, title, question, answer, source) VALUES (?, ?, ?, ?, ?)",
            batch,
        )
        inserted += len(batch)
    conn.commit()
    conn.close()
    return {"docs": inserted, "index_path": str(index_path)}


class QdrantHybridIndex:
    def __init__(self, config):
        self.config = config
        self.collection_name = config.get("collection_name", "medical_qa")
        self.qdrant_path = config.get("qdrant_path", "qdrant_storage")
        self.qdrant_url = config.get("qdrant_url") or None
        self.dense_model_name = config.get(
            "dense_model",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.dense_device = config.get("dense_device") or None
        self.bm25_path = config.get("bm25_path", "medical_qa_sparse.sqlite")
        self.sparse_top_k = int(config.get("sparse_top_k", 20))
        self.dense_top_k = int(config.get("dense_top_k", 20))
        self.rerank_top_n = int(config.get("rerank_top_n", 8))
        self.rrf_k = int(config.get("rrf_k", 60))
        self.reranker_model_name = config.get("reranker_model", "")
        self._dense_model = None
        self._reranker = None
        self.client = self._make_qdrant_client()
        self.sparse_index = load_index(self.bm25_path)

    def _make_qdrant_client(self):
        from qdrant_client import QdrantClient

        if self.qdrant_url:
            return QdrantClient(url=self.qdrant_url)
        return QdrantClient(path=self.qdrant_path)

    @property
    def dense_model(self):
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"device": self.dense_device} if self.dense_device else {}
            self._dense_model = SentenceTransformer(self.dense_model_name, **kwargs)
        return self._dense_model

    @property
    def reranker(self):
        if not self.reranker_model_name:
            return None
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model_name)
        return self._reranker

    def search(self, query, top_k=20):
        return self.search_with_trace(query, top_k=top_k)["results"]

    def search_with_trace(self, query, top_k=20):
        trace = {
            "backend": "qdrant_hybrid",
            "dense_top_k": self.dense_top_k,
            "sparse_top_k": self.sparse_top_k,
            "fusion": self.config.get("fusion", "rrf"),
            "rrf_k": self.rrf_k,
            "rerank_top_n": self.rerank_top_n,
            "reranker_model": self.reranker_model_name or "lexical_heuristic",
            "requested_top_k": top_k,
            "latency_ms_by_stage": {
                "dense_ms": 0,
                "sparse_ms": 0,
                "fusion_ms": 0,
                "rerank_ms": 0,
                "total_retrieval_ms": 0,
            },
            "dense_results": [],
            "sparse_results": [],
            "fusion_results": [],
            "rerank_results": [],
        }

        total_started = time.perf_counter()

        dense_started = time.perf_counter()
        dense_results = self._dense_search(query, self.dense_top_k)
        trace["latency_ms_by_stage"]["dense_ms"] = int((time.perf_counter() - dense_started) * 1000)
        trace["dense_results"] = _trace_results(dense_results)

        sparse_started = time.perf_counter()
        sparse_results = self.sparse_index.search(query, top_k=self.sparse_top_k)
        trace["latency_ms_by_stage"]["sparse_ms"] = int((time.perf_counter() - sparse_started) * 1000)
        trace["sparse_results"] = _trace_results(sparse_results)

        fusion_started = time.perf_counter()
        fused = self._rrf_fusion([dense_results, sparse_results])
        trace["latency_ms_by_stage"]["fusion_ms"] = int((time.perf_counter() - fusion_started) * 1000)
        trace["fusion_results"] = _trace_results(fused)

        rerank_started = time.perf_counter()
        reranked = self._rerank(query, fused[: self.rerank_top_n])
        trace["latency_ms_by_stage"]["rerank_ms"] = int((time.perf_counter() - rerank_started) * 1000)
        trace["rerank_results"] = _trace_results(reranked)

        trace["latency_ms_by_stage"]["total_retrieval_ms"] = int(
            (time.perf_counter() - total_started) * 1000
        )
        return {
            "results": reranked[:top_k],
            "trace": trace,
        }

    def _dense_search(self, query, top_k):
        query_vector = self.dense_model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()
        try:
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
            )
        except AttributeError:
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            ).points

        results = []
        for point in points:
            payload = point.payload or {}
            doc = _payload_to_doc(payload)
            results.append(SearchResult(doc=doc, score=float(point.score)))
        return results

    def _rrf_fusion(self, result_lists):
        scores = defaultdict(float)
        docs = {}
        for results in result_lists:
            for rank, item in enumerate(results, start=1):
                chunk_id = item.doc.chunk_id
                docs[chunk_id] = item.doc
                scores[chunk_id] += 1.0 / (self.rrf_k + rank)
        return [
            SearchResult(docs[chunk_id], score)
            for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        ]

    def _rerank(self, query, results):
        if not results:
            return []
        reranker = self.reranker
        if reranker is not None:
            pairs = [(query, f"{item.doc.title}\n{item.doc.question}\n{item.doc.answer}") for item in results]
            scores = reranker.predict(pairs)
            for item, score in zip(results, scores):
                item.score = float(score)
            return sorted(results, key=lambda item: item.score, reverse=True)

        for item in results:
            item.score = (
                item.score
                + 2.0 * _token_f1(query, item.doc.question)
                + 0.5 * _token_f1(query, item.doc.title)
                + 0.2 * _token_f1(query, item.doc.answer)
            )
        return sorted(results, key=lambda item: item.score, reverse=True)

    def search_by_chunk_ids(self, chunk_ids):
        from qdrant_client.http import models

        chunk_ids = [str(item) for item in chunk_ids if str(item)]
        if not chunk_ids:
            return []
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                should=[
                    models.FieldCondition(key="chunk_id", match=models.MatchValue(value=chunk_id))
                    for chunk_id in chunk_ids
                ]
            ),
            limit=len(chunk_ids),
            with_payload=True,
            with_vectors=False,
        )
        results = []
        for point in points:
            doc = _payload_to_doc(point.payload or {})
            results.append(SearchResult(doc=doc, score=1.0))
        return results


def _payload_to_doc(payload):
    from .data import QADocument

    return QADocument(
        chunk_id=payload.get("chunk_id", ""),
        title=payload.get("title", ""),
        question=payload.get("question", ""),
        answer=payload.get("answer", ""),
        content=payload.get("content", ""),
        source=payload.get("source", ""),
    )


def _trace_results(results):
    return [
        {
            "chunk_id": item.doc.chunk_id,
            "title": item.doc.title,
            "score": float(item.score),
        }
        for item in results
    ]


def build_qdrant_hybrid_index(data_path, config, limit=None):
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.models import PointStruct
    from sentence_transformers import SentenceTransformer

    collection_name = config.get("collection_name", "medical_qa")
    qdrant_path = config.get("qdrant_path", "qdrant_storage")
    qdrant_url = config.get("qdrant_url") or None
    dense_model_name = config.get(
        "dense_model",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    dense_device = config.get("dense_device") or None
    bm25_path = config.get("bm25_path", "medical_qa_sparse.sqlite")
    batch_size = int(config.get("batch_size", 128))

    loaded_docs = load_qa_jsonl(data_path, limit=limit)
    docs = prepare_documents_for_indexing(loaded_docs, config)
    kwargs = {"device": dense_device} if dense_device else {}
    dense_model = SentenceTransformer(dense_model_name, **kwargs)
    vector_size = (
        dense_model.get_embedding_dimension()
        if hasattr(dense_model, "get_embedding_dimension")
        else dense_model.get_sentence_embedding_dimension()
    )

    if not qdrant_url:
        qdrant_storage_path = Path(qdrant_path)
        if qdrant_storage_path.exists():
            shutil.rmtree(qdrant_storage_path)
    client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(path=qdrant_path)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )

    build_sqlite_index_from_docs(docs, bm25_path)

    inserted = 0
    for start in range(0, len(docs), batch_size):
        batch_docs = docs[start : start + batch_size]
        texts = [f"{doc.title}\n{doc.question}\n{doc.answer}" for doc in batch_docs]
        vectors = dense_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = []
        for doc, vector in zip(batch_docs, vectors):
            points.append(
                PointStruct(
                    id=str(uuid5(NAMESPACE_URL, doc.chunk_id)),
                    vector=vector.tolist(),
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
        client.upsert(collection_name=collection_name, points=points)
        inserted += len(points)
        print(f"Indexed {inserted}/{len(docs)} documents into Qdrant", flush=True)

    version_info = write_index_version(
        data_path=data_path,
        config=config,
        loaded_docs=len(loaded_docs),
        indexed_docs=inserted,
        vector_size=vector_size,
        qdrant_path=qdrant_path,
        qdrant_url=qdrant_url,
        collection_name=collection_name,
        bm25_path=bm25_path,
    )

    return {
        "docs": inserted,
        "index_path": qdrant_url or qdrant_path,
        "collection": collection_name,
        "bm25_path": bm25_path,
        "version_path": version_info["version_path"],
    }


def prepare_documents_for_indexing(docs, config):
    docs = deduplicate_documents(docs) if config.get("deduplicate", True) else docs
    chunking = config.get("chunking", {})
    strategy = chunking.get("strategy", "qa_record_as_chunk")
    if strategy == "token_window":
        return chunk_documents_token_window(
            docs,
            target_tokens=int(chunking.get("target_tokens", 500)),
            overlap_tokens=int(chunking.get("overlap_tokens", 80)),
        )
    if strategy == "qa_hybrid_long_answer_window":
        return chunk_documents_hybrid_long_answer(
            docs,
            long_threshold_tokens=int(chunking.get("long_threshold_tokens", 900)),
            target_tokens=int(chunking.get("target_tokens", 500)),
            overlap_tokens=int(chunking.get("overlap_tokens", 80)),
        )
    return docs


def deduplicate_documents(docs):
    seen = set()
    unique_docs = []
    for doc in docs:
        key_text = normalize_text(f"{doc.title}\n{doc.question}\n{doc.answer}")
        key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
    return unique_docs


def chunk_documents_token_window(docs, target_tokens=500, overlap_tokens=80):
    from .data import QADocument

    chunked = []
    step = max(target_tokens - overlap_tokens, 1)
    for doc in docs:
        tokens = normalize_text(doc.content or f"{doc.title} {doc.question} {doc.answer}").split()
        if not tokens:
            continue
        for idx, start in enumerate(range(0, len(tokens), step), start=1):
            window = tokens[start : start + target_tokens]
            if not window:
                continue
            chunk_id = f"{doc.chunk_id}_chunk{idx:03d}"
            chunk_text = " ".join(window)
            chunked.append(
                QADocument(
                    chunk_id=chunk_id,
                    title=doc.title,
                    question=doc.question,
                    answer=doc.answer,
                    content=chunk_text,
                    source=doc.source,
                )
            )
            if start + target_tokens >= len(tokens):
                break
    return chunked


def chunk_documents_hybrid_long_answer(docs, long_threshold_tokens=900, target_tokens=500, overlap_tokens=80):
    from .data import QADocument

    chunked = []
    step = max(target_tokens - overlap_tokens, 1)
    for doc in docs:
        full_text = normalize_text(f"{doc.title}\n{doc.question}\n{doc.answer}")
        if len(tokenize(full_text)) <= long_threshold_tokens:
            chunked.append(doc)
            continue

        answer_tokens = normalize_text(doc.answer or doc.content).split()
        if not answer_tokens:
            chunked.append(doc)
            continue

        for idx, start in enumerate(range(0, len(answer_tokens), step), start=1):
            window = answer_tokens[start : start + target_tokens]
            if not window:
                continue
            answer_part = " ".join(window)
            chunk_id = f"{doc.chunk_id}_chunk{idx:03d}"
            content = (
                f"Tieu de: {doc.title}\n"
                f"Cau hoi: {doc.question}\n"
                f"Cau tra loi chunk {idx}: {answer_part}"
            )
            chunked.append(
                QADocument(
                    chunk_id=chunk_id,
                    title=doc.title,
                    question=doc.question,
                    answer=answer_part,
                    content=content,
                    source=doc.source,
                )
            )
            if start + target_tokens >= len(answer_tokens):
                break
    return chunked


def write_index_version(
    data_path,
    config,
    loaded_docs,
    indexed_docs,
    vector_size,
    qdrant_path,
    qdrant_url,
    collection_name,
    bm25_path,
):
    version_path = Path(config.get("version_path", "index_version.json"))
    snapshot = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pipeline_scope": ["B", "D"],
        "offline_indexing": {
            "ingestion": {
                "input_format": "jsonl",
                "data_path": str(data_path),
                "loaded_records": loaded_docs,
            },
            "parsing": {
                "parser": "preprocessed_qa_jsonl",
                "fields": ["id", "title", "question", "answer", "content"],
            },
            "cleaning": {
                "normalization": "unicode_nfc_whitespace_mojibake_fix",
            },
            "deduplication": {
                "enabled": bool(config.get("deduplicate", True)),
                "method": "sha256(title + question + answer)",
            },
            "chunking": config.get("chunking", {"strategy": "qa_record_as_chunk"}),
            "embedding": {
                "dense_model": config.get("dense_model"),
                "vector_size": vector_size,
            },
            "indexing": {
                "vector_database": "qdrant",
                "qdrant_mode": "remote_url" if qdrant_url else "local_embedded",
                "qdrant_path": qdrant_path,
                "qdrant_url": qdrant_url,
                "collection_name": collection_name,
                "indexed_points": indexed_docs,
                "sparse_index": "bm25",
                "bm25_path": bm25_path,
                "hybrid_fusion": config.get("fusion", "rrf"),
                "reranker_model": config.get("reranker_model", ""),
            },
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": get_git_commit(),
        },
        "config_snapshot": config,
    }
    version_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    snapshot["version_path"] = str(version_path)
    return snapshot


def get_git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or None
    except Exception:
        return None
