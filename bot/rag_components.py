from __future__ import annotations

import os
from pathlib import Path
from typing import List

import chromadb
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()


class DocumentChunk(BaseModel):
    text: str
    metadata: dict


class RetrievedResult(BaseModel):
    chunks: List[DocumentChunk]
    scores: List[float]
    query: str


class Embedder:
    def __init__(self, model_name: str | None = os.getenv("EMBEDDING_MODEL")):
        self.model = SentenceTransformer(model_name, trust_remote_code=True)

    def embed_chunks(self, chunks: List[DocumentChunk]) -> np.ndarray:
        texts = [chunk.text for chunk in chunks]
        return self.model.encode(texts, convert_to_numpy=True)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode(query, convert_to_numpy=True)


class VectorStore:
    def __init__(self, persist_dir: str):
        self.persist_path = Path(persist_dir).absolute()
        self.persist_path.mkdir(parents=True, exist_ok=True, mode=0o777)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_path),
            settings=chromadb.config.Settings(allow_reset=True, is_persistent=True),
        )
        self.collection = self.client.get_or_create_collection("ai_golf_brain_docs")

    def add_documents(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        ids = [
            f'{ch.metadata.get("source","kb")}-p{ch.metadata.get("page",1)}-c{ch.metadata.get("chunk_num",1)}'
            for ch in chunks
        ]
        self.collection.add(
            ids=ids,
            documents=[ch.text for ch in chunks],
            metadatas=[ch.metadata for ch in chunks],
            embeddings=embeddings.tolist(),
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        results = self.collection.query(query_embeddings=query_embedding.tolist(), n_results=top_k)
        return self._format_results(results)

    def _format_results(self, raw_results: dict) -> List[dict]:
        return [
            {"text": doc, "metadata": meta, "score": score}
            for doc, meta, score in zip(
                raw_results["documents"][0],
                raw_results["metadatas"][0],
                raw_results["distances"][0],
                strict=False,
            )
        ]


class Retriever:
    def __init__(self, vector_store: VectorStore, embedder: Embedder, hybrid_search: bool = True):
        self.vector_store = vector_store
        self.embedder = embedder
        self.hybrid_search = hybrid_search

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.5) -> RetrievedResult:
        query_embedding = self.embedder.embed_query(query)
        vector_results = self.vector_store.search(query_embedding, top_k)

        if self.hybrid_search:
            keyword_results = self._bm25_search(query, top_k)
            combined = self._combine_results(vector_results, keyword_results)
        else:
            combined = vector_results

        filtered = [res for res in combined if res["score"] >= score_threshold]
        return RetrievedResult(
            chunks=[DocumentChunk(text=res["text"], metadata=res["metadata"]) for res in filtered],
            scores=[float(res["score"]) for res in filtered],
            query=query,
        )

    def _bm25_search(self, query: str, top_k: int) -> List[dict]:
        collection = self.vector_store.collection.get()
        documents = collection["documents"]
        metadatas = collection["metadatas"] or [{}] * len(documents)

        tokenized_docs = [doc.lower().split() for doc in documents]
        bm25 = BM25Okapi(tokenized_docs)

        tokenized_query = query.lower().split()
        doc_scores = bm25.get_scores(tokenized_query)

        results = []
        for idx, score in enumerate(doc_scores):
            results.append({"text": documents[idx], "metadata": metadatas[idx], "score": score})

        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    def _combine_results(self, vector_results: list[dict], keyword_results: list[dict]) -> list[dict]:
        vector_scores = [res["score"] for res in vector_results]
        max_vector = max(vector_scores) if vector_scores else 1e-9
        keyword_scores = [res["score"] for res in keyword_results]
        max_keyword = max(keyword_scores) if keyword_scores else 1e-9

        combined: list[dict] = []
        for res in vector_results:
            score = res["score"] / max_vector * 0.6
            combined.append({**res, "score": min(max(score, 0), 1)})

        for res in keyword_results:
            score = res["score"] / max_keyword * 0.4
            combined.append({**res, "score": min(max(score, 0), 1)})

        return sorted(combined, key=lambda x: x["score"], reverse=True)

