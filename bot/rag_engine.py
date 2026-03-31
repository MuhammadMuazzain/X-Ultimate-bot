from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from .rag_components import DocumentChunk, Embedder, Retriever, VectorStore

from .prompts import OUT_OF_SCOPE_MESSAGE, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeDoc:
    title: str
    category: str
    content: str
    tags: list[str]
    source_file: str


class KnowledgeBaseLoader:
    def __init__(self, kb_dir: str, chunk_size: int = 512, chunk_overlap: int = 64):
        self.kb_dir = Path(kb_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load(self) -> list[KnowledgeDoc]:
        if not self.kb_dir.exists():
            self.kb_dir.mkdir(parents=True, exist_ok=True)
            return []

        docs: list[KnowledgeDoc] = []
        for p in sorted(self.kb_dir.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                docs.append(
                    KnowledgeDoc(
                        title=str(raw["title"]),
                        category=str(raw["category"]),
                        content=str(raw["content"]),
                        tags=[str(t) for t in (raw.get("tags") or [])],
                        source_file=p.name,
                    )
                )
            except Exception as e:
                logger.warning("Skipping invalid knowledge base file %s (%s)", p.name, e)
        return docs

    def to_chunks(self, docs: list[KnowledgeDoc]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for d in docs:
            header = f"Title: {d.title}\nCategory: {d.category}\nTags: {', '.join(d.tags)}\n\n"
            full_text = header + d.content.strip()
            chunks.extend(self._split_text_to_chunks(full_text, source=d.source_file, title=d.title))
        return chunks

    def _split_text_to_chunks(self, text: str, source: str, title: str) -> list[DocumentChunk]:
        # Preserve SuperBot's chunk splitting semantics (word-based length budget).
        words = text.split()
        out: list[DocumentChunk] = []
        current: list[str] = []
        current_len = 0
        chunk_num = 1

        for w in words:
            if current_len + len(w) + 1 > self.chunk_size:
                out.append(
                    DocumentChunk(
                        text=" ".join(current),
                        metadata={
                            "source": source,
                            "page": 1,
                            "chunk_num": chunk_num,
                            "title": title,
                        },
                    )
                )
                chunk_num += 1
                current = []
                current_len = 0

            current.append(w)
            current_len += len(w) + 1

        if current:
            out.append(
                DocumentChunk(
                    text=" ".join(current),
                    metadata={
                        "source": source,
                        "page": 1,
                        "chunk_num": chunk_num,
                        "title": title,
                    },
                )
            )

        return out


class AiGolfBrainRAG:
    def __init__(
        self,
        knowledge_base_dir: str,
        chroma_dir: str,
        embedding_model: str,
        grok_base_url: str,
        grok_model: str,
        grok_api_key: str,
    ):
        self.knowledge_base_dir = knowledge_base_dir
        self.chroma_dir = chroma_dir

        self.embedder = Embedder(model_name=embedding_model)
        self.vector_store = VectorStore(persist_dir=os.path.join(chroma_dir, "chroma"))
        # Use a bot-specific collection name (but keep Chroma mechanics intact).
        self.vector_store.collection = self.vector_store.client.get_or_create_collection(
            "ai_golf_brain_docs"
        )
        self.retriever = Retriever(vector_store=self.vector_store, embedder=self.embedder, hybrid_search=True)

        self._client = OpenAI(api_key=grok_api_key, base_url=grok_base_url)
        self._model = grok_model

        self._kb_loader = KnowledgeBaseLoader(knowledge_base_dir)

    def build_or_load_index(self) -> None:
        docs = self._kb_loader.load()
        if not docs:
            logger.warning("No knowledge base JSON files found in %s.", self.knowledge_base_dir)
            return

        chunks = self._kb_loader.to_chunks(docs)
        embeddings = self.embedder.embed_chunks(chunks)

        try:
            # Avoid duplicate adds by resetting collection if it already has data.
            # (Keeps behavior deterministic across restarts for local persistent usage.)
            existing = self.vector_store.collection.count()
            if existing:
                self.vector_store.client.delete_collection("ai_golf_brain_docs")
                self.vector_store.collection = self.vector_store.client.get_or_create_collection(
                    "ai_golf_brain_docs"
                )
        except Exception:
            # If count/delete isn't supported in an older Chroma config, just add.
            pass

        self.vector_store.add_documents(chunks, embeddings)
        logger.info("Indexed %d chunks from %d docs.", len(chunks), len(docs))

    def answer(self, user_text: str) -> str:
        user_text = (user_text or "").strip()
        if not user_text:
            return OUT_OF_SCOPE_MESSAGE

        retrieved = self.retriever.retrieve(user_text, top_k=5, score_threshold=0.5)
        if not retrieved.chunks:
            return OUT_OF_SCOPE_MESSAGE

        context = "\n\n".join(ch.text for ch in retrieved.chunks)
        prompt = self._format_prompt(context=context, question=user_text)
        text = self._grok_chat(prompt)
        return self._enforce_branding(text)

    def _format_prompt(self, context: str, question: str) -> str:
        # Keep the old "answer only from context" constraint, but in Ai Golf Brain voice.
        return (
            "Use ONLY the following knowledge base context. If the context does not contain the answer, say:\n"
            "\"That's outside my current knowledge. Love Your Game! 🏌️\"\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}\n"
        )

    def _grok_chat(self, user_prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=350,
        )
        return (resp.choices[0].message.content or "").strip()

    def _enforce_branding(self, text: str) -> str:
        t = (text or "").strip()
        if not t:
            return OUT_OF_SCOPE_MESSAGE
        if not t.endswith("🏌️ – Ai Golf Brain"):
            t = t.rstrip() + "\n\n🏌️ – Ai Golf Brain"
        return t

