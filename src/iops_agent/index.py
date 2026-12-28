"""Split the documents into chunks and store them in ChromaDB."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .embeddings import MAX_CHUNK_TOKENS, LocalEmbeddings, count_tokens


def load_documents(docs_dir: Path) -> list[Document]:
    paths = sorted(docs_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No .md files found in {docs_dir}")
    return [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in paths
    ]


def split_documents(documents: list[Document], chunk_tokens: int) -> list[Document]:
    """Split at headings first, then paragraphs, then sentences. Overlap is 20 percent."""
    if chunk_tokens > MAX_CHUNK_TOKENS:
        raise ValueError(f"The embedding model reads at most {MAX_CHUNK_TOKENS} tokens per chunk")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n## ", "\n\n", "\n", r"(?<=[.!?]) ", " ", ""],
        is_separator_regex=True,
        chunk_size=chunk_tokens,
        chunk_overlap=chunk_tokens // 5,
        length_function=count_tokens,
    )
    return splitter.split_documents(documents)


def fingerprint(settings: Settings) -> str:
    """Changes whenever the documents or the chunk size change."""
    digest = hashlib.sha256(str(settings.chunk_tokens).encode())
    for document in load_documents(settings.docs_dir):
        digest.update(f"\0{document.metadata['source']}\0{document.page_content}".encode())
    return digest.hexdigest()[:16]


def open_index(settings: Settings, embeddings: Embeddings | None = None) -> Chroma:
    """Open the stored index, building it when the documents or the chunk size have changed."""
    store = Chroma(
        collection_name=f"handbook-{fingerprint(settings)}",
        embedding_function=embeddings or LocalEmbeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    chunks = split_documents(load_documents(settings.docs_dir), settings.chunk_tokens)
    # Fixed ids make this safe to repeat after an interrupted build.
    if len(store.get(include=[])["ids"]) != len(chunks):
        store.add_documents(chunks, ids=[f"chunk-{i:05d}" for i in range(len(chunks))])
    return store
