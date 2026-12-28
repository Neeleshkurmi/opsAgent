"""Local embeddings, so indexing and search need no API key and cost nothing."""

from functools import lru_cache

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer

# The model ignores everything after 256 tokens, two of which are its own markers.
# A longer chunk would be stored whole but only partly searchable.
MAX_CHUNK_TOKENS = 254


class LocalEmbeddings(Embeddings):
    """all-MiniLM-L6-v2, run on the CPU through ONNX."""

    def __init__(self) -> None:
        self._model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model(texts)] if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache
def _tokenizer() -> Tokenizer:
    model = ONNXMiniLM_L6_V2()
    model(["load"])  # downloads the model files on first use
    tokenizer = Tokenizer.from_str(model.tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)
