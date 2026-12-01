from gpt4all import Embed4All
from gpt4all.gpt4all import DEFAULT_MODEL_DIRECTORY, append_extension_if_missing
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class NomicEmbeddings(Embeddings):
    """Generate local GPT4All embeddings for retrieval."""

    def __init__(self, model_name: str) -> None:
        cached_model = DEFAULT_MODEL_DIRECTORY / append_extension_if_missing(model_name)
        self.client = Embed4All(model_name=model_name, allow_download=not cached_model.is_file())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.client.embed(texts, prefix="search_document")

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed(text, prefix="search_query")


def create_embedding(
    chunks: list[Document],
    model_name: str = "nomic-embed-text-v1.f16.gguf",
    persist_directory: str = "db/chroma_db",
) -> Chroma:
    """Embed chunks and return a persistent, searchable Chroma vector store.

    GPT4All runs locally and downloads the model if it is not already cached.
    Existing collections are appended to; repeated calls can add duplicates.
    Clear or rebuild collections created with another model before switching.
    Empty inputs are rejected and model and storage errors propagate.
    """
    if not chunks:
        raise ValueError("chunks must contain at least one document")

    model = NomicEmbeddings(model_name=model_name)
    return Chroma.from_documents(
        documents=chunks,
        embedding=model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )