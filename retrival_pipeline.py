from langchain_chroma import Chroma
from langchain_core.documents import Document

from embedding import NomicEmbeddings


def search_documents(
    query: str,
    k: int = 5,
    model_name: str = "nomic-embed-text-v1.f16.gguf",
    persist_directory: str = "db/chroma_db",
) -> list[Document]:
    """Retrieve documents using the same local embeddings used for ingestion."""
    if not query.strip():
        raise ValueError("query must contain non-whitespace text")
    if k < 1:
        raise ValueError("k must be at least 1")

    model = NomicEmbeddings(model_name=model_name)
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=model,
        collection_metadata={"hnsw:space": "cosine"},
    )
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def main() -> None:
    from history_aware_agent_answer import start_chat

    start_chat()


if __name__ == "__main__":
    main()


# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"
