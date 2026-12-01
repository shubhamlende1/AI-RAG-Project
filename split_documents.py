from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into character-based chunks while preserving metadata.

    Chunks are at most ``chunk_size`` characters. The splitter attempts to
    retain ``chunk_overlap`` characters between neighboring chunks, but
    natural separator boundaries can result in less overlap. Empty text
    produces no chunks. Each successful call prints the settings, total
    count, and full content of up to five chunks.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise TypeError("chunk_overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and less than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks (size: {chunk_size} characters, "
          f"overlap: {chunk_overlap} characters).")
    for i, chunk in enumerate(chunks[:5], start=1):
        print(f"\n--- Chunk {i} ---")
        print(f"Source: {chunk.metadata.get('source', 'Unknown')}")
        print(f"Length: {len(chunk.page_content)} characters")
        print("Content:")
        print(chunk.page_content)
        print("-" * 50)
    if len(chunks) > 5:
        print(f"\n... and {len(chunks) - 5} more chunks")
    return chunks