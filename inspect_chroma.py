import argparse
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a local Chroma collection.")
    parser.add_argument("--path", default="db/chroma_db", help="Chroma persistence directory")
    parser.add_argument("--collection", default="langchain", help="Collection name")
    parser.add_argument("--limit", type=positive_int, default=5, help="Maximum chunks to display")
    parser.add_argument("--offset", type=non_negative_int, default=0, help="Chunks to skip")
    parser.add_argument("--embeddings", action="store_true", help="Also display embedding vectors")
    args = parser.parse_args()

    database_path = Path(args.path)
    if not (database_path / "chroma.sqlite3").is_file():
        parser.error(f"No Chroma database found in {database_path}")

    client = chromadb.PersistentClient(path=str(database_path))
    try:
        collection = client.get_collection(args.collection, embedding_function=None)
    except NotFoundError:
        parser.error(f"Collection {args.collection!r} not found in {database_path}")

    include = ["documents", "metadatas"]
    if args.embeddings:
        include.append("embeddings")
    data = collection.get(limit=args.limit, offset=args.offset, include=include)

    print(f"Collection: {args.collection}")
    print(f"Total chunks: {collection.count()}")
    print(f"Showing {len(data['ids'])} chunks from offset {args.offset}")
    for index, chunk_id in enumerate(data["ids"]):
        print(f"\nID: {chunk_id}")
        print(f"Metadata: {data['metadatas'][index]}")
        print(f"Text: {data['documents'][index]}")
        if args.embeddings:
            print(f"Embedding: {data['embeddings'][index].tolist()}")


if __name__ == "__main__":
    main()
