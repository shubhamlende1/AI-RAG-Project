from load_files import load_documents
from split_documents import split_documents
from embedding import create_embedding


def main() -> None:
    documents = load_documents("docs")
    print(f"Loaded {len(documents)} documents.")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    embeddings = create_embedding(chunks)
    print(f"Created embeddings.")

if __name__ == '__main__':
    main()