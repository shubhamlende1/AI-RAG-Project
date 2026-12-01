import logging
from pathlib import Path

from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_documents(docs_folder: str | Path | None = None) -> list[Document]:
    """Load TXT, PDF, DOCX, CSV, Markdown, and HTML files recursively.

    By default, use the docs folder next to this module, regardless of the
    caller's working directory. An empty folder returns an empty list;
    invalid folder paths and file loading errors are raised to the caller.
    Unsupported formats are skipped with a warning. Text files use UTF-8.
    PDFs produce Documents per page and CSV files per row. Scanned PDFs
    require OCR, which is not supported.
    """
    folder = (
        Path(docs_folder)
        if docs_folder is not None
        else Path(__file__).resolve().parent / "docs"
    )
    if not folder.exists():
        raise FileNotFoundError(f"Document folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Document path is not a folder: {folder}")

    documents: list[Document] = []
    for file_path in sorted(folder.rglob("*")):
        if not file_path.is_file():
            continue
        extension = file_path.suffix.lower()
        if extension in {".txt", ".md", ".markdown"}:
            documents.extend(TextLoader(str(file_path), encoding="utf-8").load())
        elif extension == ".pdf":
            documents.extend(PyPDFLoader(str(file_path)).load())
        elif extension == ".docx":
            documents.extend(Docx2txtLoader(str(file_path)).load())
        elif extension == ".csv":
            documents.extend(CSVLoader(str(file_path), encoding="utf-8").load())
        elif extension in {".html", ".htm"}:
            documents.extend(
                BSHTMLLoader(
                    str(file_path),
                    open_encoding="utf-8",
                    bs_kwargs={"features": "html.parser"},
                ).load()
            )
        else:
            logger.warning("Skipping unsupported document format: %s", file_path)

    for i, doc in enumerate(documents[:5]):  # Show first 5 documents
        print(f"\nDocument {i + 1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents
