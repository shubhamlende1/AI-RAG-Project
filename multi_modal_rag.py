"""Extract multimodal elements from a PDF before chunking."""

import argparse
from pathlib import Path

from unstructured.documents.elements import Element
from unstructured.partition.pdf import partition_pdf


def partition_document(file_path: str | Path) -> list[Element]:
    """Extract PDF elements, including table HTML and base64 image payloads."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {path}")

    return partition_pdf(
        filename=str(path),
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract elements from a PDF.")
    parser.add_argument("file_path", type=Path, help="Path to the PDF file")
    args = parser.parse_args()

    elements = partition_document(args.file_path)
    images = [element for element in elements if element.category == "Image"]
    tables = [element for element in elements if element.category == "Table"]
    print(f"Extracted {len(elements)} elements")
    print(f"Element types: {', '.join(sorted({type(element).__name__ for element in elements}))}")
    print(f"Found {len(images)} images and {len(tables)} tables")
