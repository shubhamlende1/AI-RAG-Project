import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multi_modal_rag import partition_document


class PartitionDocumentTests(unittest.TestCase):
    @patch("multi_modal_rag.partition_pdf")
    def test_partition_preserves_elements_and_uses_multimodal_options(self, partition_pdf):
        elements = [object(), object()]
        partition_pdf.return_value = elements
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.pdf"
            path.touch()
            self.assertIs(partition_document(path), elements)
            partition_pdf.assert_called_once_with(
                filename=str(path),
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True,
            )

    @patch("multi_modal_rag.partition_pdf")
    def test_missing_file_raises_before_partitioning(self, partition_pdf):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                partition_document(Path(directory) / "missing.pdf")
        partition_pdf.assert_not_called()


if __name__ == "__main__":
    unittest.main()
