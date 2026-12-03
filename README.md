# Local document question answering

Place documents in `docs/`, install the dependencies from `requirements.txt`,
and run `python DemoTest.py` to load, split, and embed them into the local
Chroma database. Re-running ingestion appends chunks and may create duplicates.
The Nomic embedding model is downloaded when it is not already cached; cached
models load locally without a model-catalog request.

Enable the local API server in GPT4All under Settings > Application > Advanced
and install the Llama 3.2 3B Instruct model. Disable LocalDocs in the server
chat so answers use the chunks retrieved by this project.

Run `python retrival_pipeline.py` (or `python history_aware_agent_answer.py`)
to start a chat. Follow-up questions use earlier turns to improve retrieval;
answers cite the current retrieved sources. Type `quit` or send EOF to exit.
Conversation history is kept only in memory and is lost when the chat ends.
Run from the project directory so the default `db/chroma_db` path resolves
to the database created during ingestion.

## Multimodal PDF extraction

`multi_modal_rag.py` extracts PDF elements before chunking, including images
as base64 payloads and tables as HTML when detected. Install the system
dependencies Poppler, Tesseract OCR, and libmagic (on macOS:
`brew install poppler tesseract libmagic`). High-resolution extraction may
download model files on its first run.

Run `python multi_modal_rag.py docs/attention-is-all-you-need.pdf` for element
and image/table counts. To inspect the extracted data in Python:

```python
from multi_modal_rag import partition_document

elements = partition_document("docs/attention-is-all-you-need.pdf")
images = [element for element in elements if element.category == "Image"]
tables = [element for element in elements if element.category == "Table"]
image_data = images[0].to_dict() if images else None
table_data = tables[0].to_dict() if tables else None
```
