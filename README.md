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
