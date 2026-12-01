"""Interactive, session-only conversational retrieval using local GPT4All."""

from typing import Sequence

from langchain_core.documents import Document
from openai.types.chat import ChatCompletionMessageParam

from agent_answer import ChatTurn, answer_question, create_client, history_messages, select_model
from retrival_pipeline import search_documents


def standalone_question(question: str, history: Sequence[ChatTurn]) -> str:
    """Use previous turns to resolve references before searching documents."""
    if not question.strip():
        raise ValueError("Question must contain non-whitespace text.")
    if not history:
        return question

    client = create_client()
    model = select_model(client)
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "Rewrite the latest question as a standalone search question using "
                "the conversation to resolve references. Preserve the user's intent. "
                "Return only the rewritten question; do not answer it."
            ),
        }
    ]
    messages.extend(history_messages(history))
    messages.append({"role": "user", "content": question})
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=300,
    )
    if not response.choices or not response.choices[0].message.content:
        raise ValueError("GPT4All returned an empty rewritten question.")
    rewritten = response.choices[0].message.content.strip()
    if not rewritten:
        raise ValueError("GPT4All returned an empty rewritten question.")
    return rewritten


class HistoryAwareAgent:
    """Keep completed question-answer turns for one conversation."""

    def __init__(self) -> None:
        self.history: list[ChatTurn] = []

    def ask_question(self, question: str) -> tuple[str, list[Document]]:
        search_query = standalone_question(question, self.history)
        documents = search_documents(search_query)
        answer = answer_question(question, documents, history=self.history)
        self.history.append(ChatTurn(question=question, answer=answer))
        return answer, documents


def start_chat() -> None:
    agent = HistoryAwareAgent()
    print("Ask questions about your documents. Type 'quit' to exit.")
    while True:
        try:
            question = input("\nYour question: ")
        except EOFError:
            print("\nGoodbye!")
            return
        if question.strip().lower() == "quit":
            print("Goodbye!")
            return
        if not question.strip():
            print("Please enter a question.")
            continue
        answer, documents = agent.ask_question(question)
        print(f"\n--- Answer ---\n{answer}")
        print("\nSources:")
        for index, document in enumerate(documents, 1):
            if document.page_content.strip():
                print(f"[{index}] {document.metadata.get('source', 'unknown')}")


if __name__ == "__main__":
    start_chat()



# Synthetic Questions:

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"
