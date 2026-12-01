import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

import agent_answer
import embedding
import history_aware_agent_answer as history_agent
import retrival_pipeline
from agent_answer import ChatTurn


def response(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class HistoryAwareAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [Document(page_content="Microsoft acquired GitHub.", metadata={"source": "Microsoft.txt"})]

    @patch("history_aware_agent_answer.answer_question")
    @patch("history_aware_agent_answer.search_documents")
    @patch("history_aware_agent_answer.create_client")
    def test_first_turn_uses_original_question_without_rewriting(
        self, create_client: Mock, search: Mock, answer: Mock
    ) -> None:
        search.return_value = self.documents
        answer.return_value = "Microsoft. [1]"
        agent = history_agent.HistoryAwareAgent()

        result = agent.ask_question("Who acquired GitHub?")

        self.assertEqual(result, ("Microsoft. [1]", self.documents))
        create_client.assert_not_called()
        search.assert_called_once_with("Who acquired GitHub?")
        answer.assert_called_once()
        self.assertEqual(answer.call_args.args, ("Who acquired GitHub?", self.documents))
        self.assertEqual(agent.history, [ChatTurn("Who acquired GitHub?", "Microsoft. [1]")])

    @patch("history_aware_agent_answer.answer_question")
    @patch("history_aware_agent_answer.search_documents")
    @patch("history_aware_agent_answer.select_model", return_value="local-model")
    @patch("history_aware_agent_answer.create_client")
    def test_follow_up_rewrites_for_retrieval_and_sends_history_to_answer(
        self, create_client: Mock, select_model: Mock, search: Mock, answer: Mock
    ) -> None:
        client = create_client.return_value
        client.chat.completions.create.return_value = response("When did Microsoft acquire GitHub?")
        search.return_value = self.documents
        captured_history = []

        def generate(question: str, docs: list[Document], history: list[ChatTurn]) -> str:
            captured_history.extend(history)
            return "In 2018. [1]"

        answer.side_effect = generate
        agent = history_agent.HistoryAwareAgent()
        previous = ChatTurn("Who acquired GitHub?", "Microsoft. [1]")
        agent.history.append(previous)

        agent.ask_question("When did it happen?")

        select_model.assert_called_once_with(client)
        search.assert_called_once_with("When did Microsoft acquire GitHub?")
        self.assertEqual(captured_history, [previous])
        self.assertEqual(answer.call_args.args, ("When did it happen?", self.documents))
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[1:], [
            {"role": "user", "content": previous.question},
            {"role": "assistant", "content": previous.answer},
            {"role": "user", "content": "When did it happen?"},
        ])
        self.assertEqual(agent.history[-1], ChatTurn("When did it happen?", "In 2018. [1]"))

    @patch("history_aware_agent_answer.answer_question", side_effect=ValueError("answer failed"))
    @patch("history_aware_agent_answer.search_documents")
    def test_failure_does_not_add_a_turn(self, search: Mock, answer: Mock) -> None:
        search.return_value = self.documents
        agent = history_agent.HistoryAwareAgent()
        with self.assertRaisesRegex(ValueError, "answer failed"):
            agent.ask_question("Question?")
        self.assertEqual(agent.history, [])
        self.assertEqual(history_agent.HistoryAwareAgent().history, [])

    def test_blank_question_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            history_agent.HistoryAwareAgent().ask_question("  ")

    @patch("history_aware_agent_answer.select_model", return_value="local-model")
    @patch("history_aware_agent_answer.create_client")
    def test_empty_rewrite_is_an_error(self, create_client: Mock, select_model: Mock) -> None:
        create_client.return_value.chat.completions.create.return_value = response("  ")
        with self.assertRaisesRegex(ValueError, "empty rewritten question"):
            history_agent.standalone_question("When?", [ChatTurn("Who?", "Microsoft [1]")])

    @patch("history_aware_agent_answer.HistoryAwareAgent")
    @patch("builtins.input", side_effect=[" ", "Who?", "quit"])
    @patch("builtins.print")
    def test_chat_prints_answer_and_current_sources(
        self, output: Mock, input_mock: Mock, agent_class: Mock
    ) -> None:
        agent_class.return_value.ask_question.return_value = ("Microsoft. [1]", self.documents)
        history_agent.start_chat()
        agent_class.return_value.ask_question.assert_called_once_with("Who?")
        output.assert_any_call("Please enter a question.")
        output.assert_any_call("\n--- Answer ---\nMicrosoft. [1]")
        output.assert_any_call("[1] Microsoft.txt")
        output.assert_any_call("Goodbye!")

    @patch("history_aware_agent_answer.start_chat")
    def test_pipeline_launches_chat(self, start_chat: Mock) -> None:
        retrival_pipeline.main()
        start_chat.assert_called_once_with()


class AnswerQuestionTests(unittest.TestCase):
    @patch("agent_answer.select_model", return_value="local-model")
    @patch("agent_answer.create_client")
    def test_history_is_context_and_current_citations_are_validated(
        self, create_client: Mock, select_model: Mock
    ) -> None:
        client = create_client.return_value
        client.chat.completions.create.side_effect = [response("Answer [9]"), response("Answer [2]")]
        documents = [
            Document(page_content=" "),
            Document(page_content="Current evidence", metadata={"source": "current.txt"}),
        ]
        previous = ChatTurn("Earlier question?", "Earlier answer [9]")

        result = agent_answer.answer_question("Follow-up?", documents, [previous])

        self.assertEqual(result, "Answer [2]")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        messages = client.chat.completions.create.call_args_list[0].kwargs["messages"]
        self.assertIn("not evidence", messages[0]["content"])
        self.assertEqual(messages[1:3], [
            {"role": "user", "content": previous.question},
            {"role": "assistant", "content": previous.answer},
        ])
        self.assertIn("[2] Source: current.txt", messages[3]["content"])
        self.assertIn("Rewrite your answer", messages[-1]["content"])
        self.assertIn("[2]", messages[-1]["content"])

    @patch("agent_answer.select_model", return_value="local-model")
    @patch("agent_answer.create_client")
    def test_existing_two_argument_call_remains_supported(
        self, create_client: Mock, select_model: Mock
    ) -> None:
        client = create_client.return_value
        client.chat.completions.create.return_value = response("Answer [1]")
        self.assertEqual(
            agent_answer.answer_question("Question?", [Document(page_content="Evidence")]),
            "Answer [1]",
        )

    @patch("agent_answer.select_model", return_value="local-model")
    @patch("agent_answer.create_client")
    def test_invalid_citations_after_retry_raise(
        self, create_client: Mock, select_model: Mock
    ) -> None:
        create_client.return_value.chat.completions.create.side_effect = [
            response("Answer [3]"),
            response("Answer [3]"),
        ]
        with self.assertRaisesRegex(ValueError, "valid chunk citations"):
            agent_answer.answer_question("Question?", [Document(page_content="Evidence")])


class EmbeddingModelTests(unittest.TestCase):
    @patch("embedding.Embed4All")
    def test_cached_model_loads_without_download(self, embed: Mock) -> None:
        with TemporaryDirectory() as directory:
            Path(directory, "model.gguf").touch()
            with patch.object(embedding, "DEFAULT_MODEL_DIRECTORY", Path(directory)):
                embedding.NomicEmbeddings("model")
        embed.assert_called_once_with(model_name="model", allow_download=False)

    @patch("embedding.Embed4All")
    def test_missing_model_still_allows_download(self, embed: Mock) -> None:
        with TemporaryDirectory() as directory:
            with patch.object(embedding, "DEFAULT_MODEL_DIRECTORY", Path(directory)):
                embedding.NomicEmbeddings("model.gguf")
        embed.assert_called_once_with(model_name="model.gguf", allow_download=True)


if __name__ == "__main__":
    unittest.main()
