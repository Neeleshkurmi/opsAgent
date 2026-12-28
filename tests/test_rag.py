import json
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from iops_agent.config import Settings
from iops_agent.embeddings import count_tokens
from iops_agent.index import load_documents, open_index, split_documents
from iops_agent.llm import create_llm
from iops_agent.rag import cited_sources, is_complete, write_answer

ROOT = Path(__file__).parent.parent


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, docs_dir=ROOT / "data/handbook", chroma_dir=tmp_path)


def fake_llm(text):
    return GenericFakeChatModel(messages=iter([AIMessage(text)]))


@pytest.mark.parametrize("size", [64, 128, 254])
def test_chunks_fit_the_embedding_model(settings, size):
    chunks = split_documents(load_documents(settings.docs_dir), size)
    assert max(count_tokens(chunk.page_content) for chunk in chunks) <= size


def test_chunk_larger_than_model_window_is_rejected():
    with pytest.raises(ValueError, match="at most 254"):
        split_documents([], 255)


def test_every_question_points_at_text_that_exists_once():
    documents = {
        d.metadata["source"]: d.page_content for d in load_documents(ROOT / "data/handbook")
    }
    lines = (ROOT / "evals/questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    assert len(questions) == 50
    for question in questions:
        found = [name for name, text in documents.items() if question["evidence"] in text]
        assert found == [question["source"]]


def test_index_is_reused_and_rebuilt_when_documents_change(settings, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Lunch is at noon.", encoding="utf-8")
    changed = settings.model_copy(update={"docs_dir": docs})
    first = open_index(changed)
    assert len(first.get()["ids"]) == len(open_index(changed).get()["ids"]) == 1

    (docs / "a.md").write_text("Lunch is at one.", encoding="utf-8")
    assert open_index(changed).get()["documents"] == ["Lunch is at one."]


@pytest.mark.parametrize("reply", ["At least 14 characters [1].", "At least 14 characters【1】."])
def test_answer_uses_retrieved_text_and_names_the_source(settings, reply):
    question = "What's the minimum password length?"
    chunks = open_index(settings).similarity_search(question, k=3)
    text = write_answer(fake_llm(reply), question, chunks)
    assert "at least 14 characters" in chunks[0].page_content
    assert cited_sources(text, chunks) == ["05-access-and-passwords.md"]


def test_cited_sources_ignores_numbers_that_do_not_exist():
    chunks = [
        Document("x", metadata={"source": "a.md"}),
        Document("y", metadata={"source": "b.md"}),
    ]
    assert cited_sources("One [2]. Two [1, 2]. Three [9].", chunks) == ["b.md", "a.md"]


@pytest.mark.parametrize(
    "text",
    ["Yes.", "Yes, 6 days [1].", "Yes. [1]", "Yes. [1][2]", 'It says "no."', "No [1]. [2, 3]"],
)
def test_finished_replies_are_accepted(text):
    assert is_complete(text)


@pytest.mark.parametrize("text", ["", "Leave request 1 for Lena Fischer has", "You may take 6 [1]"])
def test_cut_off_replies_are_detected(text):
    assert not is_complete(text)


def test_cut_off_reply_is_written_again():
    llm = GenericFakeChatModel(messages=iter([AIMessage("You may"), AIMessage("You may go.")]))
    assert write_answer(llm, "May I go?", []) == "You may go."


def test_aicredits_request_allows_tool_calls():
    llm = create_llm(Settings(_env_file=None, llm_provider="aicredits", aicredits_api_key="x"))
    payload = llm._get_request_payload("hi")
    assert str(llm.openai_api_base) == "https://api.aicredits.in/v1"
    assert (payload["model"], payload["reasoning_effort"]) == ("openai/gpt-6-luna", "none")
    assert "messages" in payload  # the Chat Completions format, not Responses


def test_missing_key_is_named():
    with pytest.raises(RuntimeError, match="AICREDITS_API_KEY"):
        create_llm(Settings(_env_file=None, llm_provider="aicredits"))
