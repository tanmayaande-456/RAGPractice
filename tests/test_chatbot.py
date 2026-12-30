from utils import (
    count_tokens,
    load_text,
    chunk_text,
    chunk_pdf,
    get_chats,
    get_messages,
    get_documents,
    get_document_by_id,
    get_chat_token_count,
    document_exists_by_hash,
    loadpdf,
    clean_answer
)
import re

def test_load_text_decodes_utf8():
    data = "Hello, student!".encode("utf-8")

    assert load_text(data) == "Hello, student!"


def test_count_tokens_returns_positive_count():
    assert count_tokens("Hello, student!") > 0


def test_chunk_text_preserves_all_sentences():
    text = (
        "This is RAG chatbot. "
        "Chunks are made from documents. "
        "Groq generates answers."
    )

    chunks = chunk_text(text, chunk_size=2)

    assert len(chunks) == 2
    assert chunks[0]["Page number"] == 0
    assert "This is RAG chatbot." in chunks[0]["Text"]
    assert "Groq generates answers." in chunks[1]["Text"]


def test_chunk_pdf_preserves_page_numbers():
    pages = [
        {
            "Page number": 3,
            "Text": "First sentence. Second sentence."
        }
    ]

    chunks = chunk_pdf(pages, chunk_size=1)

    assert len(chunks) == 2
    assert all(chunk["Page number"] == 3 for chunk in chunks)
    assert chunks[0]["Text"] == "First sentence."
    assert chunks[1]["Text"] == "Second sentence."

def test_get_chats_includes_seeded_chat(seeded):
    chats = get_chats(seeded["client"], seeded["user_id"])
    assert seeded["chat"]["id"] in [c["id"] for c in chats]
    assert all(c["userId"] == seeded["user_id"] for c in chats)


def test_get_messages_returns_seeded_messages_in_order(seeded):
    messages = get_messages(seeded["client"], seeded["chat"]["id"])
    assert [m["role"] for m in messages] == ["user", "assistant", "quiz"]
    assert messages[0]["content"] == "What is dynamic programming?"


def test_get_messages_unknown_chat_returns_empty_list(seeded):
    assert get_messages(seeded["client"], -1) == []


def test_get_documents_returns_seeded_documents_newest_first(seeded):
    documents = get_documents(seeded["client"], seeded["user_id"])
    seeded_ids = {d["id"] for d in seeded["documents"]}
    ours = [d["id"] for d in documents if d["id"] in seeded_ids]
    assert ours == [seeded["documents"][1]["id"], seeded["documents"][0]["id"]]


def test_get_document_by_id_returns_matching_document(seeded):
    expected = seeded["documents"][0]
    document = get_document_by_id(seeded["client"], seeded["user_id"], expected["id"])
    assert document["original_filename"] == expected["original_filename"]


def test_get_document_by_id_returns_none_when_missing(seeded):
    assert get_document_by_id(seeded["client"], seeded["user_id"], "does-not-exist") is None


def test_get_chat_token_count_skips_quiz_messages(seeded):
    expected = sum(count_tokens(m["content"]) for m in seeded["messages"] if m["role"] != "quiz")
    assert get_chat_token_count(seeded["client"], seeded["chat"]["id"]) == expected

def test_document_exists_by_hash(seeded):
    expected = seeded["documents"][0]
    found = document_exists_by_hash(seeded["client"], seeded["user_id"], expected["storage_filename"])
    assert found is not None
    assert found["id"] == expected["id"]

def test_document_exists_by_hash_nonexistent_hash(seeded):
    assert document_exists_by_hash(seeded["client"], seeded["user_id"], "testing_purpose_doc") is None

def test_loadpdf_text_pnumber(fake_reader):
    fake_reader(["Page one text", "Page two text"])

    assert loadpdf(b"any bytes") == [
        {"Page number": 1, "Text": "Page one text"},
        {"Page number": 2, "Text": "Page two text"},
    ]


def test_loadpdf_skips_empty(fake_reader):
    fake_reader(["First", "", None, "Fourth"])

    pages = loadpdf(b"any bytes")

    assert [p["Page number"] for p in pages] == [1, 4]
    assert [p["Text"] for p in pages] == ["First", "Fourth"]


def test_loadpdf_no_text(fake_reader):
    fake_reader(["", None])

    assert loadpdf(b"any bytes") == []


def test_loadpdf_no_pages(fake_reader):
    fake_reader([])

    assert loadpdf(b"any bytes") == []


def test_loadpdf_bytes_pdfreader(fake_reader):
    reader_class = fake_reader(["Text"])

    loadpdf(b"%PDF-fake-content")

    reader_class.assert_called_once()
    stream = reader_class.call_args.args[0]
    assert stream.read() == b"%PDF-fake-content"

def test_isolation_users_are_different(seeded, other_user):
    assert seeded["user_id"] != other_user["user_id"]

def test_other_user_does_not_see_chat_in_own_list(seeded, other_user):
    chats = get_chats(other_user["client"], other_user["user_id"])
    assert seeded["chat"]["id"] not in [c["id"] for c in chats]


def test_spoofed_user_id_returns_no_chats(seeded, other_user):
    assert get_chats(other_user["client"], seeded["user_id"]) == []


def test_other_user_cannot_delete_chat(seeded, other_user):
    other_user["client"].table("chats").delete().eq("id", seeded["chat"]["id"]).execute()

    still_there = get_chats(seeded["client"], seeded["user_id"])
    assert seeded["chat"]["id"] in [c["id"] for c in still_there]

def test_other_user_cannot_see_other_messages(seeded, other_user):
    messages = get_messages(other_user["client"], seeded["chat"]["id"])
    assert len(messages) ==0

def test_other_user_cannot_see_other_documents(seeded, other_user):
    docs = get_documents(other_user["client"], seeded["user_id"])
    assert len(docs) == 0

def test_other_user_cannot_access_other_chunks(seeded, other_user):
    user_a = seeded["client"].table("document_chunks").select("*").eq("userId", seeded["user_id"]).execute()
    assert len(user_a.data) >= 1
    user_b = other_user["client"].table("document_chunks") .select("*").eq("userId", seeded["user_id"]).execute()
    assert user_b.data == []

def test_clean_answer():
    answer = "Study chapter 1. 【search_documents 0】"
    expected= re.sub(r'【[^】]*】', '', answer).strip()
    answer = clean_answer(answer)
    assert re.search('【[^】]*】', answer) is None
    assert answer == expected