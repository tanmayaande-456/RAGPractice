import os
import uuid
import utils
from unittest.mock import MagicMock
import pytest
from supabase import create_client
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

REQUIRED = ["SUPABASE_URL", "SUPABASE_ANON_KEY", "TEST_USER_EMAIL", "TEST_USER_PASSWORD", "TEST_USER_EMAIL_2", "TEST_USER_PASSWORD_2"]

def fake_page(text):
    page = MagicMock()
    page.extract_text.return_value = text
    return page

@pytest.fixture(scope="session")
def client_and_user():
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        pytest.fail(f"Supabase test credentials not set: {', '.join(missing)}")

    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])
    auth = client.auth.sign_in_with_password({
        "email": os.environ["TEST_USER_EMAIL"],
        "password": os.environ["TEST_USER_PASSWORD"],
    })
    yield client, auth.user.id
    client.auth.sign_out()

@pytest.fixture(scope="session")
def other_user():
    email = os.environ["TEST_USER_EMAIL_2"]
    password = os.environ["TEST_USER_PASSWORD_2"]
    if not email or not password:
        pytest.fail("Set TEST_USER_EMAIL_2 and TEST_USER_PASSWORD_2 to run isolation tests")

    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])
    user = client.auth.sign_in_with_password({"email": email, "password": password}).user

    yield {"client": client, "user_id": user.id}
    client.auth.sign_out()

@pytest.fixture(scope="session")
def seeded(client_and_user):
    """Insert a known chat, messages and documents for the test user, then remove them."""
    client, user_id = client_and_user
    run = uuid.uuid4().hex[:8]  # keeps parallel CI runs from colliding

    chat = client.table("chats").insert({
        "userId": user_id,
        "title": f"CI test chat {run}",
    }).execute().data[0]

    messages = [
        {"chat_id": chat["id"], "role": "user", "content": "What is dynamic programming?",
         "created_at": "2026-01-01T10:00:00+00:00"},
        {"chat_id": chat["id"], "role": "assistant", "content": "It breaks problems into overlapping subproblems.",
         "created_at": "2026-01-01T10:01:00+00:00"},
        {"chat_id": chat["id"], "role": "quiz", "content": '{"questions": []}',
         "created_at": "2026-01-01T10:02:00+00:00"},
    ]
    client.table("messages").insert(messages).execute()

    documents = [
        {"id": f"{user_id}_ci_{run}_old", "userId": user_id, "original_filename": f"ci_{run}_notes.pdf",
         "storage_path": f"{user_id}/ci_{run}_notes.pdf", "storage_filename": f"ci_{run}_old",
         "mime_type": "application/pdf", "filesize": 1024, "uploaded_at": "2026-01-01T00:00:00+00:00"},
        {"id": f"{user_id}_ci_{run}_new", "userId": user_id, "original_filename": f"ci_{run}_lecture.txt",
         "storage_path": f"{user_id}/ci_{run}_lecture.txt", "storage_filename": f"ci_{run}_new",
         "mime_type": "text/plain", "filesize": 2048, "uploaded_at": "2026-01-02T00:00:00+00:00"},
    ]
    client.table("documents").insert(documents).execute()

    chunk = {
        "id": f"{documents[0]["id"]}_0",
        "document_id": documents[0]["id"],
        "userId": user_id,
        "content": "This is a test chunk belonging to User A.",
        "embedding": [0.1] * 384,
        "Filename": documents[0]["original_filename"],
        "pagenumber": 1
    }

    client.table("document_chunks").insert(chunk).execute()

    yield {
        "client": client,
        "user_id": user_id,
        "chat": chat,
        "messages": messages,
        "documents": documents,
        "chunks": [chunk]
    }

    # Cleanup runs even if tests fail
    client.table("messages").delete().eq("chat_id", chat["id"]).execute()
    client.table("document_chunks").delete().eq("document_id", seeded_document_id).eq("userId", user_id).execute()
    client.table("chats").delete().eq("id", chat["id"]).execute()
    for doc in documents:
        client.table("documents").delete().eq("id", doc["id"]).eq("userId", user_id).execute()

@pytest.fixture
def fake_reader(monkeypatch):
    """Replace utils.PdfReader so loadpdf never parses a real PDF.
    Call it with a list of page texts to set what the 'PDF' contains."""
    reader_class = MagicMock()
    monkeypatch.setattr(utils, "PdfReader", reader_class)

    def set_pages(texts):
        reader_class.return_value.pages = [fake_page(t) for t in texts]
        return reader_class

    return set_pages
