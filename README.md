A retrieval-augmented generation (RAG) chatbot built with Streamlit, Sentence Transformers, PGVector, Supabase, and Groq.
The application allows users to upload PDF or TXT documents and ask questions about their contents. Relevant document chunks are retrieved using semantic similarity and provided to an LLM to generate answers.

### Tech Stack
Streamlit-> Web application UI
Supabase-> Database and file storage
PGVector-> Vector database for document embeddings
Sentence Transformers-> Generate document/query embeddings
Groq-> LLM inference
openai/gpt-oss-20b (chat agent) and openai/gpt-oss-120b (quiz agent) via Groq-> Answer and quiz generation
PyPDF-> PDF text extraction
NLTK-> Sentence tokenization
tiktoken-> Token counting

### Features
Upload PDF and TXT documents
Split documents into sentence-based chunks
Generate embeddings using all-MiniLM-L6-v2
Retrieve relevant document chunks using PGVector
Generate answers using Groq (gpt-oss models)
Create and switch between multiple chats
Persist chats and messages using Supabase
Store uploaded documents in Supabase Storage
Store document metadata in Supabase
Track chat token usage
Enforce a per-chat token limit
Include document filenames and page numbers in retrieved context
Generate quizzes for the documents uploaded while picking the number of questions and the difficulty of those questions

### Agents
DocumentAgent:
Message from the user goes to Groq API with a list of tools, the model answers the user or uses one of the tools. It stops after 9 rounds (steps) so as to not get stuck in a loop of trying to answer the users question. 
We use this agent to list all documents, search for specific documents, summarize a document, generate a quiz, list past quizzes, output quiz statistics
The summarization is done by splitting the chunks of a document, summarizing them and then merging them into one summary
Quiz agent:
We use this agent to generate quizzes for the user after the user selects a difficulty level and number of questions, default being 5 questions with medium difficulty. The quizzes are all stored in the database and are used by the user to analyse their progress.

## Database setup 
Run supabase/schema.sql in the Supabase SQL editor
Create the bucket
Set streamlit secrets 
Note: Tested on a local Postgres with stand-in auth and storage, not on a live Supabase project

## Supabase
# Tables
1. users
2. documents
3. chats
4. messages
5. quizzes
6. quiz_attempts
7. document_chunks

## Architecture
### Simple question answer:
Upload file -> Extract text and chunk -> Sentence transformer -> Make embeddings and store in PGVector -> User asks question -> Search embeddings -> Retrieve top relevant chunks -> use groq API to formulate the answer -> Output answer
### Quiz generation for particular topic from uploaded document:
Upload file -> Extract text and chunk -> Sentence transformer -> Make embeddings and store in PGVector -> User asks for questions about a particular topic -> Retrieve top relevant chunks -> Use Groq API to make questions using -> Multiple choice quiz
### Quiz generation of uploaded file
Upload file -> Extract text and chunk -> Sentence transformer -> Make embeddings and store in PGVector -> Retrieve top relevant chunks -> Use Groq API to make questions using -> Multiple choice quiz


## How to run the application
### Pre-requisites
Ensure that you have the following installed on your system
- Python 3.10 or above
- Git
- Supabase account
- Groq API key
- A Supabase project (free tier works)
### Clone repository
git clone https://github.com/tanmayaande-456/RAGPractice.git
### Install dependencies
pip install -r requirements.txt
### Configure secrets
Create `.streamlit/secrets.toml` (never commit it) with:
```
GROQ_API_KEY = "..."
SUPABASE_URL = "..."
SUPABASE_ANON_KEY = "..."          # the anon (public) key, NOT the service_role key
SUPABASE_STORAGE_BUCKET = "documents"
```
On Streamlit Cloud, put the same four values in the app's Secrets settings.
### Run the application
streamlit run rag.py

## PGVector setup
Supabase provides the pgvector extension.
To enable, run this command in SQL editor -> create extension if not exists vector with schema extensions;

## Testing
Extract PDF text ->	Text is successfully extracted with the page numbers
Chunk documents -> Text is divided into sentence-based chunks without losing sentences.
Count tokens -> Token count is calculated correctly for the provided text.
Retrieve chats -> Users chats are retreived
Retrieve messages -> Messages in a chat are retrieved in the correct order.
Retrieve documents-> Documents are retrieved in descending order of upload date.
Retrieve a specific document - > The correct document is returned using its ID.
Handle nonexistent documents -> None is returned when the document does not exist.
Track chat token usage-> Token counts are calculated while excluding quiz messages.
Detect duplicate documents	-> Existing documents are identified using their storage filenames.
Handle nonexistent document hashes -> No document is returned when the hash does not exist

### Run the tests
Create a `.env` file (never commit it) with: `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `TEST_USER_EMAIL`, `TEST_USER_PASSWORD`, and for the isolation tests `TEST_USER2_EMAIL`, `TEST_USER2_PASSWORD` (two separate test users in Supabase).
Then run: `python -m pytest tests/ -v`
The tests that need Supabase are skipped when these variables are missing. The isolation tests check that one user cannot read another user's chats.

## Evaluation (answer quality)
`eval/questions.json` has 15 questions (12 from the Software Engineering notes, 3 that are not in the document and must be refused) with the keywords each answer must contain.
Upload the Software Engineering PDF with the test user first, then run: `python eval/keyword_check.py`
It needs `.env` with `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `TEST_USER_EMAIL`, `TEST_USER_PASSWORD`, `GROQ_API_KEY`. Use `--reference` to check the keywords against the expected answers without calling the model.
Results are in `eval/results.md` (13/15 with the HNSW index; 10/12 in-document, 3/3 not-in-document).

## Known gaps
- The keyword check is exact-word matching, so some failures are correct answers with different wording.
- Answers can vary between runs, because the agent writes its own search queries.
- Answers sometimes show internal markers such as 【search_documents 0】.
- CI skips the Supabase and isolation tests when secrets are missing, and the isolation secrets (TEST_USER2_*) are not set in the workflow yet.
- The app, Supabase project and Groq key currently belong to the original author's accounts.
- Search ignores the document when choosing candidates, so users with many documents can get fewer chunks from the target document in quizzes.
- Ideas not done: re-ranking, hybrid (keyword + vector) search, rate-limit retry in the eval script.
