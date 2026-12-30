# StudyBuddy – AI Notes Assistant (Week 3)

StudyBuddy is a command-line AI study assistant that answers questions from
your own `.txt` study notes using a simple Retrieval-Augmented Generation
(RAG) pipeline.

## Features

- Loads multiple `.txt` files from `notes/`
- Splits notes into overlapping 500-word chunks (50-word overlap)
- Generates embeddings with Gemini `gemini-embedding-001`
- Caches embeddings in `embeddings_cache.json`
- Retrieves the top 3 relevant chunks using cosine similarity
- Generates answers grounded in retrieved note context
- Shows the source file and chunk used
- Returns a not-covered response when no chunk passes the similarity threshold

## Requirements

- Python 3.10+
- A Gemini API key
- Internet connection

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure your API key

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your Gemini API key.
Get a key at https://aistudio.google.com/app/apikey

Never commit `.env` or share your API key publicly.

### 4. Add your own notes

Place two to four `.txt` files in the `notes/` folder. Two sample notes are
included so you can test the project immediately.

### 5. Run StudyBuddy

```powershell
python main.py
```

Ask a question:

```text
/notes What are the three types of machine learning?
```

Other commands:

- `/reload` – reload notes after editing or adding files
- `/help` – show help
- `/exit` – quit

## Test cases

1. `/notes What is supervised learning?`
   - Expected: an answer based on `machine_learning.txt`.

2. `/notes Who invented the telephone?`
   - Expected: `This topic is not covered in my notes.`

## How the RAG pipeline works

1. Read note files.
2. Split note text into overlapping chunks.
3. Embed each chunk and cache its vector.
4. Embed the student's question.
5. Rank note chunks using cosine similarity.
6. Add the retrieved chunks to the Gemini prompt.
7. Ask Gemini to answer only from the supplied context.

## Project structure

```text
StudyBuddy_Week3_RAG/
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── embeddings_cache.json  # created automatically; ignored by Git
└── notes/
    ├── machine_learning.txt
    └── python_basics.txt
```

## Notes

The similarity threshold is a simple demo safeguard, not a guarantee that
every unsupported question will be rejected. Test it with your own notes and
adjust `MIN_SIMILARITY` if needed. For a production system, evaluate retrieval
quality and add stronger answer-grounding checks.

## Technologies

Python · Google Gen AI SDK · Gemini API · Text Embeddings · Cosine Similarity · RAG
