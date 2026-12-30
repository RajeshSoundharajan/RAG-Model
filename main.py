import os
import json
import hashlib
import math
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise SystemExit(
        "GEMINI_API_KEY is missing. Add it to your .env file. "
        "Get a key from https://aistudio.google.com/app/apikey"
    )

client = genai.Client(api_key=API_KEY)

GENERATION_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
NOTES_DIR = Path("notes")
CACHE_FILE = Path("embeddings_cache.json")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

# Similarity threshold is a guard against passing obviously unrelated chunks.
# Tune this using your own notes and test questions.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.35"))


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def embed(text, task_type="RETRIEVAL_DOCUMENT"):
    """Generate one embedding vector using Gemini."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768,
        ),
    )
    if not response.embeddings:
        raise RuntimeError("Gemini returned no embedding.")
    return response.embeddings[0].values


def cosine_similarity(a, b):
    """Cosine similarity implemented with basic vector math."""
    if len(a) != len(b):
        raise ValueError("Embedding vectors must have the same dimensions.")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_cache():
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        print("Warning: cache could not be read; creating a fresh cache.")
        return {}


def save_cache(cache):
    CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False),
        encoding="utf-8"
    )


def make_cache_key(source, chunk):
    raw = f"{EMBEDDING_MODEL}|{source}|{chunk}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_notes_and_index():
    """Read .txt notes, chunk them, and embed only chunks not in cache."""
    NOTES_DIR.mkdir(exist_ok=True)
    note_files = sorted(NOTES_DIR.glob("*.txt"))

    if not note_files:
        print("No .txt notes found. Add files inside the notes/ folder.")
        return []

    cache = load_cache()
    records = []
    new_embeddings = 0

    for note_path in note_files:
        text = note_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            print(f"Skipping empty note: {note_path.name}")
            continue

        chunks = chunk_text(text)
        print(f"{note_path.name}: {len(chunks)} chunk(s)")

        for index, chunk in enumerate(chunks, start=1):
            cache_key = make_cache_key(note_path.name, chunk)

            if cache_key not in cache:
                print(f"  Embedding chunk {index}/{len(chunks)}...")
                cache[cache_key] = embed(chunk, "RETRIEVAL_DOCUMENT")
                new_embeddings += 1

            records.append({
                "source": note_path.name,
                "chunk_number": index,
                "text": chunk,
                "embedding": cache[cache_key],
            })

    save_cache(cache)
    print(f"Loaded {len(records)} chunk(s). New embeddings: {new_embeddings}.")
    print(f"Embedding cache: {CACHE_FILE}")
    return records


def retrieve(question, records, top_k=TOP_K):
    """Return the most relevant note chunks for a question."""
    if not records:
        return []

    question_vector = embed(question, "RETRIEVAL_QUERY")
    ranked = []

    for record in records:
        score = cosine_similarity(question_vector, record["embedding"])
        ranked.append((score, record))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = [
        {"score": score, **record}
        for score, record in ranked[:top_k]
        if score >= MIN_SIMILARITY
    ]
    return selected


def answer_from_notes(question, records):
    matches = retrieve(question, records)

    if not matches:
        return (
            "This topic is not covered in my notes. "
            "Please add relevant material to the notes folder."
        ), []

    context_parts = []
    for item in matches:
        context_parts.append(
            f"[Source: {item['source']} | Chunk: {item['chunk_number']}]\n"
            f"{item['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
You are StudyBuddy, an assistant that answers questions using ONLY the
study-note context supplied below.

Rules:
1. Use only facts explicitly supported by the context.
2. Do not use outside knowledge or make assumptions.
3. If the context does not contain enough information, reply exactly:
   "This topic is not covered in my notes."
4. Explain clearly in student-friendly language.
5. Do not invent citations or sources.

STUDY-NOTE CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
""".strip()

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
        ),
    )

    answer = response.text or "I could not generate an answer. Please try again."
    return answer.strip(), matches


def print_sources(matches):
    if not matches:
        return
    print("\nSources used:")
    for item in matches:
        print(
            f"- {item['source']} | chunk {item['chunk_number']} "
            f"| similarity {item['score']:.3f}"
        )


def main():
    print("=" * 60)
    print("        StudyBuddy - AI Notes Assistant (Week 3)")
    print("=" * 60)
    print("Preparing your notes and embeddings...")
    records = load_notes_and_index()

    print("\nCommands:")
    print("  /notes <question>  Ask using your own study notes")
    print("  /reload            Reload notes after adding/editing files")
    print("  /help              Show commands")
    print("  /exit              Quit StudyBuddy")
    print("\nExample: /notes What is machine learning?")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nStudyBuddy: Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"/exit", "exit", "quit"}:
            print("StudyBuddy: Goodbye!")
            break

        if user_input.lower() == "/help":
            print("Use /notes followed by your question.")
            print("Use /reload after changing files in notes/.")
            print("Use /exit to close the application.")
            continue

        if user_input.lower() == "/reload":
            records = load_notes_and_index()
            continue

        if user_input.lower().startswith("/notes"):
            question = user_input[len("/notes"):].strip()
            if not question:
                print("Usage: /notes <your question>")
                continue
            if not records:
                print("StudyBuddy: Add .txt files to notes/ and run /reload.")
                continue

            try:
                print("\nStudyBuddy: Searching your notes...")
                answer, matches = answer_from_notes(question, records)
                print(f"\nStudyBuddy: {answer}")
                print_sources(matches)
            except Exception as error:
                print(f"An error occurred: {error}")
                print("Check your internet connection, API key, and Gemini quota.")
            continue

        print("Please use /notes <question>. Type /help to see commands.")


if __name__ == "__main__":
    main()
