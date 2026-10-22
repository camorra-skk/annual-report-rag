import json
import re
import sys
from pathlib import Path

import chromadb
from pypdf import PdfReader

from dotenv import load_dotenv

# Must run before importing sentence_transformers so HF_HUB_OFFLINE from .env is picked up.
import anthropic
load_dotenv()

# Create a client. It reads ANTHROPIC_API_KEY from the environment.
anthropic_client = anthropic.Anthropic()

from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "infosys-ar-26.pdf"
OUTPUT_PATH = BASE_DIR / "infosys-ar-26_pages.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "infosys_ar_26_sat"

HEADER_RE = re.compile(r"^Infosys Integrated Annual Report 2025-26\s*$", re.MULTILINE)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_SIZE = 256
MIN_SCORE = 0.3  # retrieve() score = 1 - distance; chunks at or below this are dropped by ask()

def clean_text(text):
    """Remove the repeated running header and collapse extra blank lines."""
    text = HEADER_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text):
    """Split page text on full stops and hard line breaks.

    pypdf leaves a trailing space on wrapped lines, so " \n" is a soft wrap and
    is joined; a bare "\n" is a real line break (heading, table row, list item).
    Returns (sentence, offset) pairs, offset being the sentence's start in `text`.
    """
    joined, origin = [], []
    i = 0
    while i < len(text):
        joined.append(" " if text.startswith(" \n", i) else text[i])
        origin.append(i)
        i += 2 if text.startswith(" \n", i) else 1
    joined = "".join(joined)

    sentences = []
    line_start = 0
    for line in joined.split("\n"):
        start = 0
        breaks = [(m.start(), m.end()) for m in re.finditer(r"(?<=[.!?])\s+", line)]
        for end, next_start in breaks + [(len(line), len(line))]:
            piece = line[start:end]
            sentence = piece.strip()
            if sentence:
                lead = len(piece) - len(piece.lstrip())
                sentences.append((sentence, origin[line_start + start + lead]))
            start = next_start
        line_start += len(line) + 1
    return sentences


def overlap_tail(chunk, overlap):
    """Return the last `overlap` characters of `chunk`, starting on a word boundary."""
    if overlap <= 0 or len(chunk) <= overlap:
        return "" if overlap <= 0 else chunk
    tail = chunk[-overlap:]
    if not chunk[-overlap - 1].isspace():
        tail = tail.partition(" ")[2]
    return tail.strip()


def overlap_part(parts, overlap):
    """Build the overlap prefix for the next chunk as a (text, offset) part.

    `parts` are the (text, offset) pieces of the finished chunk, joined by single
    spaces. The offset points at where the tail starts in the page text.
    """
    tail = overlap_tail(" ".join(t for t, _ in parts), overlap)
    if not tail:
        return None
    remaining = len(tail)
    for text, offset in reversed(parts):
        if remaining <= len(text):
            return tail, offset + len(text) - remaining
        remaining -= len(text) + 1
    return tail, parts[0][1]


def chunk_text_by_sentence(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Pack whole sentences into chunks of about `chunk_size` characters.

    A sentence is never cut; one longer than `chunk_size` becomes its own chunk.
    Each chunk after the first starts with the last `overlap` characters of the
    previous chunk (trimmed to a word boundary) so context carries across the
    boundary; that prefix counts toward `chunk_size`. Chunks never span pages.
    Returns [{"text", "offset"}], offset being the chunk's start in `text`.
    """
    chunks = []
    parts = []
    current_len = 0
    for sentence, offset in split_sentences(text):
        if parts and current_len + 1 + len(sentence) > chunk_size:
            chunks.append({"text": " ".join(t for t, _ in parts), "offset": parts[0][1]})
            tail = overlap_part(parts, overlap)
            parts = [tail] if tail else []
            current_len = len(tail[0]) if tail else 0
        current_len += len(sentence) + (1 if parts else 0)
        parts.append((sentence, offset))
    if parts:
        chunks.append({"text": " ".join(t for t, _ in parts), "offset": parts[0][1]})
    return chunks


def extract_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        pages.append({"page": number, "chars": len(text), "text": text})
    return pages


def build_chunks(pages, source=PDF_PATH.name):
    """Chunk every page and tag each chunk with an id, source, page, index and offset."""
    chunks = []
    for p in pages:
        for index, chunk in enumerate(chunk_text_by_sentence(p["text"]), start=1):
            chunks.append(
                {
                    "id": f"p{p['page']}-c{index}",
                    "source": source,
                    "page": p["page"],
                    "index": index,
                    "char_offset": chunk["offset"],
                    "text": chunk["text"],
                }
            )
    return chunks


def add_to_chromadb(chunks,collection_name):
    """Store each chunk as its own entry in ChromaDB. The collection is rebuilt on every run."""
    model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass  # collection did not exist yet
    collection = client.create_collection(collection_name)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=model.encode(texts).tolist(),
            metadatas=[
                {
                    "source": c["source"],
                    "page": c["page"],
                    "chunk": c["index"],
                    "char_offset": c["char_offset"],
                }
                for c in batch
            ],
        )
        print(f"  stored {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    return collection


_model = None


def get_model():
    """Load the embedding model once and reuse it across retrieve() calls."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def retrieve(query, collection, top_k=3):
    """Return the `top_k` chunks of `collection` most relevant to `query`, closest first.

    Each result is {"text", "source", "page", "chunk", "char_offset", "distance"};
    a smaller distance means a closer match.
    """
    results = collection.query(
        query_embeddings=get_model().encode([query]).tolist(), n_results=top_k
    )
    return [
        {
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "chunk": meta["chunk"],
            "char_offset": meta["char_offset"],
            "distance": distance,
            "score": round(1 - distance, 4),
        }
        for text, meta, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def ingest(pdf_path, collection_name=COLLECTION_NAME):
    """Extract, chunk, embed and store a PDF in ChromaDB, returning the collection.

    Chunks are tagged with the PDF's file name as their source. The collection is
    rebuilt on every call. Prints page and chunk statistics along the way.
    """
    pdf_path = Path(pdf_path)
    pages = extract_pages(pdf_path)
    chunks = build_chunks(pages, source=pdf_path.name)

    empty = [p["page"] for p in pages if not p["text"]]
    sizes = [len(c["text"]) for c in chunks]
    print(f"Pages: {len(pages)}")
    print(f"Total characters: {sum(p['chars'] for p in pages)}")
    print(f"Total chunks (sentence-aware, up to {CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap): {len(chunks)}")
    if sizes:
        print(f"Chunk size avg {sum(sizes) / len(sizes):.0f}, min {min(sizes)}, max {max(sizes)}")
    print(f"Pages with no text ({len(empty)}): {empty}")

    print("Adding chunks to ChromaDB...")
    return add_to_chromadb(chunks, collection_name)


def get_claude_response(context,query):
    
    response = anthropic_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        system="""1. Only use the provided context — no outside knowledge
                  2. If the answer is not in the context, say "I don't know"
                  3. Behave as a technical advisor reading an annual report""",
        messages=[
                {
                    "role": "user",
                    "content": f"""Context:
                                {context}
                                Question: {query}"""
                }
                ]
        )

    return response.content[0].text


def ask(query,collection, min_score=MIN_SCORE):

    print("\nRunning query...")
    chunks = retrieve(query, collection)
    # print("Raw scores:", [(c["page"], c["score"]) for c in chunks])  # ← add this
    chunks_dict = [c for c in chunks if c["score"] > min_score]

    if not chunks_dict:                          # ← add this
        return {
            "answer": "I could not find relevant information in the document.",
            "sources": []
        }
    # print(json.dumps(chunks_dict, ensure_ascii=False, indent=2))

    context = format_context(chunks_dict)

    answer = get_claude_response(context,query)

    return {"answer": answer, "sources": chunks_dict}

def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context string for Claude."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        part = f"[Source {i} — Page {chunk['page']}]\n{chunk['text']}"
        parts.append(part)
    return "\n\n".join(parts)



def main():

    sys.stdout.reconfigure(encoding="utf-8")  # chunks contain characters like the rupee sign
    updated_collection = ingest(PDF_PATH,COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}' now holds {updated_collection.count()} entries ({CHROMA_PATH.name}/)")
    
    result = ask("What are the key risks to Infosys business?", updated_collection, min_score=0.1)
    print(result["answer"])
    print("Sources:")
    for i, chunk in enumerate(result["sources"], start=1):
        print(f"[Source {i} — Page {chunk['page']}]\n{chunk['text']}")

if __name__ == "__main__":
    main()
