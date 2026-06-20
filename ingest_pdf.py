import os
import re
import array
from dataclasses import dataclass
from typing import List

import numpy as np
import oracledb
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

ORACLE_USER = os.getenv("ORACLE_USER")
ORACLE_PASSWORD = os.getenv("ORACLE_PASSWORD")
ORACLE_DSN = os.getenv("ORACLE_DSN")

PDF_PATH = os.getenv("PDF_PATH", "pdfs\\medical-data.pdf")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "NeuML/pubmedbert-base-embeddings",
)

CHUNK_SIZE_WORDS = 260
CHUNK_OVERLAP_WORDS = 60
BATCH_SIZE = 16


@dataclass
class Chunk:
    source_file: str
    page_number: int
    chunk_index: int
    text: str


def get_connection():
    return oracledb.connect(
        user=ORACLE_USER,
        password=ORACLE_PASSWORD,
        dsn=ORACLE_DSN,
    )


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: str) -> List[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = normalize_text(text)
        if text:
            pages.append((i, text))

    return pages


def chunk_text_by_words(
    text: str,
    chunk_size_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> List[str]:
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

        start = max(0, end - overlap_words)

    return chunks


def build_chunks(pdf_path: str) -> List[Chunk]:
    source_file = os.path.basename(pdf_path)
    pages = extract_pdf_pages(pdf_path)

    all_chunks: List[Chunk] = []

    for page_number, page_text in pages:
        page_chunks = chunk_text_by_words(page_text)

        for idx, chunk in enumerate(page_chunks):
            all_chunks.append(
                Chunk(
                    source_file=source_file,
                    page_number=page_number,
                    chunk_index=idx,
                    text=chunk,
                )
            )

    return all_chunks


def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    return np.asarray(embeddings, dtype=np.float32)


def to_oracle_vector(values: np.ndarray) -> array.array:
    return array.array("f", values.tolist())


def clear_existing_pdf_rows(conn, source_file: str):
    cursor = conn.cursor()
    cursor.execute(
        """
        DELETE FROM medical_pdf_chunks
        WHERE source_file = :source_file
        """,
        source_file=source_file,
    )
    conn.commit()


def insert_chunks(conn, chunks: List[Chunk], embeddings: np.ndarray):
    cursor = conn.cursor()

    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        rows.append(
            {
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.text,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "embedding": to_oracle_vector(embedding),
            }
        )

    cursor.executemany(
        """
        INSERT INTO medical_pdf_chunks (
            source_file,
            page_number,
            chunk_index,
            chunk_text,
            embedding_model,
            embedding
        )
        VALUES (
            :source_file,
            :page_number,
            :chunk_index,
            :chunk_text,
            :embedding_model,
            :embedding
        )
        """,
        rows,
    )

    conn.commit()


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(f"Extracting and chunking PDF: {PDF_PATH}")
    chunks = build_chunks(PDF_PATH)

    if not chunks:
        raise RuntimeError(
            "No text chunks were extracted from the PDF. "
            "If this is a scanned PDF, OCR is required before ingestion."
        )

    print(f"Extracted {len(chunks)} chunks.")

    source_file = os.path.basename(PDF_PATH)

    with get_connection() as conn:
        print(f"Deleting existing rows for source_file={source_file}")
        clear_existing_pdf_rows(conn, source_file)

        print("Embedding and inserting chunks...")
        for start in tqdm(range(0, len(chunks), BATCH_SIZE)):
            batch_chunks = chunks[start : start + BATCH_SIZE]
            batch_texts = [chunk.text for chunk in batch_chunks]
            batch_embeddings = embed_texts(model, batch_texts)
            insert_chunks(conn, batch_chunks, batch_embeddings)

    print("PDF ingestion completed successfully.")


if __name__ == "__main__":
    main()