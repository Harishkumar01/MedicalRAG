import os
import array
import argparse
from typing import List

import numpy as np
import oracledb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

ORACLE_USER = os.getenv("ORACLE_USER")
ORACLE_PASSWORD = os.getenv("ORACLE_PASSWORD")
ORACLE_DSN = os.getenv("ORACLE_DSN")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "NeuML/pubmedbert-base-embeddings",
)


def get_connection():
    return oracledb.connect(
        user=ORACLE_USER,
        password=ORACLE_PASSWORD,
        dsn=ORACLE_DSN,
    )


def to_oracle_vector(values: np.ndarray) -> array.array:
    return array.array("f", values.astype(np.float32).tolist())


def embed_query(model: SentenceTransformer, query: str) -> array.array:
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    embedding = np.asarray(embedding, dtype=np.float32)
    return to_oracle_vector(embedding)


def retrieve_chunks(query: str, top_k: int = 5) -> List[dict]:
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query_vector = embed_query(model, query)

    sql = """
        SELECT
            chunk_id,
            source_file,
            page_number,
            chunk_index,
            chunk_text,
            VECTOR_DISTANCE(embedding, :query_vector, COSINE) AS distance
        FROM medical_pdf_chunks
        WHERE embedding_model = :embedding_model
        ORDER BY VECTOR_DISTANCE(embedding, :query_vector, COSINE)
        FETCH FIRST :top_k ROWS ONLY
    """

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            sql,
            query_vector=query_vector,
            embedding_model=EMBEDDING_MODEL_NAME,
            top_k=top_k,
        )

        results = []
        for row in cursor:
            chunk_id, source_file, page_number, chunk_index, chunk_text, distance = row

            if hasattr(chunk_text, "read"):
                chunk_text = chunk_text.read()

            results.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": source_file,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "distance": float(distance),
                    "similarity": 1.0 - float(distance),
                }
            )

    return results


def print_results(query: str, results: List[dict]):
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    if not results:
        print("No matching chunks found.")
        return

    for i, result in enumerate(results, start=1):
        print("\n" + "-" * 100)
        print(f"RESULT {i}")
        print(f"Source: {result['source_file']}")
        print(f"Page: {result['page_number']}")
        print(f"Chunk index: {result['chunk_index']}")
        print(f"Cosine distance: {result['distance']:.4f}")
        print(f"Similarity: {result['similarity']:.4f}")
        print("-" * 100)
        print(result["text"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "query",
        type=str,
        help="Medical question or search query",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve",
    )

    args = parser.parse_args()

    results = retrieve_chunks(args.query, top_k=args.top_k)
    print_results(args.query, results)


if __name__ == "__main__":
    main()