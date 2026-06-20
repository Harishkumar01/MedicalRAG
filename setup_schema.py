import os
import oracledb
from dotenv import load_dotenv

load_dotenv()

ORACLE_USER = os.getenv("ORACLE_USER")
ORACLE_PASSWORD = os.getenv("ORACLE_PASSWORD")
ORACLE_DSN = os.getenv("ORACLE_DSN")

EMBEDDING_DIMENSIONS = 768


def get_connection():
    return oracledb.connect(
        user=ORACLE_USER,
        password=ORACLE_PASSWORD,
        dsn=ORACLE_DSN,
    )


def execute_ignore_error(cursor, sql, ignored_error_codes):
    try:
        cursor.execute(sql)
    except oracledb.DatabaseError as exc:
        error_obj = exc.args[0]
        if error_obj.code not in ignored_error_codes:
            raise


def main():
    with get_connection() as conn:
        cursor = conn.cursor()

        execute_ignore_error(
            cursor,
            """
            DROP TABLE medical_pdf_chunks PURGE
            """,
            ignored_error_codes=[942],
        )

        cursor.execute(
            f"""
            CREATE TABLE medical_pdf_chunks (
                chunk_id        NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                source_file     VARCHAR2(500),
                page_number     NUMBER,
                chunk_index     NUMBER,
                chunk_text      CLOB,
                embedding_model VARCHAR2(300),
                embedding       VECTOR({EMBEDDING_DIMENSIONS}, FLOAT32),
                created_at      TIMESTAMP DEFAULT SYSTIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE INDEX medical_pdf_chunks_src_idx
            ON medical_pdf_chunks (source_file, page_number)
            """
        )

        conn.commit()

    print("Schema created successfully.")


if __name__ == "__main__":
    main()