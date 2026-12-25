"""Create the SQLite database and its tables from schema.sql.

Run from the project root:
    python -m app.db.init_db
"""

from pathlib import Path

from app.db.connection import DEFAULT_DB_PATH, get_connection

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema.sql"


def create_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the database file (if missing) and every table in schema.sql.

    Safe to run more than once: the schema uses IF NOT EXISTS.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    connection = get_connection(db_path)
    try:
        connection.executescript(schema_sql)
        connection.commit()
    finally:
        connection.close()


def list_tables(db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Return the names of all user tables in the database, sorted by name."""
    connection = get_connection(db_path)
    try:
        rows = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()
    finally:
        connection.close()
    return [row["name"] for row in rows]


if __name__ == "__main__":
    create_database()
    print(f"Database ready at {DEFAULT_DB_PATH}")
    print("Tables:", ", ".join(list_tables()))
