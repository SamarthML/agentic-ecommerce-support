"""The single place where the app opens a SQLite connection.

SQLite does not enforce foreign keys unless each connection turns them on.
Opening every connection through get_connection() makes sure we never forget.
"""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Project root is two folders up from this file: app/db/connection.py -> project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
# Everything the app writes: databases, search index and log. Docker points this to a volume.
DATA_DIR: Path = Path(os.environ.get("APP_DATA_DIR") or PROJECT_ROOT / "data")
DEFAULT_DB_PATH: Path = DATA_DIR / "store.db"


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a connection to the SQLite file at db_path with foreign keys turned on.

    Rows come back as sqlite3.Row, so columns can be read by name: row["status"].
    The caller is responsible for closing the connection.
    """
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


@contextmanager
def open_db(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Use as `with open_db(path) as conn:`. The connection is always closed."""
    connection = get_connection(db_path)
    try:
        yield connection
    finally:
        connection.close()
