import sqlite3
from backend.config import DB_PATH, ARTIFACTS

def connect():
    ARTIFACTS.mkdir(exist_ok=True)
    con=sqlite3.connect(DB_PATH)
    con.row_factory=sqlite3.Row
    return con

def init_db():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS inspections(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            model TEXT NOT NULL,
            filename TEXT NOT NULL,
            status TEXT,
            score REAL,
            result_json TEXT,
            image_path TEXT,
            result_image_path TEXT
        )""")
