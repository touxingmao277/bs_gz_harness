import sqlite3
import json
from pathlib import Path

class Storage:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, session TEXT NOT NULL, text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS traces (id INTEGER PRIMARY KEY, session TEXT NOT NULL, data TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);''')
    def connect(self):
        return sqlite3.connect(str(self.path))
    def append(self, session, message):
        with self.connect() as db: db.execute('INSERT INTO messages(session,data) VALUES (?,?)', (session,json.dumps(message,ensure_ascii=False)))
    def messages(self, session):
        with self.connect() as db: return [json.loads(row[0]) for row in db.execute('SELECT data FROM messages WHERE session=? ORDER BY id',(session,))]
    def log(self, session, item):
        with self.connect() as db: db.execute('INSERT INTO traces(session,data) VALUES (?,?)',(session,json.dumps(item,ensure_ascii=False)))
    def trace(self, session):
        with self.connect() as db: return [json.loads(row[0]) for row in db.execute('SELECT data FROM traces WHERE session=? ORDER BY id',(session,))]
    def sessions(self):
        with self.connect() as db: return [row[0] for row in db.execute('SELECT DISTINCT session FROM messages ORDER BY session')]
