"""会话数据持久化模块。

本文件使用 SQLite 保存消息、待办和执行日志。所有记录都带有 session
标识，因此不同窗口可以共享一个数据库而不会互相污染。Storage 统一
负责数据库读写，Agent Runtime 只依赖这些高层方法。
"""

import json
import sqlite3
from pathlib import Path


class Storage:
    """初始化数据库，并提供会话数据的增删查接口。"""

    # 初始化：建目录、建表
    def __init__(self, path):
        # 保存数据库路径，并确保数据库所在目录已经存在。
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # 首次启动时创建三张表；重复执行不会覆盖已有数据。
        with self.connect() as database:
            database.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    session TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY,
                    session TEXT NOT NULL,
                    text TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY,
                    session TEXT NOT NULL,
                    data TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def connect(self):
        """创建一个数据库连接，调用方通过 with 自动关闭连接。"""
        return sqlite3.connect(str(self.path))

    def append(self, session, message):
        """保存一条对话消息。"""
        serialized = json.dumps(message, ensure_ascii=False)
        with self.connect() as database:
            database.execute(
                "INSERT INTO messages(session, data) VALUES (?, ?)",
                (session, serialized),
            )

    def messages(self, session):
        """按写入顺序读取一个会话的全部消息。"""
        with self.connect() as database:
            rows = database.execute(
                "SELECT data FROM messages WHERE session = ? ORDER BY id",
                (session,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def log(self, session, item):
        """保存一条工具执行或模型处理日志。"""
        serialized = json.dumps(item, ensure_ascii=False)
        with self.connect() as database:
            database.execute(
                "INSERT INTO traces(session, data) VALUES (?, ?)",
                (session, serialized),
            )

    def trace(self, session):
        """读取一个会话的全部日志。"""
        with self.connect() as database:
            rows = database.execute(
                "SELECT data FROM traces WHERE session = ? ORDER BY id",
                (session,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def sessions(self):
        """列出所有已经产生过消息的会话 ID。"""
        with self.connect() as database:
            rows = database.execute(
                "SELECT DISTINCT session FROM messages ORDER BY session"
            ).fetchall()
        return [row[0] for row in rows]
