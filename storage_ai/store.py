"""Disk-backed lexical retrieval with one canonical copy of each passage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import re
import sqlite3

from .setup import ROOT

DEFAULT_DB = ROOT / "data" / "knowledge.sqlite3"
STOPWORDS = set("a an and are as at be been by can could did do does for from has have how i in is it its me my of on or our should that the their there these this to was we were what when where which who why will with would you your".split())
EXTENSIONS = {".txt", ".md", ".rst", ".py", ".js", ".ts", ".sql"}


@dataclass
class Passage:
    id: int
    title: str
    source: str
    text: str
    sha256: str

    @property
    def citation(self):
        return f"S{self.id}"

    def to_dict(self):
        return {**asdict(self), "citation": self.citation}


def chunk_text(text: str, size=1200, overlap=160):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a paragraph boundary so tables and explanations stay together.
            boundary = text.rfind("\n\n", start + size // 2, end)
            if boundary < 0:
                boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            yield start, chunk
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Overlap begins at a word boundary; do not feed severed words to the model.
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start


def document_files(root):
    if root.is_file():
        yield root
        return
    for directory, folders, filenames in os.walk(root, followlinks=False):
        folders[:] = sorted(name for name in folders if not name.startswith(".")
                            and not (Path(directory) / name).is_symlink())
        for name in sorted(filenames):
            yield Path(directory) / name


def document_chunks(text: str, title: str):
    headings = list(re.finditer(r"^#{1,6}\s+(.+)$", text, re.MULTILINE))
    starts = sorted({0, len(text), *(heading.start() for heading in headings)})
    sections = {heading.start(): heading.group(1).strip() for heading in headings}
    for start, end in zip(starts, starts[1:]):
        section = sections.get(start, "")
        label = title + (" — " + section if section and section != title else "")
        for offset, chunk in chunk_text(text[start:end]):
            yield start + offset, chunk, label


class Store:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA cache_size=-8192")
        self.db.execute("PRAGMA mmap_size=0")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
              id INTEGER PRIMARY KEY, source TEXT UNIQUE NOT NULL,
              title TEXT NOT NULL, sha256 TEXT NOT NULL,
              index_version INTEGER NOT NULL DEFAULT 1,
              imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
              title TEXT NOT NULL, text TEXT NOT NULL, offset INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
              title, text, content='chunks', content_rowid='id',
              tokenize='unicode61'
            );
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
              INSERT INTO passages(rowid,title,text) VALUES(new.id,new.title,new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
              INSERT INTO passages(passages,rowid,title,text)
                VALUES('delete',old.id,old.title,old.text);
            END;
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(documents)")}
        if "index_version" not in columns:
            self.db.execute("ALTER TABLE documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def ingest_text(self, text: str, source: str, title: str):
        digest = hashlib.sha256(text.encode()).hexdigest()
        old = self.db.execute("SELECT id,sha256,title,index_version FROM documents WHERE source=?",
                              (source,)).fetchone()
        if old and old["sha256"] == digest and old["title"] == title and old["index_version"] == 3:
            return {"source": source, "status": "unchanged", "chunks": 0}
        with self.db:
            if old:
                self.db.execute("DELETE FROM documents WHERE id=?", (old["id"],))
            cursor = self.db.execute("INSERT INTO documents(source,title,sha256,index_version) VALUES(?,?,?,3)",
                                     (source, title, digest))
            passages = list(document_chunks(text, title))
            self.db.executemany("INSERT INTO chunks(document_id,title,text,offset) VALUES(?,?,?,?)",
                                [(cursor.lastrowid, label, chunk, offset)
                                 for offset, chunk, label in passages])
        return {"source": source, "status": "updated" if old else "added", "chunks": len(passages)}

    def ingest(self, paths):
        results = []
        for argument in paths:
            root = Path(argument).expanduser().resolve()
            if not root.exists():
                raise FileNotFoundError(str(root))
            for path in document_files(root):
                if (not path.is_file() or path.is_symlink() or path.suffix.lower() not in EXTENSIONS
                        or any(p.startswith(".") for p in path.relative_to(root.parent if root.is_file() else root).parts)):
                    continue
                if path.stat().st_size > 10 * 1024 * 1024:
                    results.append({"source": str(path), "status": "skipped: larger than 10 MiB"})
                    continue
                try:
                    text = path.read_text(encoding="utf-8-sig")
                except UnicodeDecodeError:
                    results.append({"source": str(path), "status": "skipped: not UTF-8 text"})
                    continue
                if "\x00" in text:
                    continue
                title = next((line.lstrip("# ").strip()[:160] for line in text.splitlines()
                              if line.strip()), path.name)
                results.append(self.ingest_text(text, path.as_uri(), title))
        return results

    def remove(self, paths):
        """Drop imported files, or everything imported from a folder. Files on disk are not touched."""
        removed = []
        with self.db:
            for argument in paths:
                source = Path(argument).expanduser().resolve().as_uri()
                folder = source.rstrip("/") + "/"
                rows = self.db.execute(
                    "SELECT id,source FROM documents WHERE source=? OR substr(source,1,?)=? ORDER BY source",
                    (source, len(folder), folder)).fetchall()
                self.db.executemany("DELETE FROM documents WHERE id=?", [(row["id"],) for row in rows])
                removed.extend(row["source"] for row in rows)
        return removed

    def search(self, query: str, limit=4):
        words = re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE)
        words = list(dict.fromkeys(w for w in words if w not in STOPWORDS and len(w) > 1))[:24]
        if not words:
            return []
        # Quote all tokens: user/model text cannot become FTS query operators.
        expression = " OR ".join('"' + word.replace('"', '""') + '"' for word in words)
        rows = self.db.execute("""
            SELECT c.id,c.title,c.text,d.source,d.sha256
            FROM passages JOIN chunks c ON c.id=passages.rowid
            JOIN documents d ON d.id=c.document_id
            WHERE passages MATCH ? ORDER BY bm25(passages,2.0,1.0),c.id LIMIT ?
        """, (expression, max(1, min(limit, 12)))).fetchall()
        return [Passage(**dict(row)) for row in rows]

    def stats(self):
        return {"documents": self.db.execute("SELECT count(*) FROM documents").fetchone()[0],
                "passages": self.db.execute("SELECT count(*) FROM chunks").fetchone()[0],
                "database_bytes": self.path.stat().st_size}
