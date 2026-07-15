"""Cache layer for LLM responses."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional
from loguru import logger


class LLMCache:
    """SQLite-based cache for LLM responses."""

    def __init__(self, db_path: str = "./data/llm_cache.db", ttl: int = 86400):
        self.db_path = Path(db_path)
        self.ttl = ttl
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Crear una nueva conexión (no compartida entre operaciones)."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")  # Mejor concurrencia
        return conn

    def _init_db(self) -> None:
        conn = self._get_connection()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    metadata TEXT,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()
        finally:
            conn.close()  # 🔑 Cierre explícito para liberar lock
        logger.info(f"LLM cache initialized at {self.db_path}")

    def _make_key(self, prompt: str, model: str, temperature: float, **kwargs) -> str:
        key_data = {
            "prompt": prompt,
            "model": model,
            "temperature": temperature,
            "kwargs": {k: v for k, v in sorted(kwargs.items()) if k != "stream"},
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def get(self, prompt: str, model: str, temperature: float, **kwargs) -> Optional[str]:
        key = self._make_key(prompt, model, temperature, **kwargs)
        now = time.time()

        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT response, expires_at FROM cache WHERE key = ?",
                (key,)
            )
            row = cursor.fetchone()

            if row is None:
                return None

            response, expires_at = row
            if now > expires_at:
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                conn.commit()
                return None

            conn.execute("UPDATE cache SET hit_count = hit_count + 1 WHERE key = ?", (key,))
            conn.commit()
            return response
        finally:
            conn.close()  # 🔑 Cierre explícito

    def set(self, prompt: str, response: str, model: str, temperature: float,
            metadata: Optional[Dict[str, Any]] = None, ttl: Optional[int] = None, **kwargs) -> None:
        key = self._make_key(prompt, model, temperature, **kwargs)
        now = time.time()
        expires_at = now + (ttl or self.ttl)

        conn = self._get_connection()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO cache
                (key, response, metadata, created_at, expires_at, hit_count)
                VALUES (?, ?, ?, ?, ?, 0)""",
                (key, response, json.dumps(metadata or {}), now, expires_at)
            )
            conn.commit()
        finally:
            conn.close()  # 🔑 Cierre explícito

    def stats(self) -> Dict[str, Any]:
        conn = self._get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            hits = conn.execute("SELECT SUM(hit_count) FROM cache").fetchone()[0] or 0
            return {"total_entries": total, "total_hits": hits, "hit_rate": hits / max(total, 1)}
        finally:
            conn.close()  # 🔑 Cierre explícito