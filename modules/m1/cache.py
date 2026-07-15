"""Caché para resultados de explicaciones."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional, Dict, Any
from loguru import logger

class ExplanationCache:
    """SQLite cache para resultados de SHAP/LIME/ELI5."""
    
    def __init__(self, db_path: str = "./data/explanation_cache.db", ttl: int = 86400):
        self.db_path = Path(db_path)
        self.ttl = ttl
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    result TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()
    
    def _make_key(self, dataset: str, model: str, method: str, instance_idx: int = -1) -> str:
        """Genera clave única para la explicación."""
        data = {"dataset": dataset, "model": model, "method": method, "instance": instance_idx}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    
    def get(self, dataset: str, model: str, method: str, instance_idx: int = -1) -> Optional[Dict]:
        """Recupera explicación cacheada."""
        key = self._make_key(dataset, model, method, instance_idx)
        now = time.time()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT result, expires_at FROM cache WHERE key = ?",
                (key,)
            )
            row = cursor.fetchone()
            if row is None:
                return None
            result, expires_at = row
            if now > expires_at:
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                conn.commit()
                return None
            conn.execute("UPDATE cache SET hit_count = hit_count + 1 WHERE key = ?", (key,))
            conn.commit()
            return json.loads(result)
    
    def set(self, dataset: str, model: str, method: str, result: Dict, 
            instance_idx: int = -1, ttl: Optional[int] = None):
        """Guarda explicación en caché."""
        key = self._make_key(dataset, model, method, instance_idx)
        now = time.time()
        expires_at = now + (ttl or self.ttl)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO cache (key, result, created_at, expires_at, hit_count)
                VALUES (?, ?, ?, ?, 0)""",
                (key, json.dumps(result, default=str), now, expires_at)
            )
            conn.commit()
    
    def stats(self) -> Dict:
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            hits = conn.execute("SELECT SUM(hit_count) FROM cache").fetchone()[0] or 0
        return {"total_entries": total, "total_hits": hits, "hit_rate": hits / max(total, 1)}