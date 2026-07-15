"""Database setup and schema management."""
import sqlite3
from pathlib import Path
from typing import Optional
from loguru import logger
from contextlib import contextmanager


class Database:
    """SQLite database manager."""

    def __init__(self, db_path: str = "./data/xai_portfolio.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS modules (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    version TEXT DEFAULT '0.1.0',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    module_id TEXT NOT NULL,
                    status TEXT DEFAULT 'pending',
                    config TEXT,
                    metrics TEXT,
                    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP,
                    FOREIGN KEY (module_id) REFERENCES modules(id)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    input_data TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    explanation TEXT,
                    confidence REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id) REFERENCES runs(id)
                );
            """)

            modules = [
                ("m1_xai_business", "XAI Business", "SHAP, LIME, ELI5"),
                ("m2_xai_vision", "XAI Vision", "Grad-CAM, LIME images"),
                ("m3_xai_nlp", "XAI NLP", "Attention, token importance"),
                ("m4_responsible_ai", "Responsible AI", "Fairness, bias"),
                ("m5_trustworthy_ai", "Trustworthy AI", "Confidence calibration"),
                ("m6_ai_security", "AI Security", "Adversarial attacks"),
                ("m7_mlops_monitor", "MLOps Monitor", "Drift detection"),
                ("m8_risk_management", "AI Risk Mgmt", "Uncertainty, risk"),
            ]

            for module_id, name, description in modules:
                conn.execute(
                    "INSERT OR IGNORE INTO modules (id, name, description) VALUES (?, ?, ?)",
                    (module_id, name, description)
                )
            conn.commit()
        logger.info(f"Database initialized at {self.db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def get_connection(self):
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()


_db_instance: Optional[Database] = None

def get_database() -> Database:
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance
