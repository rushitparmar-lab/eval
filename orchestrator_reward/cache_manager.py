"""SQLite-based caching system for judge results."""

import sqlite3
import hashlib
import json
from datetime import datetime
from typing import Optional, Tuple
from pathlib import Path


class CacheManager:
    """Manages SQLite cache for judge evaluation results."""

    def __init__(self, db_path: str = "orchestrator_cache.db"):
        """
        Initialize cache manager with SQLite database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_database()

    def _init_database(self) -> None:
        """Initialize SQLite database with required schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    hash TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    query_embedding BLOB,
                    score REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
            conn.commit()

    def _generate_hash(
        self,
        user_query: str,
        agent_output: str,
        judge_type: str,
        additional_context: str = ""
    ) -> str:
        """
        Generate SHA-256 hash for cache key.

        Args:
            user_query: Original user query
            agent_output: Agent's output
            judge_type: Type of judge (correctness/quality)
            additional_context: Additional context like expected tools

        Returns:
            SHA-256 hash string
        """
        cache_key = f"{user_query}|{agent_output}|{judge_type}|{additional_context}"
        return hashlib.sha256(cache_key.encode('utf-8')).hexdigest()

    def get_cached_result(
        self,
        user_query: str,
        agent_output: str,
        judge_type: str,
        additional_context: str = ""
    ) -> Optional[Tuple[float, str]]:
        """
        Retrieve cached result if it exists.

        Args:
            user_query: Original user query
            agent_output: Agent's output
            judge_type: Type of judge (correctness/quality)
            additional_context: Additional context like expected tools

        Returns:
            Tuple of (score, explanation) if cached, None otherwise
        """
        cache_hash = self._generate_hash(user_query, agent_output, judge_type, additional_context)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT score, explanation FROM cache WHERE hash = ?",
                (cache_hash,)
            )
            result = cursor.fetchone()

        if result:
            return (result[0], result[1])
        return None

    def cache_result(
        self,
        user_query: str,
        agent_output: str,
        judge_type: str,
        score: float,
        explanation: str,
        additional_context: str = ""
    ) -> None:
        """
        Cache a judge result.

        Args:
            user_query: Original user query
            agent_output: Agent's output
            judge_type: Type of judge (correctness/quality)
            score: Judge score (0-10)
            explanation: Judge explanation
            additional_context: Additional context like expected tools
        """
        cache_hash = self._generate_hash(user_query, agent_output, judge_type, additional_context)
        timestamp = datetime.now().isoformat()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cache
                (hash, query_text, score, explanation, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (cache_hash, user_query, score, explanation, timestamp))
            conn.commit()

    def clear_cache(self) -> int:
        """
        Clear all cached results.

        Returns:
            Number of records deleted
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM cache")
            conn.commit()
            return cursor.rowcount

    def get_cache_stats(self) -> dict:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM cache")
            total_entries = cursor.fetchone()[0]

            cursor = conn.execute("SELECT MIN(timestamp), MAX(timestamp) FROM cache")
            result = cursor.fetchone()
            oldest, newest = result if result[0] else (None, None)

        return {
            "total_entries": total_entries,
            "oldest_entry": oldest,
            "newest_entry": newest,
            "db_path": self.db_path
        }