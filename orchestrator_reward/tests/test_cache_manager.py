"""Tests for cache manager functionality."""

import unittest
import tempfile
import os
from orchestrator_reward.cache_manager import CacheManager


class TestCacheManager(unittest.TestCase):
    """Test cases for cache manager."""

    def setUp(self):
        """Set up test with temporary database."""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()
        self.cache_manager = CacheManager(self.temp_db.name)

    def tearDown(self):
        """Clean up temporary database."""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)

    def test_cache_miss(self):
        """Test cache miss scenario."""
        result = self.cache_manager.get_cached_result(
            "test query", "test output", "correctness"
        )
        self.assertIsNone(result)

    def test_cache_hit(self):
        """Test cache hit scenario."""
        # Cache a result
        self.cache_manager.cache_result(
            "test query", "test output", "correctness", 8.5, "Good result"
        )

        # Retrieve cached result
        result = self.cache_manager.get_cached_result(
            "test query", "test output", "correctness"
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], 8.5)
        self.assertEqual(result[1], "Good result")

    def test_cache_with_additional_context(self):
        """Test caching with additional context."""
        # Cache with context
        self.cache_manager.cache_result(
            "test query", "test output", "correctness", 7.0, "With context", "extra_data"
        )

        # Hit with same context
        result = self.cache_manager.get_cached_result(
            "test query", "test output", "correctness", "extra_data"
        )
        self.assertIsNotNone(result)
        self.assertEqual(result[0], 7.0)

        # Miss with different context
        result = self.cache_manager.get_cached_result(
            "test query", "test output", "correctness", "different_data"
        )
        self.assertIsNone(result)

    def test_cache_replacement(self):
        """Test cache replacement for same key."""
        # Cache initial result
        self.cache_manager.cache_result(
            "test query", "test output", "correctness", 6.0, "Initial"
        )

        # Cache updated result
        self.cache_manager.cache_result(
            "test query", "test output", "correctness", 8.0, "Updated"
        )

        # Should get updated result
        result = self.cache_manager.get_cached_result(
            "test query", "test output", "correctness"
        )
        self.assertEqual(result[0], 8.0)
        self.assertEqual(result[1], "Updated")

    def test_cache_stats(self):
        """Test cache statistics."""
        # Initially empty
        stats = self.cache_manager.get_cache_stats()
        self.assertEqual(stats["total_entries"], 0)

        # Add some entries
        self.cache_manager.cache_result("q1", "o1", "correctness", 5.0, "test1")
        self.cache_manager.cache_result("q2", "o2", "quality", 7.0, "test2")

        stats = self.cache_manager.get_cache_stats()
        self.assertEqual(stats["total_entries"], 2)
        self.assertIsNotNone(stats["oldest_entry"])
        self.assertIsNotNone(stats["newest_entry"])

    def test_clear_cache(self):
        """Test cache clearing functionality."""
        # Add some entries
        self.cache_manager.cache_result("q1", "o1", "correctness", 5.0, "test1")
        self.cache_manager.cache_result("q2", "o2", "quality", 7.0, "test2")

        # Clear cache
        cleared_count = self.cache_manager.clear_cache()
        self.assertEqual(cleared_count, 2)

        # Verify cache is empty
        stats = self.cache_manager.get_cache_stats()
        self.assertEqual(stats["total_entries"], 0)

    def test_hash_consistency(self):
        """Test that same inputs generate same hash."""
        # Cache a result
        self.cache_manager.cache_result("query", "output", "type", 5.0, "explanation")

        # Different CacheManager instance with same db should find the result
        cache2 = CacheManager(self.temp_db.name)
        result = cache2.get_cached_result("query", "output", "type")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], 5.0)


if __name__ == '__main__':
    unittest.main()