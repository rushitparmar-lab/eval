"""Test runner for the orchestrator reward system."""

import unittest
import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run_all_tests():
    """Discover and run all tests."""
    # Discover tests in the tests directory
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover('orchestrator_reward/tests', pattern='test_*.py')

    # Run tests with verbose output
    test_runner = unittest.TextTestRunner(verbosity=2)
    result = test_runner.run(test_suite)

    # Return success status
    return result.wasSuccessful()

if __name__ == '__main__':
    print("Running Orchestrator Reward System Tests")
    print("=" * 50)

    success = run_all_tests()

    print("=" * 50)
    if success:
        print("All tests passed! ✅")
        sys.exit(0)
    else:
        print("Some tests failed! ❌")
        sys.exit(1)