"""Mock Redis module for tests."""
from unittest.mock import MagicMock

class MockRedisHelper:
    def __init__(self):
        self.client = MagicMock()
        
    def get_memory_recent(self, key, n=3):
        return []
        
    def add_memory_entry(self, key, question, answer, max_len=50):
        pass