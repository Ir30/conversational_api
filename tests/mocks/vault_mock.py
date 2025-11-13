from unittest.mock import MagicMock
import json

class MockVaultApi:
    """Mock implementation of VaultApi for testing."""
    
    def __init__(self, aws_class=None):
        self.aws_class = aws_class or MagicMock()
    
    def get_kv(self, path):
        """Mock getting key-value from Vault."""
        if 'redis' in path.lower():
            return {
                'host': 'localhost',
                'port': 6379,
                'db': 0,
                'password': 'test-password'
            }
        elif 'snowflake' in path.lower():
            return {
                'user': 'test-user',
                'password': 'test-password',
                'account': 'test-account',
                'role': 'test-role',
                'warehouse': 'test-warehouse'
            }
        return {}