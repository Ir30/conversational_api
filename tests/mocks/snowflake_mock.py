"""Mock snowflake.connector module for tests."""
import types
from unittest.mock import MagicMock

# Create mock snowflake Error class
class SnowflakeError(Exception):
    pass

# Create a mock snowflake module
mock_snowflake = types.ModuleType('snowflake')
mock_connector = types.ModuleType('snowflake.connector')

# Create mock cursor
mock_cursor = MagicMock()
mock_cursor.execute = MagicMock(return_value=None)
mock_cursor.fetchall = MagicMock(return_value=[])
mock_cursor.close = MagicMock(return_value=None)

class MockConnection:
    def __init__(self, *args, **kwargs):
        pass
        
    def cursor(self):
        return mock_cursor
        
    def close(self):
        pass
        
    def commit(self):
        pass

mock_connector.connect = MagicMock(return_value=MockConnection())
mock_connector.Error = SnowflakeError
# Ensure paramstyle exists to emulate real snowflake.connector
mock_connector.paramstyle = "pyformat"
mock_snowflake.connector = mock_connector