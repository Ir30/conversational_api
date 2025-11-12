import pytest
from unittest.mock import Mock, MagicMock
import json


@pytest.fixture
def mock_redis():
    """Fixture to create a mock Redis client"""
    mock = MagicMock()
    return mock


@pytest.fixture
def mock_vault_response():
    """Fixture to create a mock Vault response"""
    mock = Mock()
    mock_data = {
        'data': {
            'data': {
                'redis_host': 'localhost',
                'redis_port': '6379',
                'redis_password': 'password'
            }
        }
    }
    mock.json.return_value = mock_data
    return mock


@pytest.fixture
def mock_config():
    """Fixture to mock config values"""
    return {
        'redis': {
            'host': 'localhost',
            'port': 6379,
            'password': 'password',
            'db': 0
        }
    }