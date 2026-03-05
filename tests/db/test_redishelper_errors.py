"""Tests for RedisHelper error handling paths."""
import pytest
import time
import json
from unittest.mock import Mock, patch, MagicMock

@pytest.fixture
def mock_redis():
    with patch('redis.Redis') as mock:
        mock_client = MagicMock()
        mock.return_value = mock_client
        # expose the mocked Redis class on the instance so tests can assert constructor calls
        mock_client._mock_class = mock
        yield mock_client

@pytest.fixture
def mock_vault_response():
    mock_response = Mock()
    mock_response.json.return_value = {
        'data': {
            'data': {
                'credential': {
                    'auth': 'test_auth'
                }
            }
        }
    }
    return mock_response

@pytest.fixture(autouse=True)
def mock_vault_api(mock_vault_response):
    with patch('src.auth.vaultapi.VaultApi') as mock, \
         patch('src.db.redisHelper.VaultApi', new=mock):  # patch both import locations
        mock_instance = Mock()
        mock_instance.get_kv.return_value = mock_vault_response
        mock.return_value = mock_instance
        yield mock

@pytest.fixture
def mock_config():
    with patch('src.db.redisHelper.config', create=True) as mock:
        mock.env_variable = {
            'REDIS:HOST': 'test.redis.host',
            'REDIS:PORT': '6379',
            'REDIS_VAULT_PATH': 'test/path'
        }
        yield mock