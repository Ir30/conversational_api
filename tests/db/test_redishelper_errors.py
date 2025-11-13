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

def test_init_vault_parse_error(mock_redis, mock_vault_api, mock_config):
    """Test Redis init handles vault JSON parse errors."""
    from src.db.redisHelper import RedisHelper

    mock_response = Mock()
    mock_response.text = "Not JSON"
    mock_response.json.side_effect = ValueError("Invalid JSON")
    mock_vault_api.return_value.get_kv.return_value = mock_response

    with pytest.raises(Exception) as exc:
        RedisHelper()
    assert "Failed to parse Vault response" in str(exc.value)

def test_add_memory_entry_ltrim_error(mock_redis, mock_vault_api, mock_config):
    """Test add_memory_entry handles ltrim errors gracefully."""
    from src.db.redisHelper import RedisHelper
    helper = RedisHelper()
    mock_redis.ltrim.side_effect = Exception("Redis error")
    # Should not raise even though ltrim fails
    helper.add_memory_entry("doc1", "What?", "This.")
    mock_redis.rpush.assert_called_once()  # data was still pushed
    mock_redis.ltrim.assert_called_once()  # trim was attempted

def test_get_memory_recent_parse_error(mock_redis, mock_vault_api, mock_config):
    """Test get_memory_recent handles JSON parse errors by returning raw strings."""
    from src.db.redisHelper import RedisHelper
    helper = RedisHelper()
    # Return some invalid JSON that will fail to parse
    mock_redis.lrange.return_value = ["{invalid_json", "more{bad}json}"]
    result = helper.get_memory_recent("doc1", n=2)
    # Should return the raw strings when JSON parsing fails
    assert result == ["{invalid_json", "more{bad}json}"]
    mock_redis.lrange.assert_called_once_with('doc1:memory', -2, -1)