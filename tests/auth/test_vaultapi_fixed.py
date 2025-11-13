import pytest
from unittest.mock import Mock, patch, MagicMock
import requests
from src.auth.vaultapi import VaultApi

@pytest.fixture
def mock_aws_class():
    mock = MagicMock()
    mock.get_base64_auth.return_value = "test_auth_key"
    return mock

@pytest.fixture
def mock_config():
    with patch('src.config.config') as cfg:
        cfg.app_id = 'test_app'
        cfg.vault_url = 'http://test-vault'
        yield cfg

def test_init_basic(mock_aws_class, mock_config):
    """Test basic initialization of VaultApi"""
    api = VaultApi(mock_aws_class)
    assert api.headers == {
        "X-Vault-Auth": "test_auth_key",
        "X-VA-ApplicationId": "test_app"
    }
    assert api.vault_url == "http://test-vault"
    mock_aws_class.get_base64_auth.assert_called_once()

def test_get_kv_no_path(mock_aws_class, mock_config):
    """Test get_kv without path parameter"""
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_get.return_value = mock_response
        
        api = VaultApi(mock_aws_class)
        result = api.get_kv()
        
        mock_get.assert_called_once_with(
            "http://test-vault",
            headers=api.headers
        )
        assert result == mock_response

def test_get_kv_with_path(mock_aws_class, mock_config):
    """Test get_kv with path parameter"""
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_get.return_value = mock_response
        
        api = VaultApi(mock_aws_class)
        result = api.get_kv("test/path")
        
        mock_get.assert_called_once_with(
            "http://test-vault/keyvalue?path=test/path",
            headers=api.headers
        )
        assert result == mock_response



def test_get_kv_json_response(mock_aws_class, mock_config):
    """Test get_kv with JSON response"""
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_response.json.return_value = {"key": "value"}
        mock_get.return_value = mock_response
        
        api = VaultApi(mock_aws_class)
        result = api.get_kv()
        
        mock_get.assert_called_once()
        assert result.json() == {"key": "value"}