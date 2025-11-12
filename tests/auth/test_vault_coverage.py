import pytest
from unittest.mock import Mock, patch, ANY
import requests
from src.auth.vaultapi import VaultApi
import src.config.config as config

@pytest.fixture
def mock_aws():
    aws = Mock()
    aws.get_base64_auth.return_value = "test-base64-key"
    return aws

@pytest.fixture
def mock_config():
    with patch.object(config, "app_id", "test-app"), \
         patch.object(config, "vault_url", "http://test.vault"):
        yield

@pytest.fixture
def mock_requests():
    with patch('requests.get') as mock_get:
        mock_response = Mock()
        mock_response.json.return_value = {"test": "data"}
        mock_get.return_value = mock_response
        yield mock_get

def test_vault_init(mock_aws, mock_config):
    """Test VaultApi initialization with AWS credentials."""
    vault = VaultApi(aws_class=mock_aws)
    
    assert vault.headers["X-Vault-Auth"] == "test-base64-key"
    assert vault.headers["X-VA-ApplicationId"] == "test-app"
    assert vault.vault_url == "http://test.vault"
    mock_aws.get_base64_auth.assert_called_once()

def test_get_kv_no_path(mock_aws, mock_config, mock_requests):
    """Test get_kv without path."""
    vault = VaultApi(aws_class=mock_aws)
    resp = vault.get_kv()
    
    mock_requests.assert_called_once_with(
        "http://test.vault",
        headers=ANY
    )

def test_get_kv_with_path(mock_aws, mock_config, mock_requests):
    """Test get_kv with path."""
    vault = VaultApi(aws_class=mock_aws)
    resp = vault.get_kv("test/path")
    
    mock_requests.assert_called_once_with(
        "http://test.vault/keyvalue?path=test/path",
        headers=ANY
    )

def test_get_kv_error(mock_aws, mock_config):
    """Test get_kv handles request errors."""
    vault = VaultApi(aws_class=mock_aws)
    
    with patch('requests.get', side_effect=requests.RequestException("Test error")), \
         pytest.raises(requests.RequestException, match="Test error"):
        vault.get_kv("test/path")

def test_get_kv_json_error(mock_aws, mock_config, mock_requests):
    """Test get_kv with malformed JSON response."""
    mock_requests.return_value.json.side_effect = ValueError("Invalid JSON")
    vault = VaultApi(aws_class=mock_aws)
    
    resp = vault.get_kv("test/path")
    assert resp.json.side_effect == mock_requests.return_value.json.side_effect