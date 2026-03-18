import pytest
from unittest.mock import Mock, patch
import sys
import importlib
from src.auth.aws import AWSClass
import src.config.config as config

# Temporarily remove the global mock to import the real VaultApi
_original_module = sys.modules.pop('src.auth.vaultapi', None)
try:
    from src.auth.vaultapi import VaultApi
finally:
    # Restore the mock for other tests
    if _original_module:
        sys.modules['src.auth.vaultapi'] = _original_module

@pytest.fixture
def mock_aws_class():
    aws = Mock(spec=AWSClass)
    aws.get_base64_auth.return_value = "mock_base64_key"
    return aws

@pytest.fixture
def vault_api(mock_aws_class):
    with patch('src.config.config.app_id', 'test_app_id'), \
         patch('src.config.config.vault_url', 'http://test-vault-url'):
        return VaultApi(aws_class=mock_aws_class)

def test_init_with_aws_auth(mock_aws_class):
    """Test VaultApi initialization with AWS authentication."""
    with patch('src.config.config.app_id', 'test_app_id'), \
         patch('src.config.config.vault_url', 'http://test-vault-url'):
        vault_api = VaultApi(aws_class=mock_aws_class)
        
        # Verify AWS auth was called
        mock_aws_class.get_base64_auth.assert_called_once()
        
        # Verify headers are set correctly
        assert vault_api.headers == {
            "X-Vault-Auth": "mock_base64_key",
            "X-VA-ApplicationId": "test_app_id"
        }
        
        # Verify vault URL is set
        assert vault_api.vault_url == "http://test-vault-url"

def test_get_kv_without_path(vault_api):
    """Test get_kv method without a path parameter."""
    with patch('requests.get') as mock_get:
        # Setup mock response
        mock_response = Mock()
        mock_get.return_value = mock_response
        
        # Call the method
        result = vault_api.get_kv()
        
        # Verify the request was made correctly
        mock_get.assert_called_once_with(
            "http://test-vault-url",
            headers=vault_api.headers
        )
        
        # Verify the response is returned
        assert result == mock_response

def test_get_kv_with_path(vault_api):
    """Test get_kv method with a path parameter."""
    with patch('requests.get') as mock_get:
        # Setup mock response
        mock_response = Mock()
        mock_get.return_value = mock_response
        test_path = "test/secret/path"
        
        # Call the method
        result = vault_api.get_kv(path=test_path)
        
        # Verify the request was made correctly
        expected_url = f"http://test-vault-url/keyvalue?path={test_path}"
        mock_get.assert_called_once_with(
            expected_url,
            headers=vault_api.headers
        )
        
        # Verify the response is returned
        assert result == mock_response

def test_get_kv_error_handling(vault_api):
    """Test get_kv method handles request errors properly."""
    with patch('requests.get') as mock_get:
        # Setup mock to raise an exception
        mock_get.side_effect = Exception("Connection error")
        
        # Verify the exception is propagated
        with pytest.raises(Exception) as exc_info:
            vault_api.get_kv()
        
        assert str(exc_info.value) == "Connection error"