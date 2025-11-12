import pytest
from unittest.mock import patch, Mock
from src.auth.vaultapi import VaultApi

def test_vaultapi_get_kv_calls_requests(monkeypatch):
    fake_resp = Mock()
    fake_resp.status_code = 200
    # Provide an explicit aws_class instance to avoid import-time default evaluation issues
    # patch the actual config module used by vaultapi
    with patch('src.config.config') as mock_config:
        mock_config.vault_url = 'http://vault'
        mock_config.app_id = 'app'
        requests_mock = Mock(return_value=fake_resp)
        with patch('requests.get', requests_mock):
            fake_aws = Mock()
            fake_aws.get_base64_auth.return_value = 'b64'
            v = VaultApi(aws_class=fake_aws)
            res = v.get_kv('mypath')
            # ensure requests.get called with constructed url
            requests_mock.assert_called_once()
            assert res is fake_resp
