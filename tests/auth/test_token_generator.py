import pytest
from unittest.mock import patch, MagicMock, Mock

from src.auth.token_generator import GenerateToken


def _make_generator():
    """Return a GenerateToken with RedisHelper mocked out."""
    with patch('src.auth.token_generator.RedisHelper') as mock_rh:
        mock_rh.return_value = MagicMock()
        gen = GenerateToken()
    return gen


def _vault_response(credentials=None, status_code=200):
    """Build a mock VaultApi().get_kv() response."""
    resp = Mock()
    resp.status_code = status_code
    resp.text = 'ok'
    resp.json.return_value = {
        'data': {
            'data': {
                'Credentials': credentials or {
                    'Username': 'client_id_val',
                    'Password': 'client_secret_val'
                }
            }
        }
    }
    return resp


def _token_response(token='tok123', status_code=200):
    resp = Mock()
    resp.status_code = status_code
    resp.text = 'response body'
    resp.json.return_value = {'access_token': token}
    resp.raise_for_status = Mock()
    return resp


class TestGenerateAccessToken:

    def test_success_returns_token(self):
        """Happy path: Vault returns credentials, OAuth endpoint returns token."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_cfg.token_expiry = 60

            mock_redis_client = MagicMock()
            mock_rh.return_value.get_client.return_value = mock_redis_client
            mock_vault.return_value.get_kv.return_value = _vault_response()
            mock_post.return_value = _token_response('mytoken')

            gen = GenerateToken()
            result = gen.generate_access_token('app1', 'secret/path')

        assert result == 'mytoken'
        mock_redis_client.setex.assert_called_once_with('token:app1', 55, 'mytoken')

    def test_vault_non_200_raises(self):
        """Vault returning non-200 raises an exception."""
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_vault.return_value.get_kv.return_value = _vault_response(status_code=403)

            gen = GenerateToken()
            with pytest.raises(Exception, match='Vault response status'):
                gen.generate_access_token('app1', 'secret/path')

    def test_missing_credentials_raises(self):
        """Empty credentials dict raises an exception before hitting the token endpoint."""
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_cfg.token_expiry = 60
            # Force VaultApi to return a response whose Credentials block is empty
            vault_resp = Mock()
            vault_resp.status_code = 200
            vault_resp.text = ''
            vault_resp.json.return_value = {'data': {'data': {'Credentials': {}}}}
            mock_vault.return_value.get_kv.return_value = vault_resp
            # post should not be reached; if it is, return a dummy to avoid network
            mock_post.return_value = _token_response()

            gen = GenerateToken()
            with pytest.raises(Exception):
                gen.generate_access_token('app1', 'secret/path')

    def test_missing_client_id_raises(self):
        """Credentials dict with only Password raises an exception."""
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_cfg.token_expiry = 60
            vault_resp = Mock()
            vault_resp.status_code = 200
            vault_resp.text = ''
            vault_resp.json.return_value = {'data': {'data': {'Credentials': {'Password': 'only_secret'}}}}
            mock_vault.return_value.get_kv.return_value = vault_resp
            mock_post.return_value = _token_response()

            gen = GenerateToken()
            with pytest.raises(Exception):
                gen.generate_access_token('app1', 'secret/path')

    def test_token_endpoint_non_200_raises(self):
        """OAuth endpoint returning non-200 raises an exception."""
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_vault.return_value.get_kv.return_value = _vault_response()
            mock_post.return_value = _token_response(status_code=401)

            gen = GenerateToken()
            with pytest.raises(Exception, match='Token endpoint returned 401'):
                gen.generate_access_token('app1', 'secret/path')

    def test_missing_access_token_in_response_raises(self):
        """OAuth response without access_token field raises ValueError."""
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_vault.return_value.get_kv.return_value = _vault_response()
            resp = Mock()
            resp.status_code = 200
            resp.text = ''
            resp.json.return_value = {}
            resp.raise_for_status = Mock()
            mock_post.return_value = resp

            gen = GenerateToken()
            with pytest.raises(ValueError, match='Access token not found'):
                gen.generate_access_token('app1', 'secret/path')

    def test_request_exception_reraises(self):
        """requests.exceptions.RequestException is caught, logged, and re-raised."""
        import requests as _requests
        with patch('src.auth.token_generator.RedisHelper'), \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_vault.return_value.get_kv.return_value = _vault_response()
            mock_post.side_effect = _requests.exceptions.ConnectionError('conn refused')

            gen = GenerateToken()
            with pytest.raises(_requests.exceptions.ConnectionError):
                gen.generate_access_token('app1', 'secret/path')

    def test_redis_cache_ttl_uses_token_expiry_minus_5(self):
        """Token is cached with TTL = token_expiry - 5."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.VaultApi') as mock_vault, \
             patch('src.auth.token_generator.requests.post') as mock_post, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_cfg.token_expiry = 3600

            mock_redis_client = MagicMock()
            mock_rh.return_value.get_client.return_value = mock_redis_client
            mock_vault.return_value.get_kv.return_value = _vault_response()
            mock_post.return_value = _token_response('tok')

            gen = GenerateToken()
            gen.generate_access_token('myapp', 'path')

        mock_redis_client.setex.assert_called_once_with('token:myapp', 3595, 'tok')


class TestGetAppAccessToken:

    def test_returns_cached_token_when_present(self):
        """get_app_access_token returns Redis-cached token without calling generate."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_redis_client = MagicMock()
            mock_redis_client.get.return_value = b'cached_token'
            mock_rh.return_value.get_client.return_value = mock_redis_client

            gen = GenerateToken()
            with patch.object(gen, 'generate_access_token') as mock_gen:
                result = gen.get_app_access_token('app1', 'path')

        assert result == b'cached_token'
        mock_gen.assert_not_called()

    def test_calls_generate_when_no_cache(self):
        """get_app_access_token calls generate_access_token when cache is empty."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_redis_client = MagicMock()
            mock_redis_client.get.return_value = None
            mock_rh.return_value.get_client.return_value = mock_redis_client

            gen = GenerateToken()
            with patch.object(gen, 'generate_access_token', return_value='fresh_token') as mock_gen:
                result = gen.get_app_access_token('app1', 'path')

        assert result == 'fresh_token'
        mock_gen.assert_called_once_with('app1', 'path')

    def test_reraises_on_exception(self):
        """get_app_access_token re-raises exceptions from generate_access_token."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_redis_client = MagicMock()
            mock_redis_client.get.return_value = None
            mock_rh.return_value.get_client.return_value = mock_redis_client

            gen = GenerateToken()
            with patch.object(gen, 'generate_access_token', side_effect=RuntimeError('fail')):
                with pytest.raises(RuntimeError, match='fail'):
                    gen.get_app_access_token('app1', 'path')

    def test_cache_key_uses_app_id(self):
        """Redis get is called with the key 'token:{app_id}'."""
        with patch('src.auth.token_generator.RedisHelper') as mock_rh, \
             patch('src.auth.token_generator.config') as mock_cfg:
            mock_cfg.eval_token_url = 'http://token.url'
            mock_redis_client = MagicMock()
            mock_redis_client.get.return_value = b'tok'
            mock_rh.return_value.get_client.return_value = mock_redis_client

            gen = GenerateToken()
            gen.get_app_access_token('myspecialapp', 'path')

        mock_redis_client.get.assert_called_once_with('token:myspecialapp')