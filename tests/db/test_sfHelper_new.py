import pytest
from unittest.mock import Mock, patch, call
from src.db.sfHelper import Snowflake, sf_ext_start, sf_gen_start, sf_ext_complete, sf_gen_complete, sf_ext_failed, sf_gen_failed, sf_update_history
try:
    import snowflake.connector
except Exception:
    import sys, types

    # Create a lightweight mock of snowflake.connector so tests can patch it later
    mock_snow = types.ModuleType('snowflake')
    mock_connector = types.ModuleType('snowflake.connector')

    class SnowflakeError(Exception):
        pass

    def _dummy_connect(*args, **kwargs):
        # This will be patched by tests that expect to mock the connector
        raise RuntimeError("snowflake.connector not available in this environment")

    mock_connector.connect = _dummy_connect
    mock_connector.Error = SnowflakeError
    mock_connector.paramstyle = "pyformat"
    mock_snow.connector = mock_connector
    sys.modules['snowflake'] = mock_snow
    sys.modules['snowflake.connector'] = mock_connector

import snowflake.connector
if not hasattr(snowflake.connector, "paramstyle"):
    setattr(snowflake.connector, "paramstyle", "pyformat")
from src.auth.vaultapi import VaultApi
import json
import os

@pytest.fixture
def mock_snowflake_connector():
    with patch('snowflake.connector.connect') as mock_connect:
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        yield mock_connect, mock_conn, mock_cursor

@pytest.fixture
def mock_vault_response():
    mock_response = Mock()
    vault_data = {
        'data': {
            'data': {
                'credential': {
                    'auth': {
                        'username': 'vault_user',
                        'password': 'vault_password'
                    }
                }
            }
        }
    }
    mock_response.json.return_value = vault_data
    return mock_response

@pytest.fixture(autouse=True)
def mock_config():
    with patch('src.db.sfHelper.config') as mock_config:
        mock_config.sf_account = 'test_account'
        mock_config.sf_role = 'test_role'
        mock_config.sf_wh = 'test_warehouse'
        mock_config.sf_database = 'test_db'
        mock_config.sf_user = 'local_user'
        mock_config.sf_password = 'local_password'
        mock_config.env_variable = {'SF_VAULT_PATH': 'test/path'}
        yield mock_config

class TestSnowflakeClass:
    def test_init_local_environment(self, mock_snowflake_connector, mock_config):
        """Test Snowflake initialization in local environment."""
        mock_connect, _, _ = mock_snowflake_connector
        
        with patch.dict(os.environ, {'ENVIRONMENT': 'local'}):
            sf = Snowflake()
            
            mock_connect.assert_called_once()
            call_kwargs = mock_connect.call_args[1]
            assert call_kwargs['account'] == 'test_account'
            assert call_kwargs['user'] == 'local_user'
            assert call_kwargs['password'] == 'local_password'
            assert call_kwargs['role'] == 'test_role'
            assert call_kwargs['warehouse'] == 'test_warehouse'
            assert call_kwargs['database'] == 'test_db'
            assert call_kwargs['schema'] == 'TECH_OPS'

    def test_init_vault_credentials(self, mock_snowflake_connector, mock_config, mock_vault_response):
        """Test Snowflake initialization with Vault credentials."""
        mock_connect, _, _ = mock_snowflake_connector
        
        with patch.dict(os.environ, {'ENVIRONMENT': 'prod'}), \
             patch('src.auth.vaultapi.VaultApi.get_kv', return_value=mock_vault_response):
            
            sf = Snowflake()
            
            mock_connect.assert_called_once()
            call_kwargs = mock_connect.call_args[1]
            assert call_kwargs['account'] == 'test_account'
            assert call_kwargs['user'] == 'vault_user'
            assert call_kwargs['password'] == 'vault_password'
            assert call_kwargs['role'] == 'test_role'
            assert call_kwargs['warehouse'] == 'test_warehouse'
            assert call_kwargs['database'] == 'test_db'
            assert call_kwargs['schema'] == 'TECH_OPS'