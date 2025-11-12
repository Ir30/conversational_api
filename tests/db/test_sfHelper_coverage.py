import pytest
from unittest.mock import Mock, patch, MagicMock
import snowflake.connector
import os
from src.db.sfHelper import Snowflake, sf_ext_start, sf_gen_start, sf_ext_complete, sf_gen_complete, sf_ext_failed, sf_gen_failed
from src.auth.vaultapi import VaultApi

@pytest.fixture
def mock_snowflake_connection():
    with patch('snowflake.connector.connect') as mock_connect:
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        yield mock_connect, mock_conn, mock_cursor

@pytest.fixture
def mock_vault_response():
    mock_response = Mock()
    mock_response.json.return_value = {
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
    return mock_response

@pytest.fixture
def mock_config():
    with patch('src.config.config') as cfg:
        cfg.sf_user = 'local_user'
        cfg.sf_password = 'local_password'
        cfg.sf_role = 'test_role'
        cfg.sf_warehouse = 'test_warehouse'
        cfg.sf_database = 'test_db'
        cfg.sf_authenticator = 'test_auth'
        cfg.sf_account = 'test_account'
        cfg.env_variable = {
            'SF_VAULT_PATH': 'test/path'
        }
        yield cfg

class TestSnowflakeClass:
    # def test_init_with_local_env(self, mock_snowflake_connection, mock_config):
    #     mock_connect, _, _ = mock_snowflake_connection
    #     with patch.dict(os.environ, {'ENVIRONMENT': 'local'}):
    #         sf = Snowflake()
    #         mock_connect.assert_called_once_with(
    #             user='local_user',
    #             password='local_password',
    #             role='test_role',
    #             warehouse='test_warehouse',
    #             authenticator='test_auth',
    #             account='test_account'
    #         )

    def test_init_with_vault_credentials(self, mock_snowflake_connection, mock_config, mock_vault_response):
        mock_connect, _, _ = mock_snowflake_connection
        with patch.dict(os.environ, {'ENVIRONMENT': 'prod'}), \
             patch('src.auth.vaultapi.VaultApi.get_kv', return_value=mock_vault_response):
            sf = Snowflake()
            mock_connect.assert_called_once()
            call_kwargs = mock_connect.call_args[1]
            assert call_kwargs['user'] == 'vault_user'
            assert call_kwargs['password'] == 'vault_password'

    # def test_init_with_vault_json_error(self, mock_snowflake_connection, mock_config):
    #     mock_vault_response = Mock()
    #     mock_vault_response.json.side_effect = Exception("Invalid JSON")
    #     mock_vault_response.text = "Invalid response"
        
    #     with patch.dict(os.environ, {'ENVIRONMENT': 'prod'}), \
    #          patch('src.auth.vaultapi.VaultApi.get_kv', return_value=mock_vault_response):
    #         sf = Snowflake()
    #         # Should fall back to local config
    #         mock_snowflake_connection[0].assert_called_once()
    #         call_kwargs = mock_snowflake_connection[0].call_args[1]
    #         assert call_kwargs['user'] == 'local_user'

class TestStatusUpdates:
    def test_snowflake_error_handling(self, mock_snowflake_connection, mock_config):
        """Test error handling in all status update functions"""
        _, mock_conn, mock_cursor = mock_snowflake_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Test error")
        
        # Test all status update functions
        functions = [
            (sf_ext_start, 1),
            (sf_gen_start, 1),
            (sf_ext_complete, 1),
            (sf_gen_complete, 1),
            (sf_ext_failed, 1),
            (sf_gen_failed, 1)
        ]
        
        for func, arg in functions:
            mock_cursor.reset_mock()
            result = func(arg)
            assert result is None
            mock_cursor.execute.assert_called_once()

    def test_status_update_success_flow(self, mock_snowflake_connection, mock_config):
        """Test successful status updates"""
        _, mock_conn, mock_cursor = mock_snowflake_connection
        test_result = [("test",)]
        mock_cursor.fetchall.return_value = test_result
        
        # Test all status update functions
        functions = [
            (sf_ext_start, 1),
            (sf_gen_start, 1),
            (sf_ext_complete, 1),
            (sf_gen_complete, 1),
            (sf_ext_failed, 1),
            (sf_gen_failed, 1)
        ]
        
        for func, arg in functions:
            mock_cursor.reset_mock()
            result = func(arg)
            assert result == test_result
            mock_cursor.execute.assert_called_once()
            mock_cursor.fetchall.assert_called_once()
            mock_conn.commit.assert_called_once()
            mock_conn.reset_mock()

    @patch('src.db.sfHelper.Snowflake')
    def test_connection_close(self, mock_snowflake_class, mock_config):
        """Test that connections are properly closed"""
        mock_instance = Mock()
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value = mock_cursor
        mock_instance.conn = mock_conn
        mock_snowflake_class.return_value = mock_instance
        
        # Test with a function that should close connections
        result = sf_ext_start(1)
        
        # Verify close was called
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_called_once()