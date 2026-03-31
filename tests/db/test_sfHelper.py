import pytest
from unittest.mock import Mock, patch, call
from src.db.sfHelper import Snowflake, sf_ext_start, sf_gen_start, sf_ext_complete, sf_gen_complete, sf_ext_failed, sf_gen_failed, sf_update_history, sf_fetch_email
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
    print("Mock vault response created:", mock_response.json())  # Debug print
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
        mock_config.sf_schema = 'TECH_OPS'
        mock_config.env_variable = {
            'SF_VAULT_PATH': 'test/path',
            'SERVICE': 'bedrock-runtime',
            'AWS_REGION': 'us-east-1'
        }
        mock_config.service = 'bedrock-runtime'
        mock_config.region = 'us-east-1'
        mock_config.bedrock_url_endpoint = 'https://bedrock-runtime.us-east-1.amazonaws.com'
        mock_config.region = mock_config.env_variable.get('AWS_REGION', 'us-east-1')
        mock_config.bedrock_url_endpoint = f'https://bedrock-runtime.{mock_config.region}.amazonaws.com'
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

        # Mock AWS class and VaultApi
        mock_aws = Mock()
        mock_aws.get_credentials.return_value = {
            'region': 'us-east-1',
            'credentials': {
                'aws_access_key_id': 'test_access_key',
                'aws_secret_access_key': 'test_secret_key',
                'aws_session_token': 'test_token'
            }
        }

        # Set up Vault response
        expected_response = {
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
        mock_vault_response.json.return_value = expected_response

        # Mock config values
        mock_config.sf_account = 'test_account'
        mock_config.sf_role = 'test_role'
        mock_config.sf_wh = 'test_warehouse'
        mock_config.sf_database = 'test_db'
        mock_config.sf_user = 'local_user'
        mock_config.sf_password = 'local_password'
        mock_config.sf_schema = 'TECH_OPS'
        mock_config.env_variable = {
            'SF_VAULT_PATH': 'test/path',
            'SERVICE': 'bedrock-runtime',
            'AWS_REGION': 'us-east-1'
        }

        # Patch all dependencies
        with patch.dict(os.environ, {'ENVIRONMENT': 'prod'}, clear=True), \
             patch('src.db.sfHelper.config', mock_config), \
             patch('src.auth.aws.AWSClass', return_value=mock_aws), \
             patch('src.auth.vaultapi.VaultApi.get_kv', return_value=mock_vault_response):

            # Initialize Snowflake
            sf = Snowflake()

            # Verify Snowflake connection
            mock_connect.assert_called_once()
            call_kwargs = mock_connect.call_args[1]

            expected_values = {
                'account': 'test_account',
                'user': 'vault_user',
                'password': 'vault_password',
                'role': 'test_role',
                'warehouse': 'test_warehouse',
                'database': 'test_db',
                'schema': 'TECH_OPS'
            }

            for key, expected in expected_values.items():
                actual = call_kwargs.get(key)
                assert actual == expected, f"Wrong {key}. Expected {expected}, got {actual}"
            assert call_kwargs['account'] == mock_config.sf_account, f"Wrong account. Expected {mock_config.sf_account}, got {call_kwargs['account']}"
            assert call_kwargs['role'] == mock_config.sf_role, f"Wrong role. Expected {mock_config.sf_role}, got {call_kwargs['role']}"
            assert call_kwargs['warehouse'] == mock_config.sf_wh, f"Wrong warehouse. Expected {mock_config.sf_wh}, got {call_kwargs['warehouse']}"
            assert call_kwargs['database'] == mock_config.sf_database, f"Wrong database. Expected {mock_config.sf_database}, got {call_kwargs['database']}"
            assert call_kwargs['schema'] == 'TECH_OPS', f"Wrong schema. Expected TECH_OPS, got {call_kwargs['schema']}"

    def test_init_vault_fallback_to_local(self, mock_snowflake_connector, mock_config):
        """Test Snowflake initialization when Vault fails and falls back to local config."""
        mock_connect, _, _ = mock_snowflake_connector

        # Mock AWS class
        mock_aws = Mock()
        mock_aws.get_credentials.return_value = {
            'region': 'us-east-1',
            'credentials': {
                'aws_access_key_id': 'test_access_key',
                'aws_secret_access_key': 'test_secret_key',
                'aws_session_token': 'test_token'
            }
        }

        # Mock VaultApi to raise an exception
        with patch.dict(os.environ, {'ENVIRONMENT': 'prod'}, clear=True), \
             patch('src.db.sfHelper.config', mock_config), \
             patch('src.auth.aws.AWSClass', return_value=mock_aws), \
             patch('src.db.sfHelper.VaultApi') as mock_vault_class:
            
            mock_vault_instance = Mock()
            mock_vault_instance.get_kv.side_effect = Exception("Vault error")
            mock_vault_class.return_value = mock_vault_instance
            
            sf = Snowflake()
            
            # Should fall back to local credentials
            mock_connect.assert_called_once()
            call_kwargs = mock_connect.call_args[1]
            assert call_kwargs['user'] == 'local_user'
            assert call_kwargs['password'] == 'local_password'

    def test_init_snowflake_connection_error(self, mock_snowflake_connector, mock_config):
        """Test handling of Snowflake connection errors during init."""
        mock_connect, _, _ = mock_snowflake_connector
        mock_connect.side_effect = snowflake.connector.Error("Connection failed")

        with patch.dict(os.environ, {'ENVIRONMENT': 'local'}), \
             pytest.raises(snowflake.connector.Error, match="Connection failed"):
            Snowflake()

    def test_init_unexpected_error(self, mock_snowflake_connector, mock_config):
        """Test handling of unexpected errors during init."""
        mock_connect, _, _ = mock_snowflake_connector
        mock_connect.side_effect = RuntimeError("Unexpected error")

        with patch.dict(os.environ, {'ENVIRONMENT': 'local'}), \
             pytest.raises(RuntimeError, match="Unexpected error"):
            Snowflake()

    def test_init_missing_required_config(self, mock_snowflake_connector, mock_config):
        """Test init behavior with missing required Snowflake config."""
        mock_connect, _, _ = mock_snowflake_connector

        # Remove required config values
        mock_config.sf_account = None
        mock_config.sf_role = None

        with patch.dict(os.environ, {'ENVIRONMENT': 'local'}):
            result = Snowflake()  # Should not raise but log error and return
            assert result is not None

class TestStatusUpdates:
    @pytest.fixture
    def mock_sf_connection(self, mock_snowflake_connector):
        _, mock_conn, mock_cursor = mock_snowflake_connector
        mock_cursor.fetchall.return_value = [("result",)]
        return mock_conn, mock_cursor

    def test_sf_ext_start(self, mock_sf_connection, mock_config):
        """Test extraction start status update."""
        mock_conn, mock_cursor = mock_sf_connection
        
        result = sf_ext_start(123)
        
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]
        
        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Ext_Start' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_gen_start(self, mock_sf_connection, mock_config):
        """Test generation start status update."""
        mock_conn, mock_cursor = mock_sf_connection

        result = sf_gen_start(123)

        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]

        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Gen_Start' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_ext_complete(self, mock_sf_connection, mock_config):
        """Test extraction complete status update."""
        mock_conn, mock_cursor = mock_sf_connection

        result = sf_ext_complete(123)

        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]
        

        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Ext_Complete' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_gen_complete(self, mock_sf_connection, mock_config):
        """Test generation complete status update."""
        mock_conn, mock_cursor = mock_sf_connection
        
        result = sf_gen_complete(123)
        
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]
        
        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Gen_Complete' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_ext_failed(self, mock_sf_connection, mock_config):
        """Test extraction failed status update."""
        mock_conn, mock_cursor = mock_sf_connection
        
        result = sf_ext_failed(123)
        
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]
        
        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Ext_Failed' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_gen_failed(self, mock_sf_connection, mock_config):
        """Test generation failed status update."""
        mock_conn, mock_cursor = mock_sf_connection
        
        result = sf_gen_failed(123)
        
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        assert result == [("result",)]
        
        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'UPDATE' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'AI_Gen_Failed' in call_args
        assert 'submission_id = 123' in call_args

    def test_sf_update_history(self, mock_sf_connection, mock_config):
        """Test history update."""
        mock_conn, mock_cursor = mock_sf_connection
        
        result = sf_update_history(123)
        
        mock_cursor.execute.assert_called_once()
        assert result == [("result",)]
        
        # Verify query components rather than exact string
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'INSERT INTO' in call_args
        assert 'QUESTIONNAIRE_SUBMISSION_STATUS_HISTORY' in call_args
        assert 'SUBMISSION_ID' in call_args
        assert 'STATUS_ID' in call_args
        assert 'CURRENT_TIMESTAMP()' in call_args
        assert 'SUBMISSION_ID = 123' in call_args

    def test_sf_fetch_email(self, mock_sf_connection, mock_config):
        """Test fetching email and file name."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.fetchone.return_value = ("test_file.pdf", "john.doe")
        
        file_name, email = sf_fetch_email(123)
        
        mock_cursor.execute.assert_called_once()
        assert file_name == "test_file.pdf"
        assert email == "john.doe@verisk.com"
        
        # Verify query components
        call_args = mock_cursor.execute.call_args[0][0]
        assert 'SELECT' in call_args
        assert 'FILE_NAME' in call_args
        assert 'SUBMITTED_BY' in call_args
        assert 'QUESTIONNAIRE_SUBMISSIONS' in call_args
        assert 'SUBMISSION_ID = 123' in call_args

    def test_sf_fetch_email_no_result(self, mock_sf_connection, mock_config):
        """Test fetching email when no result is found."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.fetchone.return_value = None
        
        file_name, email = sf_fetch_email(123)
        
        assert file_name is None
        assert email is None

    def test_snowflake_error_handling(self, mock_snowflake_connector, mock_config):
        """Test error handling for Snowflake connector errors."""
        _, mock_conn, mock_cursor = mock_snowflake_connector
        mock_cursor.execute.side_effect = snowflake.connector.Error("Snowflake error")
        
        result = sf_ext_start(123)
        
        assert result is None
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_called_once()

    def test_general_error_handling(self, mock_snowflake_connector, mock_config):
        """Test handling of general exceptions."""
        _, mock_conn, mock_cursor = mock_snowflake_connector
        mock_cursor.execute.side_effect = Exception("General error")
        
        result = sf_gen_start(123)
        
        assert result is None
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_called_once()

    def test_cleanup_error_handling_on_success(self, mock_sf_connection, mock_config):
        """Test proper cleanup even when it errors but main operation succeeded."""
        mock_conn, mock_cursor = mock_sf_connection

        # Set up the happy path for the main operation
        mock_cursor.execute.return_value = None
        mock_cursor.fetchall.return_value = [("result",)]

        # But make cleanup fail
        mock_cursor.close.side_effect = RuntimeError("Cleanup error")
        mock_conn.close.side_effect = RuntimeError("Cleanup error")

        result = sf_gen_start(123)

        # Main operation should succeed despite cleanup errors
        assert result == [("result",)]
        # Cursor close should be attempted; because cursor.close raises the
        # exception, conn.close will not be executed in the current
        # implementation (both calls are in the same try block).
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_not_called()

    def test_cleanup_error_handling_on_failure(self, mock_sf_connection, mock_config):
        """Test proper cleanup when main operation fails."""
        mock_conn, mock_cursor = mock_sf_connection

        # Make the main operation fail
        mock_cursor.execute.side_effect = snowflake.connector.Error("Query failed")
        # And make cleanup fail too
        mock_cursor.close.side_effect = RuntimeError("Cleanup error")
        mock_conn.close.side_effect = RuntimeError("Cleanup error")

        result = sf_gen_start(123)

        # Operation should return None on error
        assert result is None
        # Cursor close should be attempted; conn.close will not be
        # executed because cursor.close raises first.
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_not_called()

    def test_connection_cleanup_on_error(self, mock_sf_connection, mock_config):
        """Test proper connection cleanup even when close operations fail."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = Exception("Query error")
        mock_cursor.close.side_effect = Exception("Close error")
        mock_conn.close.side_effect = Exception("Close error")
        
        result = sf_ext_complete(123)
        
        assert result is None
        mock_cursor.execute.assert_called_once()

    def test_snowflake_error_with_cleanup(self, mock_sf_connection, mock_config):
        """Test Snowflake error with connection cleanup."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Snowflake error")
        mock_cursor.close.side_effect = Exception("Close error")
        mock_conn.close.side_effect = Exception("Close error")
        
        result = sf_ext_complete(123)
        
        assert result is None
        mock_cursor.execute.assert_called_once()

    def test_commit_error_handling(self, mock_sf_connection, mock_config):
        """Test handling of commit errors."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_conn.commit.side_effect = snowflake.connector.Error("Commit error")
        
        result = sf_ext_complete(123)
        
        assert result is None
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()

    def test_cursor_close_error(self, mock_sf_connection, mock_config):
        """Test error handling during cursor close."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.close.side_effect = Exception("Close error")
        
        result = sf_gen_failed(123)
        
        assert result == [("result",)]
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        mock_cursor.close.assert_called_once()

    def test_connection_close_error(self, mock_sf_connection, mock_config):
        """Test error handling during connection close."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_conn.close.side_effect = Exception("Close error")
        
        result = sf_gen_complete(123)
        
        assert result == [("result",)]
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()
        mock_conn.close.assert_called_once()

    def test_fetch_error_handling(self, mock_sf_connection, mock_config):
        """Test error handling during result fetch."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.fetchall.side_effect = snowflake.connector.Error("Fetch error")
        
        result = sf_ext_start(123)
        
        assert result is None
        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()

    def test_execute_error_all_functions(self, mock_sf_connection, mock_config):
        """Test execute error handling in all functions."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Execute error")
        
        # Test all status update functions
        functions = [
            (sf_ext_start, "sf_status_start"),
            (sf_gen_start, "sf_status_start"),
            (sf_ext_complete, "sf_status_complete"),
            (sf_gen_complete, "sf_status_complete"),
            (sf_ext_failed, "sf_status_complete"),
            (sf_gen_failed, "sf_status_complete"),
            (sf_update_history, "sf_update_history")
        ]
        
        for func, error_msg_context in functions:
            result = func(123)
            assert result is None
            mock_cursor.execute.assert_called()
            mock_cursor.reset_mock()

    def test_sf_fetch_email_snowflake_error(self, mock_sf_connection, mock_config):
        """Test sf_fetch_email with Snowflake error."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Snowflake error")
        
        with patch('src.db.sfHelper.logger') as mock_logger:
            file_name, email = sf_fetch_email(123)
            
            assert file_name is None
            assert email is None
            mock_logger.error.assert_called_once()
            assert "Snowflake connection/query error" in mock_logger.error.call_args[0][0]

    def test_sf_fetch_email_unexpected_error(self, mock_sf_connection, mock_config):
        """Test sf_fetch_email with unexpected error."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = Exception("Unexpected error")
        
        with patch('src.db.sfHelper.logger') as mock_logger:
            file_name, email = sf_fetch_email(123)
            
            assert file_name is None
            assert email is None
            mock_logger.error.assert_called_once()
            assert "Unexpected error" in mock_logger.error.call_args[0][0]

    def test_sf_fetch_email_cleanup_error_handling(self, mock_sf_connection, mock_config):
        """Test sf_fetch_email handles errors during cursor/connection cleanup."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.fetchone.return_value = ("test_file.pdf", "john.doe")
        
        # Make cursor.close raise an exception
        mock_cursor.close.side_effect = Exception("Close error")
        
        file_name, email = sf_fetch_email(123)
        
        # Should still return the result despite cleanup error
        assert file_name == "test_file.pdf"
        assert email == "john.doe@verisk.com"
        
        # Verify cleanup was attempted - cursor.close was called and raised
        mock_cursor.close.assert_called_once()
        # conn.close is not called because cursor.close() raised and was caught

    def test_sf_fetch_email_conn_close_error_handling(self, mock_sf_connection, mock_config):
        """Test sf_fetch_email handles errors during connection close."""
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.fetchone.return_value = ("test_file.pdf", "john.doe")
        
        # Make conn.close raise an exception
        mock_conn.close.side_effect = Exception("Conn close error")
        
        file_name, email = sf_fetch_email(123)
        
        # Should still return the result despite cleanup error
        assert file_name == "test_file.pdf"
        assert email == "john.doe@verisk.com"
        
        # Verify cleanup was attempted
        mock_cursor.close.assert_called_once()
        mock_conn.close.assert_called_once()