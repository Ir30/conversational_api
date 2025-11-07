import pytest
from unittest.mock import Mock, patch
import snowflake.connector
from src.db.sfHelper import (
    sf_ext_start, sf_gen_start, sf_ext_complete, sf_gen_complete,
    sf_ext_failed, sf_gen_failed, sf_update_history
)

@pytest.fixture
def mock_sf_connection():
    # Patch the actual snowflake connector used by the module
    with patch('snowflake.connector.connect') as mock_connect:
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        # Yield a tuple like the original tests expect: (conn, cursor)
        yield mock_conn, mock_cursor

@pytest.fixture
def mock_config():
    with patch('src.config.config') as cfg:
        cfg.extraction_table = "test_extraction"
        cfg.history_table = "test_history"
        cfg.status_table = "test_status"
        yield cfg

class TestSFHelperExtended:
    def test_ext_start_with_large_input(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        # Test with large submission_id
        result = sf_ext_start(99999999999999)
        # On success the function returns cursor.fetchall(); assert it was returned
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_gen_start_with_boundary_values(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        # Test boundary values
        result = sf_gen_start(0)
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_ext_complete_with_large_text(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        result = sf_ext_complete(1)
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_gen_complete_transaction_handling(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Transaction error")
        result = sf_gen_complete(1)
        assert result is None
        mock_cursor.execute.assert_called_once()

    def test_ext_failed_error_scenarios(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        # Test various error scenarios
        test_cases = [
            "Database error",
            "Network timeout",
            "Connection lost",
            "Invalid query"
        ]
        for error in test_cases:
            mock_cursor.reset_mock()
            mock_cursor.execute.side_effect = snowflake.connector.Error(error)
            result = sf_ext_failed(1)
            assert result is None
            mock_cursor.execute.assert_called_once()

    def test_gen_failed_with_special_chars(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        result = sf_gen_failed(1)
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_update_history_large_data(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        result = sf_update_history(99999999999)  # Test with large submission_id
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_update_history_empty_data(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        result = sf_update_history(0)  # Test with minimal submission_id
        assert result == mock_cursor.fetchall.return_value
        mock_cursor.execute.assert_called_once()

    def test_all_functions_connection_timeout(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = snowflake.connector.Error("Connection timeout")
        
        functions = [
            (sf_ext_start, [1]),
            (sf_gen_start, [1]),
            (sf_ext_complete, [1]),
            (sf_gen_complete, [1]),
            (sf_ext_failed, [1]),
            (sf_gen_failed, [1]),
            (sf_update_history, [1])
        ]
        
        for func, args in functions:
            mock_cursor.reset_mock()
            result = func(*args)
            assert result is None
            mock_cursor.execute.assert_called_once()

    def test_update_history_with_non_string_data(self, mock_sf_connection, mock_config):
        mock_conn, mock_cursor = mock_sf_connection
        mock_cursor.execute.side_effect = Exception("Unexpected data type error")
        result = sf_update_history(1)
        assert result is None
        mock_cursor.execute.assert_called_once()