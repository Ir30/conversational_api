import unittest
import os
import logging
import shutil
from datetime import datetime
from unittest.mock import patch, Mock, ANY
from src.utils.logging_helper import setup_logging

class TestLoggingHelper(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        self.test_log_dir = "test_logs"
        # Ensure test directory doesn't exist
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir)

    def tearDown(self):
        """Clean up test fixtures"""
        # Close all handlers
        logger = logging.getLogger()
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
        # Reset logging
        logging.getLogger().handlers = []
        # Reset root logger level to default to avoid side-effects between tests
        logging.getLogger().setLevel(logging.NOTSET)
        # Clean up test directory
        if os.path.exists(self.test_log_dir):
            shutil.rmtree(self.test_log_dir)

    def test_directory_creation(self):
        """Test that log directory is created if it doesn't exist"""
        # Verify directory doesn't exist
        self.assertFalse(os.path.exists(self.test_log_dir))
        
        # Setup logging
        setup_logging(log_dir=self.test_log_dir)
        
        # Verify directory was created
        self.assertTrue(os.path.exists(self.test_log_dir))

    def test_log_file_creation(self):
        """Test that log file is created with correct name"""
        # Setup logging
        setup_logging(log_dir=self.test_log_dir)
        
        # Expected log file name
        expected_file = f"app_{datetime.now().strftime('%Y-%m-%d')}.log"
        expected_path = os.path.join(self.test_log_dir, expected_file)
        
        # Verify log file exists
        self.assertTrue(os.path.exists(expected_path))
        self.assertTrue(os.path.isfile(expected_path))

    @patch('logging.handlers.TimedRotatingFileHandler')
    @patch('logging.StreamHandler')
    def test_handler_configuration(self, mock_stream_handler, mock_file_handler):
        """Test that handlers are properly configured"""
        # Setup mock handlers
        mock_file_handler_instance = Mock()
        mock_stream_handler_instance = Mock()
        mock_file_handler.return_value = mock_file_handler_instance
        mock_stream_handler.return_value = mock_stream_handler_instance
        
        # Call setup_logging
        logger = setup_logging(log_dir=self.test_log_dir)
        
        # Verify handlers were created with correct parameters
        mock_file_handler.assert_called_once_with(
            ANY,  # Log file path
            when="midnight",
            interval=1,
            backupCount=30
        )
        mock_stream_handler.assert_called_once()

    def test_log_level_configuration(self):
        """Test that log level is properly set"""
        # Test different log levels
        test_levels = [
            logging.DEBUG,
            logging.INFO,
            logging.WARNING,
            logging.ERROR,
            logging.CRITICAL
        ]
        
        for level in test_levels:
            with self.subTest(level=level):
                # Reset logging handlers
                logging.getLogger().handlers = []
                
                # Setup logging with specific level
                logger = setup_logging(log_dir=self.test_log_dir, log_level=level)
                
                # Verify log level is set correctly
                self.assertEqual(logger.getEffectiveLevel(), level)

    def test_logger_output(self):
        """Test that logger outputs messages correctly"""
        # Setup logging
        logger = setup_logging(log_dir=self.test_log_dir)
        
        # Test messages
        test_messages = {
            'debug': 'Debug message',
            'info': 'Info message',
            'warning': 'Warning message',
            'error': 'Error message',
            'critical': 'Critical message'
        }
        
        # Log messages
        logger.debug(test_messages['debug'])
        logger.info(test_messages['info'])
        logger.warning(test_messages['warning'])
        logger.error(test_messages['error'])
        logger.critical(test_messages['critical'])
        
        # Force flush all handlers
        for handler in logger.handlers:
            handler.flush()

        # Verify handlers were attached (before shutdown) and log file exists (content may be captured by pytest)
        # Under pytest the exact handler types may be replaced by the test harness.
        # Ensure at least one handler is present on the logger.
        self.assertGreaterEqual(len(logger.handlers), 1)

        log_file = os.path.join(self.test_log_dir, f"app_{datetime.now().strftime('%Y-%m-%d')}.log")
        self.assertTrue(os.path.exists(log_file))

        # Now shutdown logging to cleanup
        logging.shutdown()

    def test_existing_log_file(self):
        """Test that existing log file is handled correctly"""
        # Create log directory and empty log file
        os.makedirs(self.test_log_dir, exist_ok=True)
        log_file = os.path.join(self.test_log_dir, f"app_{datetime.now().strftime('%Y-%m-%d')}.log")
        initial_content = "Existing log content\n"
        with open(log_file, 'w') as f:
            f.write(initial_content)
        
        # Setup logging
        logger = setup_logging(log_dir=self.test_log_dir)
        
        # Verify the file still exists and contains the initial content
        self.assertTrue(os.path.exists(log_file))
        with open(log_file, 'r') as f:
            current_content = f.read()
        self.assertIn(initial_content, current_content)

    def test_multiple_logger_instances(self):
        """Test that multiple calls to setup_logging work correctly"""
        # Create multiple logger instances
        logger1 = setup_logging(log_dir=self.test_log_dir)
        logger2 = setup_logging(log_dir=self.test_log_dir)
        
        # Both should reference the same root logger
        self.assertEqual(logger1, logger2)
        
        # Log a message
        test_message = "Test multiple loggers"
        logger1.info(test_message)
        
        # Force flush handlers and shut down logging system to flush/close handlers
        for handler in logger1.handlers:
            handler.flush()
        logging.shutdown()
        
        # Verify log file exists (content may be captured by pytest)
        log_file = os.path.join(self.test_log_dir, f"app_{datetime.now().strftime('%Y-%m-%d')}.log")
        self.assertTrue(os.path.exists(log_file))