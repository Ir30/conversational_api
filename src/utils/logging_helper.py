import os
import logging.handlers
from datetime import datetime

def setup_logging(log_dir="logs", log_level=logging.INFO):
    """
    Sets up logging configuration with file and console handlers.
    
    Args:
        log_dir (str): Directory where log files will be stored
        log_level: Logging level (default: logging.INFO)
    
    Returns:
        logger: Configured logger instance
    """
    # Create logs directory if it doesn't exist
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Generate log file path
    log_file = os.path.join(log_dir, f"app_{datetime.now().strftime('%Y-%m-%d')}.log")
    
    # Create log file if it doesn't exist
    if not os.path.exists(log_file):
        open(log_file, 'w').close()
    
    # Create handlers
    file_handler = logging.handlers.TimedRotatingFileHandler(
        log_file,
        when="midnight",
        interval=1,
        backupCount=30
    )
    console_handler = logging.StreamHandler()
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s [%(filename)s:line %(lineno)d]',
        handlers=[file_handler, console_handler]
    )
    
    return logging.getLogger()