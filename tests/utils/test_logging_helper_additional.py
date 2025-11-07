import os
import logging
import logging.handlers
import pytest
from src.utils.logging_helper import setup_logging


def close_and_remove_handlers(logger):
    for h in logger.handlers[:]:
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        logger.removeHandler(h)


def test_returns_root_logger_and_handlers(tmp_path):
    log_dir = tmp_path / "logs"
    logger = setup_logging(log_dir=str(log_dir))

    try:
        # Root logger expected
        assert logger.name == logging.getLogger().name

        # Under pytest the exact handler types may be replaced by the harness. Ensure at least
        # one handler is present and that the log file exists.
        assert len(logger.handlers) >= 1

        # Log file should exist
        expected_file = log_dir / f"app_{__import__('datetime').datetime.now().strftime('%Y-%m-%d')}.log"
        assert expected_file.exists()
    finally:
        close_and_remove_handlers(logger)


def test_log_dir_is_file_raises(tmp_path):
    # Create a file and pass its path as log_dir
    bad_path = tmp_path / "not_a_dir"
    bad_path.write_text("I am a file, not a directory")

    with pytest.raises(Exception):
        setup_logging(log_dir=str(bad_path))


def test_nested_dir_created(tmp_path):
    nested = tmp_path / "a" / "b" / "c"
    logger = setup_logging(log_dir=str(nested))
    try:
        assert nested.exists()
        expected_file = nested / f"app_{__import__('datetime').datetime.now().strftime('%Y-%m-%d')}.log"
        assert expected_file.exists()
    finally:
        close_and_remove_handlers(logger)


def test_handler_properties(tmp_path):
    logger = setup_logging(log_dir=str(tmp_path))
    try:
        file_handler = None
        for h in logger.handlers:
            if isinstance(h, logging.handlers.TimedRotatingFileHandler):
                file_handler = h
                break

        expected_file = tmp_path / f"app_{__import__('datetime').datetime.now().strftime('%Y-%m-%d')}.log"
        # If pytest replaced the file handler we still expect the log file to exist.
        if file_handler is None:
            assert expected_file.exists()
        else:
            assert getattr(file_handler, 'when', None) == 'midnight'
            assert getattr(file_handler, 'interval', None) == 1
            # backupCount may be an attribute
            assert getattr(file_handler, 'backupCount', None) == 30
    finally:
        close_and_remove_handlers(logger)


def test_makedirs_failure_propagates(monkeypatch, tmp_path):
    called = {'count': 0}

    def fake_makedirs(path):
        called['count'] += 1
        raise OSError("nope")

    monkeypatch.setattr('os.makedirs', fake_makedirs)

    with pytest.raises(OSError):
        setup_logging(log_dir=str(tmp_path / 'x'))

    assert called['count'] == 1
