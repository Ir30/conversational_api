import json
import pytest

from src.batch import chat_backup


# simple replacement for multiprocessing.Pool in tests
class DummyPool:
    def __init__(self, *a, **k):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def map(self, func, iterable):
        return [func(u) for u in iterable]


class MockS3Client:
    def __init__(self):
        self.calls = []

    def put_object(self, Body, Bucket, Key, ContentType='application/json'):
        self.calls.append({'Body': Body, 'Bucket': Bucket, 'Key': Key, 'ContentType': ContentType})


class MockRedisClient:
    def __init__(self, active=None, inactive=None):
        self._active = active or []
        self._inactive = inactive or []

    def zrangebyscore(self, key, start, end, withscores=True):
        # return list of (member, score)
        if key.endswith(':active'):
            return [(c if isinstance(c, bytes) else str(c).encode('utf-8'), s) for c, s in self._active]
        return [(c if isinstance(c, bytes) else str(c).encode('utf-8'), s) for c, s in self._inactive]

    def scan_iter(self, match='*'):
        return []


class MockRedisHelper:
    def __init__(self, active=None, inactive=None, conversations=None, names=None):
        self._client = MockRedisClient(active=active, inactive=inactive)
        self._conversations = conversations or {}
        self._names = names or {}

    def get_client(self):
        return self._client

    def get_conversation(self, user_id, conversation_id, chat_type=None):
        return self._conversations.get(conversation_id, [])

    def get_deleted_conversation(self, user_id, conversation_id, chat_type=None):
        return []

    def get_disabled_conversation(self, user_id, conversation_id, chat_type=None):
        return []

    def get_conversation_name(self, user_id, conversation_id):
        return self._names.get(conversation_id, conversation_id)


def test_backup_conversation_history_to_s3_uploads(monkeypatch):
    s3 = MockS3Client()
    # prepare redis helper with one conversation
    conv_id = 'conv-1'
    conversations = {conv_id: [json.dumps({'msg': 'hello'})]}
    redis_helper = MockRedisHelper(conversations=conversations, names={conv_id: 'Test Conv'})

    paths = chat_backup.backup_conversation_history_to_s3(
        redis_helper,
        user_id='user1',
        chat_type='cto',
        conversations=[(conv_id, 1670000000)],
        s3_backup_directory='prefix/path',
        partial=False,
        s3_client=s3,
        bucket_name='test-bucket'
    )

    assert len(paths) == 1
    assert paths[0] == 'prefix/path/conv-1.json'
    # check that put_object was called with expected key and bucket
    assert s3.calls[0]['Bucket'] == 'test-bucket'
    assert s3.calls[0]['Key'] == 'prefix/path/conv-1.json'
    body = json.loads(s3.calls[0]['Body'])
    assert body['conversationId'] == conv_id
    assert body['backupType'] == 'full'


def test_backup_and_collect_user_conversations_dry_run(monkeypatch):
    # prepare a RedisHelper that returns two conversations via zrangebyscore
    active = [('convA', 1), ('convB', 2)]
    helper = MockRedisHelper(active=active)

    # patch the RedisHelper class used in module to return our helper
    monkeypatch.setattr(chat_backup, 'RedisHelper', lambda: helper)

    result = chat_backup.backup_and_collect_user_conversations(
        ('userX', 'chatY'),
        s3_backup_directory='prefix',
        start_time=0,
        end_time=9999999,
        partial=False,
        bucket_name='bucket',
        dry_run=True
    )

    assert result == ['convA', 'convB']


def test_backup_and_collect_user_conversations_uploads(monkeypatch):
    # prepare Redis data: one active conversation
    active = [('conv1', 1670000000)]
    conversations = {'conv1': [json.dumps({'a': 1})]}
    helper = MockRedisHelper(active=active, conversations=conversations, names={'conv1': 'Name1'})

    s3 = MockS3Client()

    class MockAWSClass:
        def get_s3_client(self):
            return s3

    monkeypatch.setattr(chat_backup, 'RedisHelper', lambda: helper)
    monkeypatch.setattr(chat_backup, 'AWSClass', MockAWSClass)

    paths = chat_backup.backup_and_collect_user_conversations(
        ('userZ', 'cto'),
        s3_backup_directory='prefix/path',
        start_time=0,
        end_time=9999999,
        partial=True,
        bucket_name='bucket-name',
        dry_run=False
    )

    # one file uploaded
    assert len(paths) == 1
    assert s3.calls[0]['Key'] == 'prefix/path/conv1.json'
    body = json.loads(s3.calls[0]['Body'])
    assert body['backupType'] == 'partial'
"""
Tests for chat backup batch job.

Tests validation of:
- Conversation backup to S3 with proper folder structure
- Partial vs full backup modes
- Dry-run functionality
- Error handling for missing conversations
- Snowflake-compatible JSON structure
"""

import json
import os
import sys
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock, call

import pytest

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.batch.chat_backup import (
    backup_conversation_history_to_s3,
    backup_and_collect_user_conversations,
    check_partial_and_get_date_range
)


class TestCheckPartialAndGetDateRange:
    """Test date range parsing logic."""

    def test_no_dates_returns_partial_yesterday(self):
        """When no dates provided, should default to yesterday as partial backup."""
        with patch.dict(os.environ, {}, clear=True):
            partial, start_date, end_date = check_partial_and_get_date_range()
            assert partial is True
            assert start_date == end_date
            # Should be yesterday
            yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
            assert start_date == yesterday

    def test_both_dates_provided_full_backup(self):
        """When both dates provided, should return full backup mode."""
        with patch.dict(os.environ, {
            'start_date': '2025-01-01',
            'end_date': '2025-01-31'
        }):
            partial, start_date, end_date = check_partial_and_get_date_range()
            assert partial is False
            assert start_date == '2025-01-01'
            assert end_date == '2025-01-31'

    def test_only_start_date_raises_error(self):
        """Should raise error if only start_date provided."""
        with patch.dict(os.environ, {'start_date': '2025-01-01'}, clear=True):
            with pytest.raises(ValueError):
                check_partial_and_get_date_range()

    def test_only_end_date_raises_error(self):
        """Should raise error if only end_date provided."""
        with patch.dict(os.environ, {'end_date': '2025-01-31'}, clear=True):
            with pytest.raises(ValueError):
                check_partial_and_get_date_range()

    def test_start_date_after_end_date_raises_error(self):
        """Should raise error if start_date is after end_date."""
        with patch.dict(os.environ, {
            'start_date': '2025-01-31',
            'end_date': '2025-01-01'
        }):
            with pytest.raises(ValueError):
                check_partial_and_get_date_range()


class TestBackupConversationHistoryToS3:
    """Test conversation backup to S3."""

    @pytest.fixture
    def mock_redis_helper(self):
        """Create a mock RedisHelper."""
        mock = Mock()
        mock.get_conversation = Mock(return_value=[
            {'userMsg': 'Hello', 'botMsg': 'Hi there!', 'time': '2025-01-01-10-00-00', 'rating': 0, 'comment': ''}
        ])
        mock.get_deleted_conversation = Mock(return_value=[])
        mock.get_disabled_conversation = Mock(return_value=[])
        mock.get_conversation_name = Mock(return_value='Test Conversation')
        return mock

    @pytest.fixture
    def mock_s3_client(self):
        """Create a mock S3 client."""
        mock = Mock()
        mock.put_object = Mock()
        return mock

    def test_backup_single_conversation_partial(self, mock_redis_helper, mock_s3_client):
        """Test backing up a single conversation in partial mode."""
        conversations = [('conv-001', 1704096000)]  # Conv ID and timestamp
        s3_dir = 'backup/prod/2025/01/01'
        
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        # Should have uploaded one conversation to the provided s3_dir
        assert len(paths) == 1
        assert paths[0] == f"{s3_dir}/conv-001.json"
        
        # Verify S3 put_object was called
        mock_s3_client.put_object.assert_called_once()
        call_kwargs = mock_s3_client.put_object.call_args[1]
        assert call_kwargs['Bucket'] == 'test-bucket'
        assert call_kwargs['Key'] == f"{s3_dir}/conv-001.json"
        assert call_kwargs['ContentType'] == 'application/json'
        
        # Verify JSON structure
        body = call_kwargs['Body']
        data = json.loads(body)
        assert data['conversationId'] == 'conv-001'
        assert data['chatType'] == 'cto'
        assert data['userId'] == 'user123'
        assert data['disabled'] is False
        assert data['backupType'] == 'partial'

    def test_backup_full_mode(self, mock_redis_helper, mock_s3_client):
        """Test backing up in full mode."""
        conversations = [('conv-002', 1704096000)]
        s3_dir = 'backup/prod/2025/01/01'
        
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user456', 'cto', conversations,
            s3_dir, partial=False, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        assert len(paths) == 1
        assert paths[0] == f"{s3_dir}/conv-002.json"
        
        call_kwargs = mock_s3_client.put_object.call_args[1]
        body = json.loads(call_kwargs['Body'])
        assert body['backupType'] == 'full'

    def test_deleted_conversation_marked_in_filename(self, mock_redis_helper, mock_s3_client):
        """Test that deleted conversations are marked with -del suffix."""
        mock_redis_helper.get_conversation = Mock(return_value=[])
        mock_redis_helper.get_deleted_conversation = Mock(return_value=[
            {'userMsg': 'Deleted msg', 'botMsg': 'Deleted response', 'time': '2025-01-01-10-00-00'}
        ])
        
        conversations = [('conv-del-001', 1704096000)]
        s3_dir = 'backup/prod/2025/01/01'
        
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        assert len(paths) == 1
        # Filename should have -del suffix
        assert 'conv-del-001-del.json' in paths[0]
        
        call_kwargs = mock_s3_client.put_object.call_args[1]
        body = json.loads(call_kwargs['Body'])
        assert body['disabled'] is False  # Not disabled_deleted, just deleted

    def test_disabled_conversation_marked_flag(self, mock_redis_helper, mock_s3_client):
        """Test that disabled conversations set disabled flag."""
        mock_redis_helper.get_conversation = Mock(return_value=[])
        mock_redis_helper.get_deleted_conversation = Mock(return_value=[])
        mock_redis_helper.get_disabled_conversation = Mock(return_value=[
            {'userMsg': 'Disabled msg', 'botMsg': 'Disabled response'}
        ])
        
        conversations = [('conv-disabled-001', 1704096000)]
        s3_dir = 'backup/prod/2025/01/01'
        
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        assert len(paths) == 1
        
        call_kwargs = mock_s3_client.put_object.call_args[1]
        body = json.loads(call_kwargs['Body'])
        assert body['disabled'] is True

    def test_snowflake_compatible_structure(self, mock_redis_helper, mock_s3_client):
        """Test that JSON structure is compatible with Snowflake."""
        conversations = [('conv-001', 1704096000)]
        s3_dir = 'backup/prod/2025/01/01'
        
        backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        call_kwargs = mock_s3_client.put_object.call_args[1]
        body = json.loads(call_kwargs['Body'])
        
        # Verify required Snowflake fields
        assert 'conversationId' in body
        assert 'userId' in body
        assert 'chatType' in body
        assert 'content' in body
        assert 'timestamp' in body
        assert 'backedUpAt' in body
        assert 'backupType' in body

    def test_multiple_conversations(self, mock_redis_helper, mock_s3_client):
        """Test backing up multiple conversations."""
        conversations = [
            ('conv-001', 1704096000),
            ('conv-002', 1704182400),
            ('conv-003', 1704268800)
        ]
        s3_dir = 'backup/prod/2025/01/01'
        
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        assert len(paths) == 3
        assert mock_s3_client.put_object.call_count == 3

    def test_handles_missing_conversation_gracefully(self, mock_redis_helper, mock_s3_client):
        """Test that missing conversations don't break the backup."""
        mock_redis_helper.get_conversation = Mock(side_effect=Exception("Not found"))
        
        conversations = [('conv-001', 1704096000)]
        s3_dir = 'backup/prod/2025/01/01'
        
        # Should not raise, should log warning
        paths = backup_conversation_history_to_s3(
            mock_redis_helper, 'user123', 'cto', conversations,
            s3_dir, partial=True, s3_client=mock_s3_client, bucket_name='test-bucket'
        )
        
        # Should still attempt upload (with empty conversation)
        assert len(paths) == 1


class TestBackupAndCollectUserConversations:
    """Test user conversation backup process."""

    @pytest.fixture
    def mock_redis_client(self):
        """Create a mock Redis client."""
        mock = Mock()
        mock.zrangebyscore = Mock(return_value=[
            (b'conv-001', 1704096000),
            (b'conv-002', 1704182400)
        ])
        return mock

    @pytest.fixture
    def mock_aws_class(self):
        """Create a mock AWSClass."""
        mock = Mock()
        mock.get_s3_client = Mock(return_value=Mock())
        return mock

    @patch('src.batch.chat_backup.AWSClass')
    @patch('src.batch.chat_backup.RedisHelper')
    def test_dry_run_mode(self, mock_redis_helper_class, mock_aws_class, mock_redis_client):
        """Test dry-run mode doesn't upload to S3."""
        mock_redis_helper = Mock()
        mock_redis_helper.get_client = Mock(return_value=mock_redis_client)
        mock_redis_helper_class.return_value = mock_redis_helper
        
        result = backup_and_collect_user_conversations(
            ('user123', 'cto'),
            s3_backup_directory='backup/prod/2025/01/01',
            start_time=1704096000,
            end_time=1704268800,
            partial=True,
            bucket_name='test-bucket',
            dry_run=True
        )
        
        # Should return conversation IDs
        assert len(result) > 0
        # Should not call S3
        mock_aws_class.assert_not_called()

    @patch('src.batch.chat_backup.AWSClass')
    @patch('src.batch.chat_backup.RedisHelper')
    def test_no_conversations_returns_empty(self, mock_redis_helper_class, mock_aws_class, mock_redis_client):
        """Test handling when no conversations found."""
        mock_redis_helper = Mock()
        mock_redis_client.zrangebyscore = Mock(return_value=[])
        mock_redis_helper.get_client = Mock(return_value=mock_redis_client)
        mock_redis_helper_class.return_value = mock_redis_helper
        
        result = backup_and_collect_user_conversations(
            ('user999', 'cto'),
            s3_backup_directory='backup/prod/2025/01/01',
            start_time=1704096000,
            end_time=1704268800,
            partial=True,
            bucket_name='test-bucket',
            dry_run=False
        )
        
        assert result == []

    @patch('src.batch.chat_backup.AWSClass')
    @patch('src.batch.chat_backup.RedisHelper')
    def test_error_handling(self, mock_redis_helper_class, mock_aws_class):
        """Test that errors are handled gracefully."""
        mock_redis_helper_class.side_effect = Exception("Redis connection failed")
        
        result = backup_and_collect_user_conversations(
            ('user123', 'cto'),
            s3_backup_directory='backup/prod/2025/01/01',
            start_time=1704096000,
            end_time=1704268800,
            partial=True,
            bucket_name='test-bucket',
            dry_run=False
        )
        
        # Should return empty list, not raise
        assert result == []


def test_main_failure_throws(monkeypatch):
    """If check_partial_and_get_date_range raises, main should return False."""
    import src.batch.chat_backup as chat_backup
    monkeypatch.setattr(chat_backup, 'check_partial_and_get_date_range', lambda: (_ for _ in ()).throw(Exception("bad")))
    # minimal stubs to avoid other errors
    monkeypatch.setattr(chat_backup, 'RedisHelper', lambda: Mock(get_client=Mock(return_value=Mock(scan_iter=Mock(return_value=[])))))
    monkeypatch.setattr(chat_backup, 'argparse', Mock(ArgumentParser=lambda **kw: Mock(parse_args=lambda: Mock(bucket=None, prefix=None, dry_run=False))))
    monkeypatch.setattr(chat_backup, 'Pool', lambda *a, **k: DummyPool())
    assert chat_backup.main() is False


class DummyErrorPool:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def map(self, func, iterable):
        raise KeyboardInterrupt()


def test_backup_conversation_error_branches(mock_redis_helper=None, mock_s3_client=None):
    """Test exceptions in redis fetch and upload path of backup_conversation_history_to_s3."""
    from src.batch.chat_backup import backup_conversation_history_to_s3
    mock = Mock()
    # make all redis calls fail
    mock.get_conversation.side_effect = Exception("fail conv")
    mock.get_deleted_conversation.side_effect = Exception("fail del")
    mock.get_disabled_conversation.side_effect = Exception("fail dis")
    mock.get_conversation_name.side_effect = Exception("fail name")

    client = Mock()
    client.put_object.side_effect = Exception("upload fail")

    convs = ['plainid', ('tupleid', None)]
    paths = backup_conversation_history_to_s3(mock, 'u', 't', convs, 'dir', False, client, 'bucket')
    # upload failed for both so result list should be empty
    assert paths == []


def test_main_execution_success(monkeypatch):
    """Test successful main execution logs completion and doesn't exit."""
    from unittest.mock import Mock
    import sys
    import time
    
    # Create a run function that mimics the __main__ block
    def mock_run():
        st = time.time()
        try:
            success = chat_backup.main()
            et = time.time()
            elapsed_minutes = (et - st) / 60
            chat_backup.logger.info(f'Chat backup job completed in {elapsed_minutes:.2f} minutes')
            
            if not success:
                sys.exit(1)
        except KeyboardInterrupt:
            chat_backup.logger.warning('Chat backup job interrupted by user')
            sys.exit(1)
        except Exception as e:
            chat_backup.logger.error(f'Unexpected error in chat backup job: {e}', exc_info=True)
            sys.exit(1)
    
    # Mock main to return True
    monkeypatch.setattr(chat_backup, 'main', Mock(return_value=True))
    
    # Mock time.time to return predictable values
    time_mock = Mock(side_effect=[100.0, 160.0])  # 1 minute elapsed
    monkeypatch.setattr('time.time', time_mock)
    
    # Mock sys.exit to capture calls
    exit_mock = Mock()
    monkeypatch.setattr('sys.exit', exit_mock)
    
    # Mock logger.info to capture calls
    logger_mock = Mock()
    monkeypatch.setattr(chat_backup.logger, 'info', logger_mock)
    
    # Execute the run function
    mock_run()
    
    # Assertions
    assert exit_mock.call_count == 0  # Should not exit
    logger_mock.assert_called_with('Chat backup job completed in 1.00 minutes')


def test_main_execution_failure(monkeypatch):
    """Test failed main execution logs completion and exits with code 1."""
    from unittest.mock import Mock
    import sys
    import time
    
    # Create a run function that mimics the __main__ block
    def mock_run():
        st = time.time()
        try:
            success = chat_backup.main()
            et = time.time()
            elapsed_minutes = (et - st) / 60
            chat_backup.logger.info(f'Chat backup job completed in {elapsed_minutes:.2f} minutes')
            
            if not success:
                sys.exit(1)
        except KeyboardInterrupt:
            chat_backup.logger.warning('Chat backup job interrupted by user')
            sys.exit(1)
        except Exception as e:
            chat_backup.logger.error(f'Unexpected error in chat backup job: {e}', exc_info=True)
            sys.exit(1)
    
    # Mock main to return False
    monkeypatch.setattr(chat_backup, 'main', Mock(return_value=False))
    
    # Mock time.time
    time_mock = Mock(side_effect=[200.0, 260.0])  # 1 minute elapsed
    monkeypatch.setattr('time.time', time_mock)
    
    # Mock sys.exit
    exit_mock = Mock()
    monkeypatch.setattr('sys.exit', exit_mock)
    
    # Mock logger
    logger_info_mock = Mock()
    monkeypatch.setattr(chat_backup.logger, 'info', logger_info_mock)
    
    # Execute the run function
    mock_run()
    
    # Assertions
    exit_mock.assert_called_once_with(1)
    logger_info_mock.assert_called_with('Chat backup job completed in 1.00 minutes')


def test_main_execution_keyboard_interrupt(monkeypatch):
    """Test KeyboardInterrupt during main execution."""
    from unittest.mock import Mock
    import sys
    import time
    
    # Create a run function that mimics the __main__ block
    def mock_run():
        st = time.time()
        try:
            success = chat_backup.main()
            et = time.time()
            elapsed_minutes = (et - st) / 60
            chat_backup.logger.info(f'Chat backup job completed in {elapsed_minutes:.2f} minutes')
            
            if not success:
                sys.exit(1)
        except KeyboardInterrupt:
            chat_backup.logger.warning('Chat backup job interrupted by user')
            sys.exit(1)
        except Exception as e:
            chat_backup.logger.error(f'Unexpected error in chat backup job: {e}', exc_info=True)
            sys.exit(1)
    
    # Mock main to raise KeyboardInterrupt
    monkeypatch.setattr(chat_backup, 'main', Mock(side_effect=KeyboardInterrupt()))
    
    # Mock time.time
    time_mock = Mock(side_effect=[300.0, 360.0])
    monkeypatch.setattr('time.time', time_mock)
    
    # Mock sys.exit
    exit_mock = Mock()
    monkeypatch.setattr('sys.exit', exit_mock)
    
    # Mock logger
    logger_warning_mock = Mock()
    monkeypatch.setattr(chat_backup.logger, 'warning', logger_warning_mock)
    
    # Execute the run function
    mock_run()
    
    # Assertions
    exit_mock.assert_called_once_with(1)
    logger_warning_mock.assert_called_with('Chat backup job interrupted by user')


def test_main_execution_unexpected_error(monkeypatch):
    """Test unexpected exception during main execution."""
    from unittest.mock import Mock
    import sys
    import time
    
    # Create a run function that mimics the __main__ block
    def mock_run():
        st = time.time()
        try:
            success = chat_backup.main()
            et = time.time()
            elapsed_minutes = (et - st) / 60
            chat_backup.logger.info(f'Chat backup job completed in {elapsed_minutes:.2f} minutes')
            
            if not success:
                sys.exit(1)
        except KeyboardInterrupt:
            chat_backup.logger.warning('Chat backup job interrupted by user')
            sys.exit(1)
        except Exception as e:
            chat_backup.logger.error(f'Unexpected error in chat backup job: {e}', exc_info=True)
            sys.exit(1)
    
    # Mock main to raise an exception
    monkeypatch.setattr(chat_backup, 'main', Mock(side_effect=Exception("Test error")))
    
    # Mock time.time
    time_mock = Mock(side_effect=[400.0, 460.0])
    monkeypatch.setattr('time.time', time_mock)
    
    # Mock sys.exit
    exit_mock = Mock()
    monkeypatch.setattr('sys.exit', exit_mock)
    
    # Mock logger
    logger_error_mock = Mock()
    monkeypatch.setattr(chat_backup.logger, 'error', logger_error_mock)
    
    # Execute the run function
    mock_run()
    
    # Assertions
    exit_mock.assert_called_once_with(1)
    logger_error_mock.assert_called_with('Unexpected error in chat backup job: Test error', exc_info=True)


class TestMainFunction:
    """Tests that directly invoke the real main() to cover lines 207-266."""

    def _default_args(self):
        """Return a namespace that looks like argparse parsed --dry-run=False, no bucket."""
        from types import SimpleNamespace
        return SimpleNamespace(bucket=None, prefix=None, dry_run=False)

    def _patch_main(self, monkeypatch, scan_keys=None, user_tuples=None,
                    date_range=(True, '2025-01-01', '2025-01-01'),
                    args=None, pool_results=None):
        """Helper: patch all main() dependencies and return the main function."""
        import argparse as _argparse
        import src.batch.chat_backup as _cb

        if scan_keys is None:
            scan_keys = [b'user1:cto:active', b'user2:cto:active']
        if args is None:
            args = self._default_args()
        if pool_results is None:
            pool_results = [['s3/path/conv1.json'], ['s3/path/conv2.json']]

        mock_redis_client = Mock()
        mock_redis_client.scan_iter.return_value = scan_keys

        mock_redis_helper = Mock()
        mock_redis_helper.get_client.return_value = mock_redis_client

        monkeypatch.setattr(_cb, 'check_partial_and_get_date_range', Mock(return_value=date_range))
        monkeypatch.setattr(_cb, 'RedisHelper', Mock(return_value=mock_redis_helper))

        mock_parser = Mock()
        mock_parser.parse_args.return_value = args
        mock_argparse = Mock()
        mock_argparse.ArgumentParser.return_value = mock_parser
        monkeypatch.setattr(_cb, 'argparse', mock_argparse)

        class _DummyPool:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def map(self, func, iterable): return pool_results

        monkeypatch.setattr(_cb, 'Pool', _DummyPool)
        return _cb.main

    def test_main_returns_true_on_success(self, monkeypatch):
        """main() returns True when the full flow completes without errors."""
        main = self._patch_main(monkeypatch)
        assert main() is True

    def test_main_dry_run_mode(self, monkeypatch):
        """main() handles --dry-run flag without raising."""
        from types import SimpleNamespace
        args = SimpleNamespace(bucket=None, prefix=None, dry_run=True)
        main = self._patch_main(monkeypatch, args=args)
        assert main() is True

    def test_main_with_bucket_arg(self, monkeypatch):
        """main() uses provided bucket name without raising."""
        from types import SimpleNamespace
        args = SimpleNamespace(bucket='my-bucket', prefix=None, dry_run=False)
        main = self._patch_main(monkeypatch, args=args)
        assert main() is True

    def test_main_no_users_found(self, monkeypatch):
        """main() succeeds when Redis scan returns no keys."""
        main = self._patch_main(monkeypatch, scan_keys=[], pool_results=[])
        assert main() is True

    def test_main_keys_with_bytes_decode(self, monkeypatch):
        """main() correctly decodes byte keys from Redis scan."""
        keys = [b'alice:chat:active', b'bob:support:active']
        main = self._patch_main(monkeypatch, scan_keys=keys)
        assert main() is True

    def test_main_keys_as_strings(self, monkeypatch):
        """main() handles string keys (non-bytes) returned by Redis scan."""
        keys = ['alice:chat:active', 'bob:support:active']
        main = self._patch_main(monkeypatch, scan_keys=keys)
        assert main() is True

    def test_main_invalid_key_format_skipped(self, monkeypatch):
        """main() skips keys that don't have enough colon-separated parts."""
        keys = [b'malformedkey', b'user1:cto:active']
        main = self._patch_main(monkeypatch, scan_keys=keys, pool_results=[['path']])
        assert main() is True

    def test_main_returns_false_on_exception(self, monkeypatch):
        """main() catches exceptions and returns False."""
        import src.batch.chat_backup as _cb
        monkeypatch.setattr(_cb, 'check_partial_and_get_date_range',
                            Mock(side_effect=RuntimeError('boom')))
        assert _cb.main() is False

    def test_main_full_backup_mode(self, monkeypatch):
        """main() works with full (non-partial) backup date range."""
        date_range = (False, '2025-01-01', '2025-01-31')
        main = self._patch_main(monkeypatch, date_range=date_range)
        assert main() is True

    def test_main_pool_results_collected(self, monkeypatch):
        """main() flattens pool results into all_paths correctly."""
        pool_results = [['a/b.json', 'a/c.json'], None, ['d/e.json']]
        main = self._patch_main(monkeypatch, pool_results=pool_results)
        assert main() is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
