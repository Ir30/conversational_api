"""Additional tests for chat_backup batch operations."""

import os
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta

from src.batch import chat_backup


def test_check_partial_and_get_date_range_defaults(monkeypatch):
    # no env vars
    monkeypatch.delenv('start_date', raising=False)
    monkeypatch.delenv('end_date', raising=False)
    partial, s, e = chat_backup.check_partial_and_get_date_range()
    assert partial is True
    assert s == e
    # date should be yesterday
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    assert s == yesterday


def test_check_partial_and_get_date_range_given_range(monkeypatch):
    monkeypatch.setenv('start_date', '2025-01-01')
    monkeypatch.setenv('end_date', '2025-01-05')
    partial, s, e = chat_backup.check_partial_and_get_date_range()
    assert partial is False
    assert s == '2025-01-01'
    assert e == '2025-01-05'


def test_check_partial_and_get_date_range_invalid(monkeypatch):
    monkeypatch.setenv('start_date', '2025-02-01')
    monkeypatch.setenv('end_date', '2025-01-01')
    with pytest.raises(ValueError):
        chat_backup.check_partial_and_get_date_range()

    monkeypatch.delenv('end_date', raising=False)
    with pytest.raises(ValueError):
        chat_backup.check_partial_and_get_date_range()


class DummyRedisHelper:
    def __init__(self):
        self.calls = []
    def get_conversation(self, user_id, conv_id, chat_type):
        return [{'userMsg':'u','botMsg':'b'}]
    def get_deleted_conversation(self, user_id, conv_id, chat_type):
        return []
    def get_disabled_conversation(self, user_id, conv_id, chat_type):
        return []
    def get_conversation_name(self, user_id, conv_id):
        return 'name'


def test_backup_conversation_history_to_s3_basic(monkeypatch, tmp_path):
    redis_helper = DummyRedisHelper()
    user_id = 'user1'
    chat_type = 'cto'
    conversations = [('conv1', 1600000000), 'conv2']
    s3_backup_directory = 'base/dir'
    partial = False
    s3_client = MagicMock()
    bucket_name = 'bucket'

    paths = chat_backup.backup_conversation_history_to_s3(
        redis_helper, user_id, chat_type, conversations,
        s3_backup_directory, partial, s3_client, bucket_name
    )
    assert isinstance(paths, list)
    assert len(paths) == 2
    assert all(p.startswith('base/dir/') for p in paths)
    # ensure s3_client.put_object called twice
    assert s3_client.put_object.call_count == 2


def test_backup_conversation_history_to_s3_errors(monkeypatch):
    # simulate redis exceptions and s3 upload error
    class BadRedis(DummyRedisHelper):
        def get_conversation(self, *a, **k):
            raise RuntimeError('redis fail')
        def get_deleted_conversation(self, *a, **k):
            raise RuntimeError('del fail')
        def get_disabled_conversation(self, *a, **k):
            raise RuntimeError('dis fail')
        def get_conversation_name(self, *a, **k):
            raise RuntimeError('name fail')
    redis_helper = BadRedis()
    convs = [('c',None)]
    s3_client = MagicMock()
    s3_client.put_object.side_effect = Exception('upload fail')

    paths = chat_backup.backup_conversation_history_to_s3(
        redis_helper, 'u','t',convs,'dir',False,s3_client,'bucket'
    )
    # upload should have attempted then skipped and returned []
    assert paths == []


def test_backup_and_collect_user_conversations_dryrun(monkeypatch):
    # redis_client stub
    fake_redis = MagicMock()
    fake_redis.zrangebyscore.return_value = [(b'conv', 123)]
    with patch('src.batch.chat_backup.RedisHelper') as mock_rh, \
         patch('src.batch.chat_backup.AWSClass') as mock_aws:
        mock_rh.return_value.get_client.return_value = fake_redis
        res = chat_backup.backup_and_collect_user_conversations(
            ('user','cto'), 'dir', 0, 10, False, 'bucket', dry_run=True)
        # Because both active and inactive return the same item, result may contain duplicates
        assert res == ['conv', 'conv']


def test_backup_and_collect_user_conversations_no_convos(monkeypatch):
    fake_redis = MagicMock()
    fake_redis.zrangebyscore.return_value = []
    with patch('src.batch.chat_backup.RedisHelper') as mock_rh, \
         patch('src.batch.chat_backup.AWSClass') as mock_aws:
        mock_rh.return_value.get_client.return_value = fake_redis
        res = chat_backup.backup_and_collect_user_conversations(
            ('user','cto'), 'dir', 0, 10, False, 'bucket', dry_run=False)
        assert res == []


def test_backup_and_collect_user_conversations_exception(monkeypatch):
    with patch('src.batch.chat_backup.RedisHelper') as mock_rh, \
         patch('src.batch.chat_backup.AWSClass') as mock_aws:
        mock_rh.side_effect = Exception('redis fail')
        res = chat_backup.backup_and_collect_user_conversations(
            ('user','cto'), 'dir', 0, 10, False, 'bucket', dry_run=False)
        assert res == []
