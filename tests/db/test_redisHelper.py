import pytest
import json
import time
from unittest.mock import Mock, patch, MagicMock
from src.db.redisHelper import RedisHelper
from src.auth.aws import AWSClass

@pytest.fixture
def mock_redis():
    with patch('redis.Redis') as mock:
        mock_client = MagicMock()
        mock.return_value = mock_client
        # expose the mocked Redis class on the instance so tests can assert constructor calls
        mock_client._mock_class = mock
        yield mock_client

@pytest.fixture
def mock_vault_response():
    mock_response = Mock()
    mock_response.json.return_value = {
        'data': {
            'data': {
                'credential': {
                    'auth': 'test_auth'
                }
            }
        }
    }
    return mock_response

@pytest.fixture(autouse=True)
def mock_vault_api(mock_vault_response):
    with patch('src.db.redisHelper.VaultApi') as mock_class:
        mock_instance = Mock()
        mock_instance.get_kv.return_value.json.return_value = {
            'data': {
                'data': {
                    'credential': {
                        'auth': 'test_auth'
                    }
                }
            }
        }
        mock_class.return_value = mock_instance
        yield mock_class

@pytest.fixture
def mock_config():
    # patch config where redisHelper imports it; use create=True because some
    # tests may replace the module in sys.modules with a fake module lacking
    # the expected attribute.
    with patch('src.db.redisHelper.config', create=True) as mock:
        mock.env_variable = {
            'REDIS:HOST': 'test.redis.host',
            'REDIS:PORT': '6379',
            'REDIS_VAULT_PATH': 'test/path'
        }
        yield mock

class TestRedisHelper:
    def test_init(self, mock_redis, mock_vault_api, mock_config):
        """Test initialization of RedisHelper"""
        helper = RedisHelper()
        assert helper.redis_client == mock_redis
        # assert the Redis constructor (the patched class) was called with these args
        mock_redis._mock_class.assert_called_once_with(
            host='test.redis.host',
            port=6379,
            password='test_auth',
            ssl=True,
            decode_responses=True,
            socket_connect_timeout=0.1,
            socket_timeout=2
        )

    def test_init_vault_error(self, mock_redis, mock_vault_api, mock_config):
        """Test initialization error handling"""
        mock_response = Mock()
        mock_response.text = "Invalid response"
        mock_response.json.side_effect = ValueError("Invalid JSON")
        mock_vault_api.return_value.get_kv.return_value = mock_response

        with pytest.raises(Exception) as exc_info:
            RedisHelper()
        assert "Failed to parse Vault response as JSON" in str(exc_info.value)

    def test_add_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test adding a conversation with knowledge_base"""
        helper = RedisHelper()
        mock_time = time.time()
        # ensure name key does not exist so set() is called
        mock_redis.exists.return_value = False
        
        kb_data = [{"filename": "https://wiki.example.com/page", "s3_path": "path/doc"}]
        helper.add_conversation("user1", "conv1", "Hello", "Hi", "chat", knowledge_base=kb_data, ts=mock_time)
        
        expected_data = {
            'userMsg': 'Hello',
            'botMsg': 'Hi',
            'knowledge_base': kb_data,
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(mock_time)),
            'rating': 0,
            'comment': ''
        }
        
        mock_redis.rpush.assert_called_once_with(
            'user1:chat:conv1',
            json.dumps(expected_data)
        )
        mock_redis.zadd.assert_called_once_with(
            'user1:chat:active',
            {'conv1': mock_time}
        )
        mock_redis.exists.assert_called_once_with('user1:conv1:name')
        mock_redis.set.assert_called_once_with('user1:conv1:name', 'Hello')

    def test_add_conversation_without_knowledge_base(self, mock_redis, mock_vault_api, mock_config):
        """Test adding a conversation without knowledge_base"""
        helper = RedisHelper()
        mock_time = time.time()
        mock_redis.exists.return_value = False
        
        helper.add_conversation("user1", "conv1", "Hello", "Hi", "chat", ts=mock_time)
        
        # knowledge_base should NOT be in data when not provided
        expected_data = {
            'userMsg': 'Hello',
            'botMsg': 'Hi',
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(mock_time)),
            'rating': 0,
            'comment': ''
        }
        
        mock_redis.rpush.assert_called_once_with(
            'user1:chat:conv1',
            json.dumps(expected_data)
        )

    def test_get_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving a conversation"""
        helper = RedisHelper()
        mock_messages = [
            json.dumps({'userMsg': 'Hello', 'botMsg': 'Hi'}),
            json.dumps({'userMsg': 'How are you?', 'botMsg': 'Good'})
        ]
        mock_redis.lrange.return_value = mock_messages
        
        result = helper.get_conversation("user1", "conv1", "chat")
        
        mock_redis.lrange.assert_called_once_with("user1:chat:conv1", 0, -1)
        assert len(result) == 2
        assert result[0]['userMsg'] == 'Hello'
        assert result[1]['userMsg'] == 'How are you?'

    def test_get_conversation_name(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving conversation name"""
        helper = RedisHelper()
        mock_redis.get.return_value = "Test Conversation"
        
        result = helper.get_conversation_name("user1", "conv1")
        
        mock_redis.get.assert_called_once_with("user1:conv1:name")
        assert result == "Test Conversation"

    def test_name_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test naming a conversation"""
        helper = RedisHelper()
        
        helper.name_conversation("user1", "conv1", "Test Name")
        
        mock_redis.set.assert_called_once_with("user1:conv1:name", "Test Name")

    def test_get_user_conversations(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving user conversations"""
        helper = RedisHelper()
        mock_redis.zrange.return_value = ["conv1", "conv2"]
        mock_redis.lrange.side_effect = [
            [json.dumps({'userMsg': 'Hello', 'botMsg': 'Hi'})],
            [json.dumps({'userMsg': 'Hey', 'botMsg': 'Hello'})]
        ]
        mock_redis.get.side_effect = ["Test Conv 1", "Test Conv 2"]
        
        result = helper.get_user_conversations("user1", "chat")
        
        assert len(result) == 2
        assert result[0]['conversation_id'] == "conv1"
        assert result[0]['name'] == "Test Conv 1"
        assert result[1]['conversation_id'] == "conv2"
        assert result[1]['name'] == "Test Conv 2"

    def test_rate_msg(self, mock_redis, mock_vault_api, mock_config):
        """Test rating a message"""
        helper = RedisHelper()
        mock_msg = json.dumps({'userMsg': 'Hello', 'botMsg': 'Hi', 'rating': 0, 'comment': ''})
        mock_redis.lindex.return_value = mock_msg
        
        helper.rate_msg("user1", "conv1", "chat", 0, rating=5, comment="Great!")
        
        expected_msg = json.dumps({'userMsg': 'Hello', 'botMsg': 'Hi', 'rating': 5, 'comment': 'Great!'})
        mock_redis.lset.assert_called_once_with("user1:chat:conv1", 0, expected_msg)

    def test_rate_msg_not_found(self, mock_redis, mock_vault_api, mock_config):
        """Test rating a non-existent message"""
        helper = RedisHelper()
        mock_redis.lindex.return_value = None
        
        with pytest.raises(ValueError) as exc_info:
            helper.rate_msg("user1", "conv1", "chat", 0)
        assert "Message at index 0 not found" in str(exc_info.value)

    def test_del_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test deleting a conversation"""
        helper = RedisHelper()
        current_time = time.time()
        with patch('time.time', return_value=current_time):
            helper.del_conversation("user1", "conv1", "chat")
        
        mock_redis.zrem.assert_called_once_with("user1:chat:active", "conv1")
        mock_redis.zadd.assert_called_once_with(
            "user1:chat:inactive",
            {"conv1": current_time}
        )
        mock_redis.rename.assert_called_once_with(
            "user1:chat:conv1",
            "user1:chat:conv1:deleted"
        )

    def test_get_deleted_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving a deleted conversation"""
        helper = RedisHelper()
        mock_messages = [
            json.dumps({'userMsg': 'Hello', 'botMsg': 'Hi'}),
            json.dumps({'userMsg': 'Bye', 'botMsg': 'Goodbye'})
        ]
        mock_redis.lrange.return_value = mock_messages
        
        result = helper.get_deleted_conversation("user1", "conv1", "chat")
        
        mock_redis.lrange.assert_called_once_with(
            "user1:chat:conv1:deleted",
            0, -1
        )
        assert len(result) == 2
        assert result[0]['userMsg'] == 'Hello'
        assert result[1]['userMsg'] == 'Bye'

    def test_get_conversation_recent(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving recent messages from a conversation"""
        helper = RedisHelper()
        mock_messages = [
            json.dumps({'userMsg': 'Recent1', 'botMsg': 'Hi1'}),
            json.dumps({'userMsg': 'Recent2', 'botMsg': 'Hi2'})
        ]
        mock_redis.lrange.return_value = mock_messages
        
        result = helper.get_conversation_recent("user1", "conv1", "chat", n=2)
        
        mock_redis.lrange.assert_called_once_with(
            "user1:chat:conv1",
            -2, -1
        )
        assert len(result) == 2
        assert result[0]['userMsg'] == 'Recent1'
        assert result[1]['userMsg'] == 'Recent2'

    def test_get_disabled_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving a disabled conversation"""
        helper = RedisHelper()
        mock_messages = ["msg1", "msg2"]
        mock_redis.lrange.return_value = mock_messages
        
        result = helper.get_disabled_conversation("user1", "conv1", "chat")
        
        mock_redis.lrange.assert_called_once_with(
            "user1:chat:conv1:disabled",
            0, -1
        )
        assert result == mock_messages

    def test_disable_conversation(self, mock_redis, mock_vault_api, mock_config):
        """Test disabling a conversation"""
        helper = RedisHelper()
        helper.disable_conversation("user1", "conv1", "chat")
        
        mock_redis.rename.assert_called_once_with(
            "user1:chat:conv1",
            "user1:chat:conv1:disabled"
        )

    def test_add_memory_entry(self, mock_redis, mock_vault_api, mock_config):
        """Test adding a memory entry."""
        helper = RedisHelper()
        mock_time = time.time()
        
        helper.add_memory_entry(
            "entity1",
            "What is X?",
            "X is Y",
            max_len=5,
            ts=mock_time
        )
        
        expected_data = {
            'question': 'What is X?',
            'answer': 'X is Y',
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(mock_time))
        }
        
        mock_redis.rpush.assert_called_once_with(
            'entity1:memory',
            json.dumps(expected_data)
        )
        mock_redis.ltrim.assert_called_once_with('entity1:memory', -5, -1)

    def test_get_memory_recent(self, mock_redis, mock_vault_api, mock_config):
        """Test retrieving recent memory entries"""
        helper = RedisHelper()
        mock_entries = [
            json.dumps({'question': 'Q1', 'answer': 'A1'}),
            json.dumps({'question': 'Q2', 'answer': 'A2'})
        ]
        mock_redis.lrange.return_value = mock_entries
        
        result = helper.get_memory_recent("entity1", n=2)
        
        mock_redis.lrange.assert_called_once_with('entity1:memory', -2, -1)
        assert len(result) == 2
        assert result[0]['question'] == 'Q1'
        assert result[1]['question'] == 'Q2'

    def test_get_memory_recent_parse_error(self, mock_redis, mock_vault_api, mock_config):
        """Test handling invalid JSON in memory entries"""
        helper = RedisHelper()
        mock_entries = ['invalid json', 'more invalid json']
        mock_redis.lrange.return_value = mock_entries
        
        result = helper.get_memory_recent("entity1", n=2)
        
        assert result == mock_entries

    def test_clear_memory(self, mock_redis, mock_vault_api, mock_config):
        """Test clearing memory entries"""
        helper = RedisHelper()
        helper.clear_memory("entity1")
        
        mock_redis.delete.assert_called_once_with('entity1:memory')

    def test_flush(self, mock_redis, mock_vault_api, mock_config):
        """Test flushing the database"""
        helper = RedisHelper()
        helper._flush()
        
        mock_redis.flushdb.assert_called_once()