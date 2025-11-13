import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
from fastapi import FastAPI
from routes.user import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)

@pytest.fixture
def mock_redis():
    with patch('routes.user.RedisHelper') as mock:
        redis_instance = Mock()
        mock.return_value = redis_instance
        yield redis_instance

def test_get_conversations_with_conversation_id(mock_redis):
    # Arrange
    conversation_data = [{
        'conversation_id': '123',
        'name': 'Test Conversation',
        'content': [{'userMsg': 'test', 'botMsg': 'response', 'time': '2023-01-01-12-00-00', 'rating': 0, 'comment': ''}]
    }]
    mock_redis.get_user_conversations.return_value = conversation_data
    request_data = {"user_id": "user1", "conversation_id": "123", "chat_type": "cto"}

    # Act
    response = client.post("/getConversations", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {"conversations": conversation_data}
    mock_redis.get_user_conversations.assert_called_once_with("user1", "cto", ["123"])

def test_get_conversations_without_conversation_id(mock_redis):
    # Arrange
    conversation_data = [{
        'conversation_id': '123',
        'name': 'Test Conversation',
        'content': [{'userMsg': 'test', 'botMsg': 'response', 'time': '2023-01-01-12-00-00', 'rating': 0, 'comment': ''}]
    }]
    mock_redis.get_user_conversations.return_value = conversation_data
    request_data = {"user_id": "user1", "chat_type": "cto"}

    # Act
    response = client.post("/getConversations", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {"conversations": conversation_data}
    mock_redis.get_user_conversations.assert_called_once_with("user1", "cto")

def test_get_conversations_not_found_with_id(mock_redis):
    # Arrange
    mock_redis.get_user_conversations.return_value = None
    request_data = {"user_id": "user1", "conversation_id": "123", "chat_type": "cto"}

    # Act
    response = client.post("/getConversations", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == "Conversation not found"

def test_get_conversations_none_found(mock_redis):
    # Arrange
    mock_redis.get_user_conversations.return_value = None
    request_data = {"user_id": "user1", "chat_type": "cto"}

    # Act
    response = client.post("/getConversations", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == "No conversations found"

def test_get_conversations_error(mock_redis):
    # Arrange
    mock_redis.get_user_conversations.side_effect = Exception("Test error")
    request_data = {"user_id": "user1", "chat_type": "cto"}

    # Act
    response = client.post("/getConversations", json=request_data)

    # Assert
    assert response.status_code == 400
    assert response.json() == "Test error"

def test_name_conversation_success(mock_redis):
    # Arrange
    mock_redis.name_conversation.return_value = True
    request_data = {
        "user_id": "user1",
        "conversation_id": "123",
        "name": "New Name"
    }

    # Act
    response = client.post("/name_conversation", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {"message": "Success"}
    mock_redis.name_conversation.assert_called_once_with("user1", "123", "New Name")

def test_name_conversation_failure(mock_redis):
    # Arrange
    mock_redis.name_conversation.return_value = False
    request_data = {
        "user_id": "user1",
        "conversation_id": "123",
        "name": "New Name"
    }

    # Act
    response = client.post("/name_conversation", json=request_data)

    # Assert
    assert response.status_code == 400
    assert response.json() == {"message": "Failure"}

def test_name_conversation_error(mock_redis):
    # Arrange
    mock_redis.name_conversation.side_effect = Exception("Test error")
    request_data = {
        "user_id": "user1",
        "conversation_id": "123",
        "name": "New Name"
    }

    # Act
    response = client.post("/name_conversation", json=request_data)

    # Assert
    assert response.status_code == 400
    assert response.json() == {"message": "Test error"}

def test_rate_message_success(mock_redis):
    # Arrange
    request_data = {
        "user_id": "user1",
        "conversation_id": "123",
        "chat_type": "cto",
        "msg_index": 0,
        "rating": 5,
        "comment": "Great response"
    }

    # Act
    response = client.post("/rateMsg", json=request_data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {"message": "Rating updated successfully"}
    mock_redis.rate_msg.assert_called_once_with(
        "user1", "123", "cto", 0, 5, "Great response"
    )

def test_rate_message_error(mock_redis):
    # Arrange
    mock_redis.rate_msg.side_effect = Exception("Test error")
    request_data = {
        "user_id": "user1",
        "conversation_id": "123",
        "chat_type": "cto",
        "msg_index": 0,
        "rating": 5,
        "comment": "Great response"
    }

    # Act
    response = client.post("/rateMsg", json=request_data)

    # Assert
    assert response.status_code == 400
    assert response.json() == {"message": "Test error"}

def test_delete_conversation_specific(mock_redis):
    # Arrange
    headers = {"Content-Type": "application/json"}
    data = {
        "user_id": "user1",
        "conversation_id": "123",
        "chat_type": "cto"
    }

    # Act
    response = client.request("DELETE", "/conversation", headers=headers, json=data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {}
    mock_redis.del_conversation.assert_called_once_with("user1", "123", "cto")
    mock_redis.del_all_conversations.assert_not_called()

def test_delete_all_conversations(mock_redis):
    # Arrange
    headers = {"Content-Type": "application/json"}
    data = {
        "user_id": "user1",
        "conversation_id": "all",
        "chat_type": "cto"
    }

    # Act
    response = client.request("DELETE", "/conversation", headers=headers, json=data)

    # Assert
    assert response.status_code == 200
    assert response.json() == {}
    mock_redis.del_all_conversations.assert_called_once_with("user1", "cto")
    mock_redis.del_conversation.assert_not_called()

def test_delete_conversation_error(mock_redis):
    # Arrange
    mock_redis.del_conversation.side_effect = Exception("Test error")
    headers = {"Content-Type": "application/json"}
    data = {
        "user_id": "user1",
        "conversation_id": "123",
        "chat_type": "cto"
    }

    # Act
    response = client.request("DELETE", "/conversation", headers=headers, json=data)

    # Assert
    assert response.status_code == 400
    assert response.json() == "Test error"
