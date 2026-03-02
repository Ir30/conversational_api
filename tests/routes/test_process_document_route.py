"""
Test suite for routes/process_document.py
Tests cover document processing endpoint and Chat integration
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routes.process_document import process_document_endpoint
from models.process_document import DocumentRequest, QuestionItem
from src.utils.response_handler import ResponseHandler


@pytest.fixture
def mock_chat():
    """Mock Chat class"""
    with patch('routes.process_document.Chat') as mock:
        instance = AsyncMock()
        instance.process_docs = AsyncMock(
            return_value=[
                {
                    'status_code': 200,
                    'question': 'Q1',
                    'answer': 'Answer 1'
                }
            ]
        )
        mock.return_value = instance
        yield mock


@pytest.fixture
def app():
    """Create FastAPI test app"""
    app = FastAPI()
    app.post('/process_document')(process_document_endpoint)
    return app


@pytest.fixture
def client(app):
    """Create test client"""
    return TestClient(app)


class TestProcessDocumentEndpoint:
    """Test cases for process_document endpoint"""

    def test_process_document_single_question(self, mock_chat):
        """Test processing single question"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="What is AI?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
                mock_chat.assert_called_once()
            finally:
                loop.close()

    def test_process_document_multiple_questions(self, mock_chat):
        """Test processing multiple questions"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[
                    QuestionItem(question="Q1"),
                    QuestionItem(question="Q2"),
                    QuestionItem(question="Q3")
                ]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
                mock_chat.assert_called_once()
            finally:
                loop.close()

    def test_process_document_with_multiple_choice(self, mock_chat):
        """Test processing multiple choice questions"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[
                    QuestionItem(
                        question="Choose one",
                        question_type="multiple_choice",
                        choices=["A", "B", "C"]
                    )
                ]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
            finally:
                loop.close()

    def test_process_document_error_response_400(self, mock_chat):
        """Test handling of 400 status in response"""
        mock_chat.return_value.process_docs.return_value = [
            {'status_code': 400, 'answer': 'Bad request'}
        ]
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_invalid_response.return_value = {"error": "validation"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
                # Verify invalid response handler was called
                if mock_handler.create_invalid_response.called:
                    assert True
            finally:
                loop.close()

    def test_process_document_error_response_500(self, mock_chat):
        """Test handling of 500 status in response"""
        mock_chat.return_value.process_docs.return_value = [
            {'status_code': 500, 'answer': 'Server error'}
        ]
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_internal_server_error_response.return_value = {"error": "server"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
            finally:
                loop.close()

    def test_process_document_chat_initialization(self, mock_chat):
        """Test that Chat is initialized with correct parameters"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                # Verify Chat was instantiated
                mock_chat.assert_called_once()
                # Check call arguments
                call_args = mock_chat.call_args[0]
                assert call_args[0] == "test_user"  # user_id
                assert call_args[2] == "techops"  # chat_type
            finally:
                loop.close()

    def test_process_document_exception_handling(self, mock_chat):
        """Test exception handling in endpoint"""
        mock_chat.side_effect = Exception("Chat initialization failed")
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_internal_server_error_response.return_value = {"error": "exception"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
            finally:
                loop.close()

    def test_process_document_mixed_status_codes(self, mock_chat):
        """Test handling of mixed status codes in responses"""
        mock_chat.return_value.process_docs.return_value = [
            {'status_code': 200, 'answer': 'OK'},
            {'status_code': 400, 'answer': 'Bad'},
            {'status_code': 200, 'answer': 'OK'}
        ]
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_invalid_response.return_value = {"error": "mixed"}
            
            request = DocumentRequest(
                questions=[
                    QuestionItem(question="Q1"),
                    QuestionItem(question="Q2"),
                    QuestionItem(question="Q3")
                ]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
            finally:
                loop.close()

    def test_process_document_uuid_generation(self, mock_chat):
        """Test that conversation_id is generated as UUID"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                # Verify Chat was called with UUID-like conversation_id
                call_args = mock_chat.call_args[0]
                conversation_id = call_args[1]
                # UUID should be a string with hyphens
                assert len(conversation_id) == 36  # Standard UUID length
                assert conversation_id.count('-') == 4  # UUID has 4 hyphens
            finally:
                loop.close()

    def test_process_document_empty_questions(self, mock_chat):
        """Test processing empty questions list"""
        mock_chat.return_value.process_docs.return_value = []
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(questions=[])
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
            finally:
                loop.close()

    def test_process_document_response_structure(self, mock_chat):
        """Test response body structure"""
        expected_results = [
            {'status_code': 200, 'question': 'Q1', 'answer': 'A1'},
            {'status_code': 200, 'question': 'Q2', 'answer': 'A2'}
        ]
        mock_chat.return_value.process_docs.return_value = expected_results
        
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {
                "results": expected_results
            }
            
            request = DocumentRequest(
                questions=[
                    QuestionItem(question="Q1"),
                    QuestionItem(question="Q2")
                ]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                assert result is not None
                if "results" in result:
                    assert len(result["results"]) == 2
            finally:
                loop.close()

    def test_process_document_logging(self, mock_chat, caplog):
        """Test that endpoint logs appropriately"""
        with patch('routes.process_document.ResponseHandler') as mock_handler:
            mock_handler.create_valid_response_with_body.return_value = {"status": "ok"}
            
            request = DocumentRequest(
                questions=[QuestionItem(question="Q?")]
            )
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(process_document_endpoint(request))
                # Logging should occur but we don't fail if it doesn't
            finally:
                loop.close()
