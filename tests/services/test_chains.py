import asyncio
import os
import secrets

import pytest
from unittest.mock import Mock, patch, AsyncMock

# Ensure legacy langchain.debug is available during tests
import importlib
import sys
import types
try:
    _lc = importlib.import_module("langchain")
    if not hasattr(_lc, "debug"):
        try:
            setattr(_lc, "debug", False)
        except Exception:
            pass
except Exception:
    fake_langchain = types.ModuleType("langchain")
    fake_langchain.debug = False
    sys.modules["langchain"] = fake_langchain

from src.services.chains import Chains


@pytest.fixture
def mock_bedrock_client():
    mock_client = Mock()
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Mocked response"}]}}
    }
    return mock_client


@pytest.fixture
def mock_aws_class():
    with patch("src.services.chains.AWSClass") as mock_aws:
        instance = mock_aws.return_value
        instance.get_bedrock_client.return_value = Mock()
        yield mock_aws


@pytest.fixture
def mock_chatbedrock():
    with patch("src.services.chains.ChatBedrock") as mock_chat:
        instance = mock_chat.return_value
        # ensure ainvoke can be awaited
        instance.ainvoke = AsyncMock(return_value="Test answer")
        # the runnable chaining may call the instance as a callable; ensure that returns a string
        instance.__call__ = Mock(return_value="Test answer")
        yield mock_chat


@pytest.fixture(autouse=True)
def mock_config():
    with patch("src.services.chains.config") as cfg:
        cfg.bedrock_haiku_model_id = "haiku-model"
        cfg.bedrock_sonnet_model_id = "sonnet-model"
        cfg.bedrock_sonnet_3_7_model_id = "sonnet-3.7-model"
        yield cfg


@pytest.fixture(autouse=True)
def mock_stroutputparser():
    # Replace the StrOutputParser used in chains with a simple parser that returns strings
    with patch("src.services.chains.StrOutputParser") as mock_parser:
        mock_inst = mock_parser.return_value
        mock_inst.ainvoke = AsyncMock(return_value="Test answer")
        mock_inst.__call__ = Mock(return_value="Test answer")
        yield mock_parser


@pytest.fixture
def chains(mock_aws_class, mock_chatbedrock):
    # AWSClass and ChatBedrock are patched by fixtures; instantiate Chains
    return Chains()


@pytest.fixture
def mock_token():
    with patch("secrets.token_hex", return_value="mock_token"):
        yield


class TestChains:
    def test_init(self, chains, mock_aws_class):
        assert chains.haiku_model_id == "haiku-model"
        assert chains.sonnet_model_id == "sonnet-model"
        assert chains.sonnet_3_7_model_id == "sonnet-3.7-model"
        assert chains.kwargs["max_tokens"] == 3000
        assert chains.extraction_kwargs["max_tokens"] == 6000
        mock_aws_class.assert_called_once()

    def test_format_docs(self, chains):
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("Page 1"), MockDoc("Page 2")]
        assert chains.format_docs(docs) == "Page 1\n\nPage 2"

    def test_format_docs_empty_list(self, chains):
        """Test format_docs with empty document list"""
        docs = []
        assert chains.format_docs(docs) == ""

    def test_format_docs_single_doc(self, chains):
        """Test format_docs with single document"""
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("Single Page")]
        assert chains.format_docs(docs) == "Single Page"

    def test_supported_formats_attribute(self, chains):
        """Test that supported formats are correctly defined"""
        assert '.pdf' in chains.SUPPORTED_FORMATS
        assert '.docx' in chains.SUPPORTED_FORMATS
        assert '.xlsx' in chains.SUPPORTED_FORMATS
        assert '.xls' in chains.SUPPORTED_FORMATS
        assert chains.SUPPORTED_FORMATS['.pdf'] == 'pdf'
        assert chains.SUPPORTED_FORMATS['.docx'] == 'docx'
        assert chains.SUPPORTED_FORMATS['.xlsx'] == 'xlsx'
        assert chains.SUPPORTED_FORMATS['.xls'] == 'xls'

    def test_question_answer_verbose_mode(self, chains):
        """Test question_answer with verbose=True"""
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("Test content")]
        result = chains.question_answer(docs, "What is this?", "Previous context", verbose=True)
        # Result should be a coroutine (from ainvoke)
        assert hasattr(result, '__await__') or callable(result)

    def test_question_answer_non_verbose_mode(self, chains):
        """Test question_answer with verbose=False"""
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("Test content")]
        result = chains.question_answer(docs, "What is this?", None, verbose=False)
        # Result should be a coroutine (from ainvoke)
        assert hasattr(result, '__await__') or callable(result)

    def test_question_answer_uses_deterministic_salt(self, chains):
        """Verify deterministic salt is used in question_answer"""
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("Content")]
        # Call question_answer - verify no random salt is generated
        with patch('secrets.token_hex') as mock_secrets:
            result = chains.question_answer(docs, "Q?", "memory", verbose=True)
            # Should not call secrets.token_hex since we use fixed salt
            mock_secrets.assert_not_called()

    def test_init_attributes(self, chains):
        """Test that Chains __init__ sets all attributes correctly"""
        assert chains.haiku_model_id is not None
        assert chains.sonnet_model_id is not None
        assert chains.sonnet_3_7_model_id is not None
        assert chains.bedrock_client is not None
        assert chains.kwargs is not None
        assert chains.extraction_kwargs is not None
        assert isinstance(chains.kwargs, dict)
        assert isinstance(chains.extraction_kwargs, dict)

    def test_kwargs_config(self, chains):
        """Test that kwargs are set correctly for model inference"""
        assert chains.kwargs["temperature"] == 0.0
        assert chains.kwargs["top_k"] == 1
        assert chains.extraction_kwargs["temperature"] == 0.0
        assert chains.extraction_kwargs["top_k"] == 1

    def test_models_initialized(self, chains):
        """Test that ChatBedrock models are initialized"""
        assert chains.haiku_model is not None
        assert chains.sonnet_model is not None
        assert chains.sonnet_extraction_model is not None

    def test_extract_questions_file_not_found(self, chains):
        """Test extract_questions_from_document with non-existent file"""
        loop = asyncio.new_event_loop()
        try:
            with pytest.raises(Exception) as exc_info:
                loop.run_until_complete(
                    chains.extract_questions_from_document("nonexistent_file.pdf")
                )
            assert "Document file not found" in str(exc_info.value) or "not found" in str(exc_info.value).lower()
        finally:
            loop.close()

    def test_extract_questions_unsupported_format(self, chains):
        """Test extract_questions_from_document with unsupported file format"""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".unknown") as tmp:
            tmp.write(b"test content")
            tmp.flush()
            
            loop = asyncio.new_event_loop()
            try:
                with pytest.raises(Exception) as exc_info:
                    loop.run_until_complete(
                        chains.extract_questions_from_document(tmp.name)
                    )
                assert "Unsupported file format" in str(exc_info.value) or "format" in str(exc_info.value).lower()
            finally:
                loop.close()

    def test_extract_questions_pdf_happy_path(self, chains, mock_bedrock_client):
        """Test extract_questions_from_document with valid PDF"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "Extracted questions"}]}}
        }
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF content")
            tmp.flush()
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                assert result == "Extracted questions"
            finally:
                loop.close()

    def test_extract_questions_docx_happy_path(self, chains, mock_bedrock_client):
        """Test extract_questions_from_document with valid DOCX"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "Questions from docx"}]}}
        }
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".docx") as tmp:
            tmp.write(b"DOCX content")
            tmp.flush()
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                assert result == "Questions from docx"
            finally:
                loop.close()

    def test_extract_questions_empty_response(self, chains, mock_bedrock_client):
        """Test extract_questions_from_document with empty response content"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": []}}
        }
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF content")
            tmp.flush()
            
            loop = asyncio.new_event_loop()
            try:
                with pytest.raises(Exception) as exc_info:
                    loop.run_until_complete(
                        chains.extract_questions_from_document(tmp.name)
                    )
                assert "No content received" in str(exc_info.value) or "content" in str(exc_info.value).lower()
            finally:
                loop.close()

    def test_extract_questions_invalid_response_format(self, chains, mock_bedrock_client):
        """Test extract_questions_from_document with invalid response format"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {"invalid": "format"}
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF content")
            tmp.flush()
            
            loop = asyncio.new_event_loop()
            try:
                with pytest.raises(Exception) as exc_info:
                    loop.run_until_complete(
                        chains.extract_questions_from_document(tmp.name)
                    )
                assert "Unexpected response format" in str(exc_info.value) or "unexpected" in str(exc_info.value).lower()
            finally:
                loop.close()

    def test_async_bedrock_converse_success(self, chains, mock_bedrock_client):
        """Test _async_bedrock_converse successful call"""
        chains.bedrock_client = mock_bedrock_client
        mock_response = {"output": {"message": {"content": [{"text": "Response"}]}}}
        chains.bedrock_client.converse.return_value = mock_response
        
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                chains._async_bedrock_converse(
                    {"maxTokens": 1000},
                    [{"role": "user", "content": "Test"}]
                )
            )
            assert result == mock_response
        finally:
            loop.close()

    def test_async_bedrock_converse_with_config(self, chains, mock_bedrock_client):
        """Test _async_bedrock_converse passes correct config"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {"output": {"message": {"content": [{"text": "OK"}]}}}
        
        inference_config = {"maxTokens": 2000, "temperature": 0.5}
        messages = [{"role": "user", "content": "Hello"}]
        
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(
                chains._async_bedrock_converse(inference_config, messages)
            )
            
            # Verify converse was called with correct parameters
            chains.bedrock_client.converse.assert_called_once()
            call_kwargs = chains.bedrock_client.converse.call_args[1]
            assert call_kwargs["modelId"] == chains.sonnet_3_7_model_id
            assert call_kwargs["inferenceConfig"] == inference_config
            assert call_kwargs["messages"] == messages
        finally:
            loop.close()

    def test_format_docs_preserves_order(self, chains):
        """Test that format_docs preserves document order"""
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("First"), MockDoc("Second"), MockDoc("Third")]
        result = chains.format_docs(docs)
        assert result == "First\n\nSecond\n\nThird"
        # Verify order is preserved
        assert result.index("First") < result.index("Second")
        assert result.index("Second") < result.index("Third")

    # Async tests removed per request to avoid pytest-asyncio dependency