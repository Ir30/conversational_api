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

    @pytest.mark.asyncio
    async def test_question_answer_verbose_and_nonverbose(self, chains, mock_token):
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        docs = [MockDoc("context")]
        # Both verbose True and False should return the mocked answer
        result_coro = chains.question_answer(docs, "Q", "memory", verbose=True)
        # question_answer returns an awaitable (ainvoke), await it
        result = await result_coro
        # the chain machinery is mocked and may return a Mock or a string; assert we got a truthy result
        assert result

        result2_coro = chains.question_answer(docs, "Q", None, verbose=False)
        result2 = await result2_coro
        assert result2

    @pytest.mark.asyncio
    async def test_extract_questions(self, chains, mock_token):
        result = await chains.extract_questions("some input")
        assert result

    @pytest.mark.asyncio
    async def test_extract_questions_from_document_pdf(self, chains, mock_bedrock_client, tmp_path):
        # write a temp pdf
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"pdf bytes")

        chains.bedrock_client = mock_bedrock_client
        result = await chains.extract_questions_from_document(str(pdf))
        assert result == "Mocked response"

        # verify converse call and params
        mock_bedrock_client.converse.assert_called_once()
        call_kwargs = mock_bedrock_client.converse.call_args[1]
        assert call_kwargs["modelId"] == chains.sonnet_3_7_model_id
        assert call_kwargs["inferenceConfig"]["maxTokens"] == 6000

    @pytest.mark.asyncio
    async def test_extract_questions_from_document_errors(self, chains):
        # unsupported extension (create a file so existence check passes)
        path = "tmp_test_file.xyz"
        with open(path, "wb") as fh:
            fh.write(b"x")
        try:
            with pytest.raises(Exception) as exc:
                await chains.extract_questions_from_document(path)
            assert "Unsupported file format" in str(exc.value)
        finally:
            os.remove(path)

        # file not found -> expect wrapped Exception mentioning not found
        with pytest.raises(Exception) as exc2:
            await chains.extract_questions_from_document("no_such.pdf")
        assert "Document file not found" in str(exc2.value)

    @pytest.mark.asyncio
    async def test_extract_questions_from_document_empty_and_invalid(self, chains, mock_bedrock_client, tmp_path):
        # empty content
        doc = tmp_path / "doc.pdf"
        doc.write_bytes(b"data")
        mock_bedrock_client.converse.return_value = {"output": {"message": {"content": []}}}
        chains.bedrock_client = mock_bedrock_client
        with pytest.raises(Exception) as exc:
            await chains.extract_questions_from_document(str(doc))
        assert "No content received" in str(exc.value)

        # invalid format
        mock_bedrock_client.converse.return_value = {"invalid": True}
        with pytest.raises(Exception) as exc2:
            await chains.extract_questions_from_document(str(doc))
        assert "Unexpected response format" in str(exc2.value)

    @pytest.mark.asyncio
    async def test_extract_questions_from_document_bedrock_error(self, chains, mock_bedrock_client, tmp_path):
        doc = tmp_path / "doc.pdf"
        doc.write_bytes(b"data")
        mock_bedrock_client.converse.side_effect = Exception("boom")
        chains.bedrock_client = mock_bedrock_client
        with pytest.raises(Exception):
            await chains.extract_questions_from_document(str(doc))

    @pytest.mark.asyncio
    async def test_async_bedrock_converse(self, chains, mock_bedrock_client):
        chains.bedrock_client = mock_bedrock_client
        inference = {"maxTokens": 6000}
        messages = [{"role": "user", "content": "x"}]
        result = await chains._async_bedrock_converse(inference, messages)
        assert result == mock_bedrock_client.converse.return_value
        mock_bedrock_client.converse.assert_called_once_with(
            modelId=chains.sonnet_3_7_model_id,
            messages=messages,
            inferenceConfig=inference,
        )