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
    # Async tests removed per request to avoid pytest-asyncio dependency