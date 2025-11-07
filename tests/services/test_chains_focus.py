import pytest
from unittest.mock import Mock, patch, AsyncMock
import tempfile
import os
from src.services.chains import Chains

@pytest.fixture
def mock_config():
    with patch('src.services.chains.config') as cfg:
        cfg.bedrock_haiku_model_id = 'h'
        cfg.bedrock_sonnet_model_id = 's'
        cfg.bedrock_sonnet_3_7_model_id = 's37'
        yield cfg

def test_format_docs_simple(mock_config):
    chains = Chains()
    class D:
        def __init__(self, content):
            self.page_content = content
    docs = [D('a'), D('b')]
    assert chains.format_docs(docs) == 'a\n\nb'

@pytest.mark.asyncio
async def test_extract_questions_from_document_happy_path(mock_config, tmp_path):
    chains = Chains()
    # create a fake file
    f = tmp_path / "doc.pdf"
    f.write_bytes(b'pdfdata')
    # Patch _async_bedrock_converse to return expected structure
    expected = {'output': {'message': {'content':[{'text':'Q1\nQ2'}]}}}
    chains._async_bedrock_converse = AsyncMock(return_value=expected)
    res = await chains.extract_questions_from_document(str(f))
    assert 'Q1' in res

@pytest.mark.asyncio
async def test_extract_questions_unsupported(mock_config):
    chains = Chains()
    with pytest.raises(Exception):
        await chains.extract_questions_from_document('no_such_file.unknown')

@pytest.mark.asyncio
async def test_async_bedrock_converse_exec(mock_config):
    chains = Chains()
    # Patch bedrock_client.converse to a simple callable
    chains.bedrock_client = Mock()
    chains.bedrock_client.converse = Mock(return_value={'ok': True})
    res = await chains._async_bedrock_converse({'maxTokens':1}, [])
    assert isinstance(res, dict)
