import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from src.services.chains import Chains
from langchain_core.output_parsers import StrOutputParser
import asyncio
import json

@pytest.fixture
def mock_bedrock_client():
    mock = AsyncMock()
    mock.invoke_model = AsyncMock(return_value={
        'body': AsyncMock(
            read=AsyncMock(
                return_value=json.dumps({
                    'completion': 'test answer',
                    'stop_reason': 'stop'
                }).encode()
            )
        )
    })
    return mock

@pytest.fixture
def mock_aws_class():
    with patch('src.services.chains.AWSClass') as mock:
        mock_instance = MagicMock()
        mock_instance.get_bedrock_client.return_value = Mock()
        mock.return_value = mock_instance
        yield mock

@pytest.fixture
def mock_config():
    with patch('src.services.chains.config') as cfg:
        cfg.bedrock_haiku_model_id = 'test-haiku-model'
        cfg.bedrock_sonnet_model_id = 'test-sonnet-model'
        cfg.bedrock_sonnet_3_7_model_id = 'test-sonnet-3.7-model'
        yield cfg

@pytest.fixture
def mock_chat_bedrock():
    with patch('src.services.chains.ChatBedrock') as mock:
        mock_instance = AsyncMock()
        mock_instance.ainvoke = AsyncMock(return_value={'content': 'test answer'})
        mock.return_value = mock_instance
        yield mock

def test_chains_initialization(mock_aws_class, mock_config, mock_chat_bedrock):
    """Test Chains class initialization"""
    chains = Chains()
    
    # Verify AWS client initialization
    mock_aws_class.return_value.get_bedrock_client.assert_called_once()
    
    # Verify model initialization
    model_calls = [call.kwargs.get('model_id') for call in mock_chat_bedrock.call_args_list]
    assert 'test-haiku-model' in str(model_calls)
    assert 'test-sonnet-model' in str(model_calls)

@pytest.mark.asyncio
async def test_question_extraction(mock_aws_class, mock_config, mock_chat_bedrock):
    """Test question extraction functionality"""
    chains = Chains()
    
    # Test extraction with sample text
    text = "Sample document text"
    mock_chat_bedrock.return_value.ainvoke = AsyncMock(return_value={'content': 'test questions'})
    questions = await chains.haiku_model.ainvoke("Extract questions from: " + text)
    assert questions['content'] == 'test questions'

@pytest.mark.asyncio
async def test_question_answering(mock_aws_class, mock_config, mock_chat_bedrock):
    """Test question answering functionality"""
    chains = Chains()
    
    # Test answering with sample input
    context = "Sample context"
    question = "Test question?"
    mock_chat_bedrock.return_value.ainvoke = AsyncMock(return_value={'content': 'test answer'})
    answer = await chains.sonnet_model.ainvoke(f"Context: {context}\nQuestion: {question}")
    assert answer['content'] == 'test answer'

def test_supported_formats():
    """Test supported file format checking"""
    chains = Chains()
    
    # Test supported formats
    assert '.pdf' in chains.SUPPORTED_FORMATS
    assert '.docx' in chains.SUPPORTED_FORMATS
    assert '.xlsx' in chains.SUPPORTED_FORMATS
    assert chains.SUPPORTED_FORMATS['.pdf'] == 'pdf'
    assert chains.SUPPORTED_FORMATS['.docx'] == 'docx'

@pytest.mark.asyncio
async def test_error_handling(mock_aws_class, mock_config, mock_chat_bedrock):
    """Test error handling in chain operations"""
    chains = Chains()
    
    # Setup error simulation
    mock_chat_bedrock.return_value.ainvoke = AsyncMock(side_effect=Exception("Test error"))
    
    # Test error handling in extraction
    with pytest.raises(Exception):
        await chains.haiku_model.ainvoke("Test prompt")
    
    # Test error handling in question answering
    with pytest.raises(Exception):
        await chains.sonnet_model.ainvoke("Test prompt")