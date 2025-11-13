from unittest.mock import Mock, patch
import pytest
import os

@pytest.fixture
def mock_aws_config():
    with patch('src.config.config') as mock_conf:
        mock_conf.region = 'us-east-1'
        mock_conf.bedrock_url_endpoint = 'https://test-bedrock-endpoint'
        mock_conf.sf_account = 'test_account'
        mock_conf.sf_role = 'test_role'
        mock_conf.sf_wh = 'test_warehouse'
        mock_conf.sf_database = 'test_db'
        mock_conf.env_variable = {'SF_VAULT_PATH': 'test/path'}
        yield mock_conf

@pytest.fixture
def mock_aws_class():
    mock_aws = Mock()
    mock_session = Mock()
    mock_bedrock = Mock()
    mock_s3 = Mock()
    
    mock_session.client.return_value = mock_bedrock
    mock_session.resource.return_value = mock_s3
    
    mock_aws.return_value.get_bedrock_client.return_value = mock_bedrock
    mock_aws.return_value.get_s3_client.return_value = mock_s3
    mock_aws.return_value.session = mock_session
    
    return mock_aws