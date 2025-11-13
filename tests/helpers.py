"""Helper utilities for test environment setup."""
from unittest.mock import MagicMock, patch

class MockEnvironment:
    """A class to manage test environment configuration and mocks."""
    
    @staticmethod
    def setup_config_mocks():
        """Set up all necessary config mocks."""
        config_patches = {
            'app_id': 'test-app',
            'vault_url': 'http://localhost:8200',
            'region': 'us-east-1',
            'index_name': 'test-index',
            'env_variable': {
                'OPENAPI_VERSION': '3.0.0',
                'REGION': 'us-east-1',
                'API_VERSION': '1.0',
                'VAULT_URL': 'http://localhost:8200',
                'REDIS:HOST': 'localhost',
                'REDIS:PORT': '6379',
                'REDIS_VAULT_PATH': 'test/redis',
                'APP_ID': 'test-app',
                'ENV': 'test',
                'SERVICE': 'test-service',
                'OPENSEARCH:PORT': '9200',
                'OPENSEARCH:HOST': 'localhost',
                'INDEX_NAME': 'test-index',
                'BEDROCK_URL_ENDPOINT': 'http://localhost:8000',
                'BEDROCK_SONNET_MODEL_ID': 'test-model',
                'BEDROCK_HAIKU_MODEL_ID': 'test-model',
                'BEDROCK_SONNET_3_7_MODEL_ID': 'test-model',
                'RETRIEVED_DOCUMENT_SIZE': '5',
                'SF_USER': 'test-user',
                'SF_PASSWORD': 'test-password',
                'SF_ROLE': 'test-role',
                'SF_WH': 'test-warehouse',
                'SF_AUTHENTICATOR': 'test-auth',
                'SF_ACCOUNT': 'test-account',
                'SF_DATABASE': 'test-db',
                'SF_VAULT_PATH': 'test/snowflake'
            }
        }
        
        patches = []
        for key, value in config_patches.items():
            patch_path = f'src.config.config.{key}'
            if isinstance(value, dict):
                mock = MagicMock()
                mock.get = lambda k, default='': value.get(k, default)
                patches.append(patch(patch_path, mock))
            else:
                patches.append(patch(patch_path, value))
        
        return patches

    @staticmethod
    def create_mock_vault_api():
        """Create a mock VaultApi class."""
        class MockVaultApi:
            def __init__(self, aws_class=None):
                self.aws_class = aws_class
                self.headers = {
                    "X-Vault-Auth": "mock-auth",
                    "X-VA-ApplicationId": "test-app"
                }
                self.vault_url = 'http://localhost:8200'

            def get_kv(self, path):
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    'data': {
                        'data': {
                            'credential': {
                                'auth': {
                                    'host': 'localhost',
                                    'port': '6379',
                                    'password': 'test'
                                }
                            }
                        }
                    }
                }
                return mock_response

        return MockVaultApi

    @staticmethod
    def create_mock_aws():
        """Create a mock AWS class."""
        class MockAWSClass:
            def __init__(self):
                pass

            def get_base64_auth(self):
                return "mock-base64-auth"

        return MockAWSClass