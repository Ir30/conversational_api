"""Mock AWS module for tests."""
from unittest.mock import MagicMock

class MockAWSClass:
    def __init__(self):
        self.region = 'us-west-2'
        self.session = MagicMock()
        self.s3 = MagicMock()
        self.s3.download_file = MagicMock()
        self.s3.upload_file = MagicMock()
        self.session.client.return_value = self.s3
        self.session.resource.return_value = MagicMock()
    
    def get_boto3_session(self):
        return self.session