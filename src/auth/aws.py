import boto3
from requests_aws4auth import AWS4Auth
from botocore.config import Config
import src.config.config as config
import base64


class AWSClass:
    def __init__(self):
        self.region = config.region
        self.session = boto3.session.Session(region_name=self.region)

    def get_credentials(self):
        credentials = self.session.get_credentials()
        return credentials
    
    def get_awsauth(self, service):
        credentials = self.get_credentials()
        awsauth = AWS4Auth(credentials.access_key, credentials.secret_key,
                           self.region, service, session_token=credentials.token)
        return awsauth

