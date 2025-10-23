import boto3
from requests_aws4auth import AWS4Auth
from botocore.config import Config
from src.config import config
import base64


class AWSClass:
    def __init__(self):
        print(config.region)
        self.region = config.region
        self.session = boto3.session.Session(region_name=self.region)
        # below line needs to be uncommented if testing the code in local environment 
        # self.session = boto3.session.Session(region_name=self.region, profile_name='isonp')
        #self.session = boto3.session.Session(region_name=self.region)
        self.config = Config(
            connect_timeout=300,
            read_timeout=300,
            retries=dict(
                max_attempts=10
            )
        )
    def get_credentials(self):
        credentials = self.session.get_credentials()
        return credentials

    def get_bedrock_client(self):
        bedrock_client = self.session.client(service_name="bedrock-runtime", endpoint_url=config.bedrock_url_endpoint,
                                             region_name=self.region, config=self.config)
        return bedrock_client

    def get_s3_client(self):
        s3 = self.session.client('s3', verify=False, config=self.config)
        return s3

    def get_s3_resource(self):
        s3 = self.session.resource('s3', verify=False, config=self.config)
        return s3

    def get_awsauth(self, service):
        credentials = self.get_credentials()
        awsauth = AWS4Auth(credentials.access_key, credentials.secret_key,
                           self.region, service, session_token=credentials.token)
        return awsauth

    def get_base64_auth(self):
        credentials = self.get_credentials()
        auth_key = f"{credentials.access_key}:{credentials.secret_key}:{credentials.token}"
        auth_key_bytes = auth_key.encode("ascii")
        base64_bytes = base64.b64encode(auth_key_bytes)
        base64_auth_key = base64_bytes.decode("ascii")
        return base64_auth_key