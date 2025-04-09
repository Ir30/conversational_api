from opensearchpy import OpenSearch, RequestsHttpConnection

from src.auth.aws import AWSClass
import src.config.config as config

class OpenSearchHelper:
    def __init__(self, embedding_function=None, index_name=config.index_name):
        self.embedding_function = embedding_function
        self.index_name = index_name
        self.opensearch_url = config.os_host
        self.awsauth = AWSClass().get_awsauth(config.service)

    def os_client(self):
        os_client = OpenSearch(
            hosts=[{'host': self.opensearch_url.replace("https://", ""), 'port': 443}],
            http_auth=self.awsauth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection
        )
        return os_client
