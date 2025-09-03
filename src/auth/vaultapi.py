import requests
import src.config.config as config
from src.auth.aws import AWSClass
import logging
logger = logging.getLogger(__name__)

class VaultApi:
    def __init__(self, aws_class = AWSClass()) -> None:
        base64_auth_key = aws_class.get_base64_auth()
        self.headers = {
            "X-Vault-Auth": base64_auth_key,
            "X-VA-ApplicationId": config.app_id
        }
        
        logger.info(f"Base64 Auth Key: {base64_auth_key}")
        logger.info(f"App ID: {config.app_id}")
        self.vault_url = config.vault_url
    def get_kv(self, path=None):
        url = self.vault_url
        if path:
            url = f'{self.vault_url}/keyvalue?path={path}'
        resp = requests.get(
            url,
            headers=self.headers
        )
        return resp
