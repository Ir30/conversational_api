import requests
import logging
import time
from src.auth.vaultapi import VaultApi
from src.db.redisHelper import RedisHelper
import src.config.config as config

logger = logging.getLogger(__name__)

class GenerateToken:
    def __init__(self):
        self.token_url = config.eval_token_url
        self.redis = RedisHelper()
    
    def generate_access_token(self, app_id, vault_path):
        """Generate a new access token from the OAuth2 endpoint using credentials from Vault."""
        response = None
        try:
            logger.info(f"[TOKEN] Fetching credentials from Vault path: {vault_path}")
            vault_response = VaultApi().get_kv(vault_path)
            
            if vault_response.status_code != 200:
                raise Exception(f"Vault response status: {vault_response.status_code}, Response: {vault_response.text}")
            
            vault_data = vault_response.json()
            logger.info(f"[TOKEN] Vault response received")
            
            # Extract credentials from Vault response
            credentials = vault_data.get('data', {}).get('data', {}).get('Credentials', {})
            
            client_id = credentials.get('Username')
            client_secret = credentials.get('Password')
            
            if not client_id or not client_secret:
                raise ValueError(f"Missing credentials in Vault response. Got: {list(credentials.keys())}")
            
            headers = {
                "Content-Type": "application/x-www-form-urlencoded"
            }
            
            logger.info(f"[TOKEN] Requesting token from {self.token_url}")
            response = requests.post(
                self.token_url,
                headers=headers,
                data={
                    "grant_type": "client_credentials",
                    "client_id": client_id,
                    "client_secret": client_secret
                },
                timeout=30
            )
            
            logger.info(f"[TOKEN] Token response status: {response.status_code}")
            
            if response.status_code != 200:
                raise Exception(f"Token endpoint returned {response.status_code}: {response.text}")
            
            response.raise_for_status()
            token_data = response.json()
            access_token = token_data.get("access_token")
            
            if not access_token:
                raise ValueError(f"Access token not found in response: {token_data}")
            
            # Cache the token in Redis with TTL
            self.redis.get_client().setex(
                f"token:{app_id}",
                config.token_expiry - 5,  # Set TTL 5 seconds before actual expiry for safety
                access_token
            )
            logger.info(f"[TOKEN] Access token cached successfully with {config.token_expiry}s TTL")
            return access_token
            
        except requests.exceptions.RequestException as e:
            error_text = response.text if response else "No response"
            logger.error(f"[TOKEN] Failed to get access token: {e}, Response: {error_text}")
            raise
        except Exception as e:
            logger.error(f"[TOKEN] Error generating access token: {str(e)}", exc_info=True)
            raise

    def get_app_access_token(self, app_id, vault_path):
        """Retrieve access token from Redis cache or fetch a new one if expired/not found."""
        try:
            # Check if token exists in Redis cache
            cached_token = self.redis.get_client().get(f"token:{app_id}")
            if cached_token:
                logger.info(f"[TOKEN] Using cached token for {app_id}")
                return cached_token
            
            logger.info(f"[TOKEN] No cached token found for {app_id}, generating new token")
            return self.generate_access_token(app_id, vault_path)
            
        except Exception as e:
            logger.error(f"[TOKEN] Error retrieving app access token: {str(e)}", exc_info=True)
            raise
