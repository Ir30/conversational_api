import json
import time

import redis
import requests

from src.auth.aws import AWSClass
from src.config import config


class RedisHelper:
    def __init__(self):
        base64_auth_key = AWSClass().get_base64_auth()
        headers = {
            "X-Vault-Auth": base64_auth_key,
            "X-VA-ApplicationId": config.app_id
        }
        kv_auth = VaultAPI().get_kv(headers, config.redis_vault_path).json().get('data').get('data').get(
            'credential').get('auth')
        self.redis_client = redis.Redis(
            host=config.redis_host,
            port=config.redis_port,
            password=kv_auth,
            ssl=True,
            decode_responses=True,
            socket_connect_timeout=0.1,
            socket_timeout=2
        )

    def get_client(self):
        return self.redis_client

    def name_conversation(self, user_id, conversation_id, name):
        return self.redis_client.set(f'{user_id}:{conversation_id}:name', name)

    def add_conversation(self, user_id, conversation_id, user_msg, summary, bot_msg, metadata, ts=None):
        # Add conversation id to user set, create user if not existing
        ts = ts if ts else time.time()
        self.redis_client.zadd(f'{user_id}:active', {conversation_id: ts})
        # Create conversation id list with chat history object
        data = {
            'userMsg': user_msg,
            'summary': summary,
            'botMsg': bot_msg,
            'source': metadata,
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(ts)),
            'rating': 0,
            'comment': ''
        }
        res = self.redis_client.rpushx(f'{user_id}:{conversation_id}', json.dumps(data))
        if not res:
            res = self.redis_client.rpush(f'{user_id}:{conversation_id}', json.dumps(data))
            self.name_conversation(user_id, conversation_id, user_msg)
        return res

    def del_conversation(self, user_id, conversation_id):
        # Soft delete conversation chat history object
        self.redis_client.zrem(f'{user_id}:active', conversation_id)
        self.redis_client.zadd(f'{user_id}:inactive', {conversation_id: time.time()})

        return self.redis_client.rename(f'{user_id}:{conversation_id}', f'{user_id}:{conversation_id}:deleted')
    
    def get_conversation_name(self, user_id, conversation_id):
        return self.redis_client.get(f'{user_id}:{conversation_id}:name')

    def get_conversation(self, user_id, conversation_id):
        # Get conversation chat history object
        return self.redis_client.lrange(f'{user_id}:{conversation_id}', 0, -1)

    def get_user_conversations(self, user_id, with_scores=True):
        conversation_ids = self.redis_client.zrange(f'{user_id}:active', 0, -1, withscores=with_scores)

        conversations = []

        for conversation_id, _ in conversation_ids:
            conversation_data = self.get_conversation(user_id, conversation_id)

            conversation_entries = [conversation for conversation in conversation_data]

            conversations.append({
                'conversation_id': conversation_id,
                'message': conversation_entries
            })

        return conversations

    def get_deleted_conversation(self, user_id, conversation_id):
        # Get deleted conversation chat history object
        return self.redis_client.lrange(f'{user_id}:{conversation_id}:deleted', 0, -1)
    
    def get_disabled_conversation(self, user_id, conversation_id):
        # Get disabled conversation chat history object
        return self.redis_client.lrange(f'{user_id}:{conversation_id}:disabled', 0, -1)
   
    def disable_conversation(self, user_id, conversation_id):
        # Disable conversation chat history object
        return self.redis_client.rename(f'{user_id}:{conversation_id}', f'{user_id}:{conversation_id}:disabled')
   
    def get_conversation_recent(self, user_id, conversation_id):
        # Get conversation chat history object
        return self.redis_client.lrange(f'{user_id}:{conversation_id}', -3, -1)
    
    def rate_msg(self, user_id, conversation_id, msg_index, rating=0, comment=""):
        # Update rating for conversation chat history object
        #if self.redis_client.exists(f'{user_id}:{conversation_id}:disabled'):
        #    conversation_id += ':disabled'
        msg = json.loads(self.redis_client.lindex(f'{user_id}:{conversation_id}', msg_index))
        msg['rating'] = rating
        msg['comment'] = comment or msg['comment']
        return self.redis_client.lset(f'{user_id}:{conversation_id}', msg_index, json.dumps(msg))
    
    def _flush(self):
        return self.redis_client.flushdb()


class VaultAPI:
    def __init__(self) -> None:
        self.vault_url = config.vault_url

    def get_kv(self, headers, path=None):
        url = self.vault_url
        if path:
            url = f'{self.vault_url}/keyvalue?path={path}'
        response = requests.get(
            url,
            headers=headers
        )
        return response
    

if __name__ == "__main__":
    redis = RedisHelper()
    redis_client = redis.get_client()

    for user_key in redis_client.scan_iter("test_user:active*"):
        print(user_key)