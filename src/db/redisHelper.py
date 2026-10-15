import json
import time
import os
import redis
from src.auth.aws import AWSClass
from src.auth.vaultapi import VaultApi
import src.config.config as config


class RedisHelper:
    def __init__(self, aws_class=AWSClass()):
        # Allow local dry-runs by providing REDIS_PASSWORD env var to bypass Vault
        kv_auth = None
        env_pw = os.environ.get('REDIS_PASSWORD') or config.env_variable.get('REDIS_PASSWORD')
        if env_pw:
            kv_auth = env_pw
        else:
            response = VaultApi(aws_class).get_kv(config.env_variable.get('REDIS_VAULT_PATH'))
            try:
                data = response.json()
            except Exception as e:
                print("Vault raw response:", getattr(response, 'text', str(response)))
                raise Exception(f"Failed to parse Vault response as JSON: {e}\nRaw response: {getattr(response, 'text', str(response))}")
            kv_auth = (
                data.get('data', {})
                .get('data', {})
                .get('credential', {})
                .get('auth')
            )
        self.redis_client = redis.Redis(
            host=config.env_variable.get('REDIS:HOST'),
            port=int(config.env_variable.get('REDIS:PORT')),
            password=kv_auth,
            ssl=True,
            decode_responses=True,
            socket_connect_timeout=0.1,
            socket_timeout=2
        )

    def get_client(self):
        return self.redis_client

    def add_conversation(self, user_id, conversation_id, user_msg, bot_msg, chat_type, knowledge_base=None, ts=None):
        ts = ts if ts else time.time()
        data = {
            'userMsg': user_msg,
            'botMsg': bot_msg,
        }
        # Include knowledge_base if provided - right after botMsg
        if knowledge_base:
            data['knowledge_base'] = knowledge_base
        # Add metadata fields after knowledge_base
        data.update({
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(ts)),
            'rating': 0,
            'comment': ''
        })
        conv_key = f'{user_id}:{chat_type}:{conversation_id}'
        active_key = f'{user_id}:{chat_type}:active'
        self.redis_client.rpush(conv_key, json.dumps(data))
        self.redis_client.zadd(active_key, {conversation_id: ts})
        name_key = f'{user_id}:{conversation_id}:name'
        if not self.redis_client.exists(name_key):
             default_name = user_msg[:100]
             self.redis_client.set(name_key, default_name)

    def get_conversation(self, user_id, conversation_id, chat_type):
        conv_key = f'{user_id}:{chat_type}:{conversation_id}'
        messages = self.redis_client.lrange(conv_key, 0, -1)
        return [json.loads(msg) for msg in messages]

    def get_conversation_name(self, user_id, conversation_id):
        return self.redis_client.get(f'{user_id}:{conversation_id}:name')

    def name_conversation(self, user_id, conversation_id, name):
        return self.redis_client.set(f'{user_id}:{conversation_id}:name', name)

    def get_user_conversations(self, user_id, chat_type, conversation_ids=None):
        active_key = f'{user_id}:{chat_type}:active'
        if not conversation_ids:
            conversation_ids = self.redis_client.zrange(active_key, 0, -1)
        conversations = []
        for conversation_id in conversation_ids:
            conversation_data = self.get_conversation(user_id, conversation_id, chat_type)
            conversation_name = self.get_conversation_name(user_id, conversation_id)
            conversations.append({
                'conversation_id': conversation_id,
                'name': conversation_name,
                'content': conversation_data
            })
        return conversations

    def rate_msg(self, user_id, conversation_id,chat_type, msg_index, rating=0, comment=""):
        redis_key = f"{user_id}:{chat_type}:{conversation_id}"
        msg_str = self.redis_client.lindex(redis_key, msg_index)
        if msg_str is None:
            raise ValueError(f"Message at index {msg_index} not found in conversation {redis_key}.")
        msg = json.loads(msg_str)
        msg['rating'] = rating
        msg['comment'] = comment or msg.get('comment', "")
        return self.redis_client.lset(redis_key, msg_index, json.dumps(msg))

    def del_conversation(self, user_id, conversation_id, chat_type):
        active_key = f'{user_id}:{chat_type}:active'
        inactive_key = f'{user_id}:{chat_type}:inactive'
        conv_key = f'{user_id}:{chat_type}:{conversation_id}'
        deleted_key = f'{conv_key}:deleted'
        self.redis_client.zrem(active_key, conversation_id)
        self.redis_client.zadd(inactive_key, {conversation_id: time.time()})
        return self.redis_client.rename(conv_key, deleted_key)

    def del_all_conversations(self, user_id, chat_type):
        conversations = self.get_user_conversations(user_id, chat_type)
        for conversation in conversations:
            conversation_id = conversation['conversation_id']
            self.del_conversation(user_id, conversation_id, chat_type)
        return conversations

    def get_deleted_conversation(self, user_id, conversation_id, chat_type):
        messages = self.redis_client.lrange(f'{user_id}:{chat_type}:{conversation_id}:deleted', 0, -1)
        return [json.loads(msg) for msg in messages]

    def get_conversation_recent(self, user_id, conversation_id, chat_type, n=5):
        messages = self.redis_client.lrange(f'{user_id}:{chat_type}:{conversation_id}', -n, -1)
        return [json.loads(msg) for msg in messages]
    
    def get_disabled_conversation(self, user_id, conversation_id, chat_type):
        # Get disabled conversation chat history object
        return self.redis_client.lrange(f'{user_id}:{chat_type}:{conversation_id}:disabled', 0, -1)
    
    def disable_conversation(self, user_id, conversation_id, chat_type):
        # Disable conversation chat history object
        return self.redis_client.rename(f'{user_id}:{chat_type}:{conversation_id}', f'{user_id}:{chat_type}:{conversation_id}:disabled')

    def _flush(self):
        return self.redis_client.flushdb()
    
    def add_memory_entry(self, entity_id, question, answer, max_len=50, ts=None):
        """Append a Q/A entry for `entity_id` and trim the list to `max_len`.
        entity_id: identifier for the document or conversation (string). Example: "bucket/key/path"
        question: question text
        answer: answer text
        max_len: maximum number of entries to keep
        """
        ts = ts if ts else time.time()
        data = {
            'question': question,
            'answer': answer,
            'time': time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(ts))
        }
        mem_key = f'{entity_id}:memory'
        # push to the right (oldest at left, newest at right)
        self.redis_client.rpush(mem_key, json.dumps(data))
        # trim to keep only the last max_len items
        try:
            # keep last `max_len` elements
            self.redis_client.ltrim(mem_key, -int(max_len), -1)
        except Exception:
            # If trimming fails, ignore — it's not fatal
            pass
    def get_memory_recent(self, entity_id, n=3):
        """Return the most recent `n` memory entries for `entity_id` as list of dicts.
        If there are fewer than `n` entries the full list is returned.
        """
        mem_key = f'{entity_id}:memory'
        messages = self.redis_client.lrange(mem_key, -int(n), -1)
        try:
            return [json.loads(msg) for msg in messages]
        except Exception:
        # If any message cannot be parsed, return raw strings as a fallback
            return messages
    def clear_memory(self, entity_id):
        mem_key = f'{entity_id}:memory'
        return self.redis_client.delete(mem_key)

if __name__ == "__main__":
    redis = RedisHelper()
    redis_client = redis.get_client()
    for user_key in redis_client.scan_iter("test_user:*:active*"):
        print(user_key)