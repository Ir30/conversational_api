from typing import Optional
from pydantic import BaseModel

class ChatModel(BaseModel):
    user_prompt : str
    user_id : Optional[str] = "test_user"
    conversation_id : Optional[str] = None
    chat_type: str = "cto"