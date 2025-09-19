from typing import Optional
from pydantic import BaseModel

class ConversationModel(BaseModel):
    user_id: str
    conversation_id: str
    chat_type: str 

class GetConversationModel(ConversationModel):
    conversation_id: Optional[str] = None
    chat_type: str 

class RateMessageRequest(BaseModel):
    user_id: str
    conversation_id: str
    msg_index: int
    rating: Optional[int] = 0
    comment: Optional[str] = ''

class NameConversationRequest(BaseModel):
    user_id: str
    conversation_id: str
    name: str

class DeleteConversationRequest(BaseModel):
    user_id: str
    conversation_id: Optional[str] = ''
    chat_type: str 