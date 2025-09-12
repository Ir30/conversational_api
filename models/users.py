from typing import Optional
from pydantic import BaseModel

class ConversationModel(BaseModel):
    user_id: str
    conversation_id: str

class GetConversationModel(ConversationModel):
    conversation_id: Optional[str] = None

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