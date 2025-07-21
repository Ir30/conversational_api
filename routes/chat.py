from fastapi import APIRouter
from models.chat import ChatModel
from src.utils.response_handler import ResponseHandler
import traceback
import uuid
from src.services.model import Chat
from src.utils import helper
from src.config import config

router = APIRouter()

@router.post('/chat')
async def chat_endpoint(request: ChatModel):
    try:
        #print(config.bedrock_sonnet_model_id)
        conversation_id = request.conversation_id or str(uuid.uuid4())
        user_id = request.user_id or 'test_user'
        chat = Chat(user_id, conversation_id)
        question = helper.input_sanitize(request.user_prompt)
        print(question)
        res = await chat.converse(question)
        return {'status': 'Document fetching Sucessful', 'response': res}

    except Exception as e:
        traceback.print_exc(e)

