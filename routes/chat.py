from fastapi import APIRouter
from models.chat import ChatModel
from src.utils.response_handler import ResponseHandler
import traceback
import uuid
from src.services.model import Chat
from src.utils import helper
from src.config import config
import logging
from src.db.redisHelper import RedisHelper

logger = logging.getLogger(__name__)
router = APIRouter()
redis_helper = RedisHelper()

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post('/chat')
async def chat_endpoint(request: ChatModel):
    try:
        conversation_id = request.conversation_id or str(uuid.uuid4())
        user_id = request.user_id or 'test_user'
        logger.info(f"User ID: {user_id}, Conversation ID: {conversation_id}")
        chat = Chat(user_id, conversation_id)
        question = helper.input_sanitize(request.user_prompt)
        print(question)
        logger.info(f"User Prompt: {question}")
        res, docs = await chat.converse(question, verbose=True)
        logger.info(f"Response: {res}\nDocuments: {docs}")
        # logger.info(f"Response: {res}")
        return {'status': 'Response Generated','conversation_id': conversation_id, 'response': res, 'docs': docs}

    except Exception as e:
        logger.info(f"Error in chat endpoint: {e}")
        traceback.print_exc(e)
        return ResponseHandler.create_internal_server_error_response(e)

