from fastapi import APIRouter
from llmops_observability import TraceManager, track_function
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


@router.post('/chat')
@track_function()
async def chat_endpoint(request: ChatModel):
    try:
        conversation_id = request.conversation_id or str(uuid.uuid4())
        user_id = request.user_id or 'test_user'
        TraceManager.update(
        trace_name="CTO_Chat",
        user_id=user_id ,
        session_id=conversation_id
    )
        logger.info(f"User ID: {user_id}, Conversation ID: {conversation_id}")
        chat = Chat(user_id, conversation_id, request.chat_type)  
        question = helper.input_sanitize(request.user_prompt)
        logger.info(f"User Prompt: {question}")
        res  = await chat.converse(question, verbose=True)
        body = {
            "conversation_id": conversation_id,
            "question": question,
            "answer": res.get('answer'),
        }
        
        # Include knowledge_base if available
        if 'knowledge_base' in res and res['knowledge_base']:
            body['knowledge_base'] = res['knowledge_base']
        
        if res['status_code'] == 400:
            logger.info("400 Bad Request")
            return ResponseHandler.create_invalid_response(body)
        if res['status_code'] == 500:
            logger.info("500 Internal Server Error")
            return ResponseHandler.create_internal_server_error_response(body)
        return ResponseHandler.create_valid_response_with_body(body)        

    except Exception as e:
        logger.info(f"Error in chat endpoint: {e}")
        traceback.print_exc(e)
        return ResponseHandler.create_internal_server_error_response(e)

