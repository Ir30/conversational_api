from fastapi import APIRouter
from models.chat import ChatModel
from src.utils.response_handler import ResponseHandler
import traceback
import uuid
from src.services.model import Chat
from src.utils import helper

router = APIRouter()

@router.post('/chat')
async def chat_endpoint(request: ChatModel):
    try:
        conversation_id = request.conversation_id or str(uuid.uuid4())
        user_id = request.user_id or 'test_user'
        chat = Chat(user_id, conversation_id)
        question = helper.input_sanitize(request.user_prompt)
        print(question)
        res = await chat.converse(question, 'v1')
        body = {
            "conversationId": conversation_id,
            "answer": res.get('answer'),
            "metadata": res.get('metadata')
        }

        if res['status_code'] == 400:
            print("400 Bad Request")
            return ResponseHandler.create_invalid_response(body)
        if res['status_code'] == 500:
            print("500 Internal Server Error")
            return ResponseHandler.create_internal_server_error_response(body)
        return ResponseHandler.create_valid_response_with_body(body)
    except Exception as e:
        traceback.print_exc()
        return ResponseHandler.create_invalid_response(e)
