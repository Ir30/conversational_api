import traceback
from src.db.redisHelper import RedisHelper
from fastapi import APIRouter
from models.users import GetConversationModel
from models.users import RateMessageRequest
from models.users import DeleteConversationRequest
from src.utils.response_handler import ResponseHandler
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/getConversations")
async def get_conversations(request: GetConversationModel):
    try:
        redis = RedisHelper()
        if request.conversation_id:
            conversation = redis.get_user_conversations(request.user_id, [request.conversation_id])
            if not conversation:
                return ResponseHandler.create_valid_response_with_body("Conversation not found")
            body = {"conversations": conversation}
        else:
            conversations = redis.get_user_conversations(request.user_id)
            if not conversations:
                return ResponseHandler.create_valid_response_with_body("No conversations found")
            body = {"conversations": conversations}
        return ResponseHandler.create_valid_response_with_body(body)
    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Exception occurred: {tb}")
        return ResponseHandler.create_invalid_response(str(e))
    
@router.post("/rateMsg")
async def rate_message(request: RateMessageRequest):
    try:
        user_id = request.user_id
        conversation_id = request.conversation_id
        msg_index = request.msg_index
        rating = request.rating
        comment = request.comment

        redis_helper = RedisHelper()
        redis_helper.rate_msg(user_id, conversation_id, msg_index, rating, comment)

        return ResponseHandler.create_valid_response_with_body({"message": "Rating updated successfully"})
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"Error in /rateMsg: {str(e)}")
        return ResponseHandler.create_invalid_response({"message": str(e)})
    
@router.delete("/conversation")
async def delete_conversation(request: DeleteConversationRequest):
    try:
        user_id = request.user_id
        conversation_id = request.conversation_id
        redis = RedisHelper()
        if conversation_id == 'all':
            redis.del_all_conversations(user_id)
        else:
            redis.del_conversation(user_id, conversation_id)
        return ResponseHandler.create_valid_response()
    except Exception as e:
        traceback.print_exc()
        return ResponseHandler.create_invalid_response(str(e))
    
