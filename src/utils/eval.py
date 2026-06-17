import json
import requests
import ast
import os
import traceback
import logging
from statistics import mean

import src.config.config as config
from src.auth.token_generator import GenerateToken

logger = logging.getLogger(__name__)


def _serialize_contexts(ret_contexts, max_total_length=5000):
    """
    Convert retrieved context documents to a Python list string representation.
    The evaluator API expects retrieval_context as a STRING representation of a Python list,
    which it will parse using ast.literal_eval().
    
    Limits total context size to prevent 413 "Request Entity Too Large" errors.
    
    Args:
        ret_contexts: List of Document objects or strings
        max_total_length: Maximum total character length for all contexts (default: 5000)
        
    Returns:
        str: String representation of a list (e.g., "['context1', 'context2']")
    """
    if not ret_contexts:
        return "[]"
    
    contexts = []
    total_length = 0
    
    for context in ret_contexts:
        # Handle LangChain Document objects
        if hasattr(context, 'page_content'):
            text = context.page_content
        # Handle dict objects with page_content key
        elif isinstance(context, dict) and 'page_content' in context:
            text = context['page_content']
        # Handle string objects
        elif isinstance(context, str):
            text = context
        else:
            # Fallback: convert to string
            text = str(context)
        
        # Stop adding contexts if we've exceeded the limit
        if total_length + len(text) > max_total_length:
            logger.warning(f"[EVAL] Context size limit ({max_total_length}) reached. Truncating remaining contexts. "
                          f"Current size: {total_length} chars, next context: {len(text)} chars")
            break
        
        contexts.append(text)
        total_length += len(text)
    
    # Return as string representation of Python list
    # This allows ast.literal_eval() to parse it on the backend
    result = str(contexts)
    logger.debug(f"[EVAL] Serialized contexts: {len(contexts)} documents, {len(result)} chars total")
    return result


# def extract_knowledge_base_sources(retriver_response):
#     """
#     Extract unique source document names from retrieved context documents.
    
#     Args:
#         retriver_response: List of LangChain Document objects from OpenSearch
        
#     Returns:
#         list: Unique list of source document names, or empty list if none found
#     """
#     try:
#         if not retriver_response:
#             return []
        
#         sources = set()
        
#         for doc in retriver_response:
#             # Handle LangChain Document objects
#             if hasattr(doc, 'metadata') and isinstance(doc.metadata, dict):
#                 # Check for 'source' field in metadata (common in LangChain)
#                 source = doc.metadata.get('source')
#                 if source:
#                     sources.add(source)
                
#                 # Also check for 'file_name' or 'document_name' if source not found
#                 if not source:
#                     source = doc.metadata.get('file_name') or doc.metadata.get('document_name')
#                     if source:
#                         sources.add(source)
        
#         result = sorted(list(sources))
#         logger.debug(f"[EVAL] Extracted knowledge base sources: {result}")
#         return result
        
#     except Exception as e:
#         logger.error(f"[EVAL] Error extracting knowledge base sources: {e}")
#         return []

def eval_context_relevancy(query, ret_contexts):
    """
    Evaluate the relevancy of retrieved contexts to the query.
    
    Args:
        query (str): The user's query
        ret_contexts (list): List of retrieved context documents
        
    Returns:
        float: Context relevancy score (0-1), or None if evaluation fails
    """
    try:
        logger.info(f"[EVAL] Starting context relevancy evaluation")
        
        # Properly serialize contexts using helper function
        serialized_contexts = _serialize_contexts(ret_contexts)
        
        req_obj = {
            "query": query,
            "retrieval_context": serialized_contexts
        }
        
        # Generate access token
        generate_token = GenerateToken()
        access_token = generate_token.get_app_access_token(
            config.eval_app_id,
            config.eval_vault_path
        )
        logger.info(f"[EVAL] Token obtained successfully for context relevancy evaluation")
        
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json"
        }
        
        # Call evaluator API endpoint
        url = f"{config.eval_token_url.replace('/token/v1', '')}{config.eval_api_path}/eval_context"
        logger.info(f"[EVAL] Calling evaluator API: {url}")
        
        response = requests.post(
            url,
            headers=headers,
            json=req_obj,
            verify=os.environ.get("SSL_CERT_FILE", False),
            timeout=30
        )
        
        if response.status_code != 200:
            logger.error(f"[EVAL] Evaluator API returned {response.status_code}: {response.text}")
            return None
        
        logger.info(f"[EVAL] Evaluator API response: {response.text}")
        result = ast.literal_eval(response.text)
        
        metric_values = result.get("context_relevancy", {}).get("score")
        logger.info(f"[EVAL] Context relevancy score: {metric_values}")
        
        return metric_values
        
    except Exception as e:
        logger.error(f"[EVAL] ERROR in eval_context_relevancy: {str(e)}", exc_info=True)
        traceback.print_exc()
        logger.error(f"[EVAL] Returning None due to exception in context relevancy")
        return None


def eval_faithful_answer(query, ret_contexts, response):
    """
    Evaluate the faithfulness and relevancy of the LLM response.
    
    Args:
        query (str): The user's query
        ret_contexts (list): List of retrieved context documents
        response (str): The LLM-generated response
        
    Returns:
        tuple: (answer_relevancy_score, faithfulness_score), or (None, None) if evaluation fails
    """
    try:
        logger.info(f"[EVAL] Starting faithful answer evaluation")
        
        # Properly serialize contexts using helper function
        serialized_contexts = _serialize_contexts(ret_contexts)
        
        req_obj = {
            "query": query,
            "retrieval_context": serialized_contexts,
            "llm_output": response
        }
        
        # Log payload size for debugging
        payload_size = len(json.dumps(req_obj))
        logger.info(f"[EVAL] Payload size: {payload_size} bytes")
        
        # Generate access token
        generate_token = GenerateToken()
        access_token = generate_token.get_app_access_token(
            config.eval_app_id,
            config.eval_vault_path
        )
        logger.info(f"[EVAL] Token obtained successfully for faithful answer evaluation")
        
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json"
        }
        
        # Call evaluator API endpoint
        url = f"{config.eval_token_url.replace('/token/v1', '')}{config.eval_api_path}/eval_faithful_answer_score"
        logger.info(f"[EVAL] Calling evaluator API: {url}")
        
        response = requests.post(
            url,
            headers=headers,
            json=req_obj,
            verify=os.environ.get("SSL_CERT_FILE", False),
            timeout=30
        )
        
        if response.status_code != 200:
            logger.error(f"[EVAL] Evaluator API returned {response.status_code}: {response.text}")
            return None, None
        
        logger.info(f"[EVAL] Evaluator API response: {response.text}")
        result = ast.literal_eval(response.text)
        
        answer_relevancy_score = result.get("answer_relevancy", {}).get("score")
        faithfulness_score = result.get("faithfulness", {}).get("score")
        
        logger.info(f"[EVAL] Answer relevancy score: {answer_relevancy_score}, Faithfulness score: {faithfulness_score}")
        
        return answer_relevancy_score, faithfulness_score
        
    except Exception as e:
        logger.error(f"[EVAL] ERROR in eval_faithful_answer: {str(e)}", exc_info=True)
        traceback.print_exc()
        logger.error(f"[EVAL] Returning None values due to exception in faithful answer evaluation")
        return None, None


def calculate_confidence_score(answer_relevancy_score, faithfulness_score=None):
    """
    Calculate confidence score based on answer relevancy and faithfulness.
    
    Args:
        answer_relevancy_score: Score from evaluator API (0-10 scale)
        faithfulness_score: List of individual faithfulness scores (0-10 each), or None
        
    Returns:
        int: Confidence score (0-100), or 0 if evaluation failed
    """
    try:
        if answer_relevancy_score is None:
            logger.warning("[EVAL] answer_relevancy_score is None, returning confidence_score: 0")
            return 0
        
        # Handle list of scores - take the first element if list
        if isinstance(answer_relevancy_score, (list, tuple)):
            if len(answer_relevancy_score) == 0:
                logger.warning("[EVAL] answer_relevancy_score is empty list, returning confidence_score: 0")
                return 0
            answer_relevancy = float(answer_relevancy_score[0])
        else:
            answer_relevancy = float(answer_relevancy_score)
        
        # # Default: if no faithfulness scores, use simple calculation
        # if faithfulness_score is None or not faithfulness_score:
        #     confidence = int(answer_relevancy * 10)
        #     confidence = max(0, min(100, confidence))
        #     logger.info(f"[EVAL] Converted answer_relevancy_score {answer_relevancy} to confidence_score: {confidence} (no faithfulness data)")
        #     return confidence
        
        # Simplified logic: answer relevancy (0-10) weighted with faithfulness average
        if answer_relevancy < 5:
            confidence = 0  # Answer doesn't address question
            logger.info(f"[EVAL] Answer relevancy {answer_relevancy} < 5, confidence_score: 0")
        else:
            # Calculate average faithfulness score
            avg_faith = sum(faithfulness_score) / len(faithfulness_score) if faithfulness_score else 0
            
            # Weight: 70% on relevancy, 30% on faithfulness
            confidence = (answer_relevancy * 0.7 + avg_faith * 0.3) * 10
            logger.debug(f"[EVAL] Faithfulness scores: {faithfulness_score}, avg_faith: {avg_faith:.2f}")
        
        # Ensure it's within bounds
        confidence = max(0, min(100, int(confidence)))
        logger.info(f"[EVAL] Final confidence_score: {confidence} (relevancy: {answer_relevancy})")
        
        # ========== COMMENTED OUT: support_ratio logic ==========
        # else:
        #     # Count how many contexts strongly support (score >= 6)
        #     strong_support = sum(1 for s in faithfulness_score if s >= 6)
        #     support_ratio = strong_support / len(faithfulness_score)
        #     
        #     logger.debug(f"[EVAL] Faithfulness scores: {faithfulness_score}, strong_support: {strong_support}/{len(faithfulness_score)}, ratio: {support_ratio:.2f}")
        #     
        #     # If good answer but weak support, cap at 70
        #     if support_ratio < 0.3:
        #         confidence = int(answer_relevancy * 7)
        #         logger.debug(f"[EVAL] Low support ratio ({support_ratio:.2f}), applying 0.7x multiplier")
        #     elif support_ratio < 0.6:
        #         confidence = int(answer_relevancy * 8.5)
        #         logger.debug(f"[EVAL] Medium support ratio ({support_ratio:.2f}), applying 0.85x multiplier")
        #     else:
        #         confidence = int(answer_relevancy * 10)
        #         logger.debug(f"[EVAL] High support ratio ({support_ratio:.2f}), applying 1.0x multiplier")
        # ====================================================================
        
        return confidence
        
    except Exception as e:
        logger.error(f"[EVAL] Error calculating confidence score: {e}")
        return 0
    
def determine_reason(confidence_score, answer, answer_relevancy_score=None, 
                    faithfulness_score=None, eval_failed=False, retriver_response=None,
                    hallucination_support_threshold=0.2,
                    weak_answer_relevancy_threshold=5):
    """
    Determine reason field based on confidence score and answer quality.

    Args:
        confidence_score: Final confidence (0-100)
        answer: Generated answer text
        answer_relevancy_score: How well answer addresses question (0-10)
        faithfulness_score: List of context support scores (0-10 each)
        eval_failed: Whether convo API failed to generate answer
        retriver_response: Retrieved documents (to check if KB empty)
        hallucination_support_threshold: Support ratio below which to flag hallucination (default: 0.2 = 20%)
        weak_answer_relevancy_threshold: Relevancy score below which answer is weak (default: 5 = 50%)
        
    Returns: str or None
        - None if confidence >= 80 (high confidence, no reason needed)
        - "Low Confidence" if 50 <= confidence < 80
        - Specific reason if confidence < 50 (API Break, KB Not Found, Wrong Answer, Hallucination)
    """
    try:
        # TIER 1: High confidence (>= 80) → no reason field
        if confidence_score >= 80:
            logger.info(f"[EVAL] High confidence score {confidence_score} >= 80, no reason needed")
            return None
        
        # TIER 2: Low confidence (50-80) → always "Low Confidence"
        if 50 <= confidence_score < 80:
            logger.info(f"[EVAL] Reason: Low Confidence (confidence {confidence_score} in 50-80 range)")
            return "Low Confidence"
        
        # TIER 3: Very low confidence (< 50) → determine specific reason
        if confidence_score < 50:
            # Check API Break first: answer was not generated by convo API
            if not answer or answer.startswith("Error"):
                logger.info("[EVAL] Reason: API Break (answer generation failed)")
                return "API Break"
            
            # Check KB availability
            if not retriver_response or len(retriver_response) == 0:
                logger.info("[EVAL] Reason: KB Not Found (no retrieved documents)")
                return "KB Not Found"
            
            # Check answer relevancy: does it address the question?
            if answer_relevancy_score is not None and answer_relevancy_score < weak_answer_relevancy_threshold:
                logger.info(f"[EVAL] Reason: Wrong Answer (poor relevancy {answer_relevancy_score} < {weak_answer_relevancy_threshold})")
                return "Wrong Answer"
            
            # Check for hallucination: good relevancy but poor KB support
            if (answer_relevancy_score is not None and answer_relevancy_score >= 6 and 
                faithfulness_score and len(faithfulness_score) > 0):
                strong_support = sum(1 for s in faithfulness_score if s >= 6)
                support_ratio = strong_support / len(faithfulness_score)
                if support_ratio < hallucination_support_threshold:
                    logger.info(f"[EVAL] Reason: Hallucination (high relevancy {answer_relevancy_score} but low support ratio {support_ratio:.2f})")
                    return "Hallucination"
        
        return None
        
    except Exception as e:
        logger.error(f"[EVAL] Error determining reason: {e}", exc_info=True)
        return None


# def extract_knowledge_base(retriver_response, index_name="general", submission_id=None):
#     """
#     Extract knowledge base identifier from retrieved documents.
    
#     Args:
#         retriver_response: List of retrieved Document objects
#         index_name: The OpenSearch index name where docs were retrieved from
#         submission_id: Optional submission ID to get actual document name from context
        
#     Returns:
#         str: Knowledge base identifier in format "index_name: [source1, source2, ...]"
#     """
#     try:
#         sources = []
        
#         # Try to extract source from retrieved documents metadata
#         if retriver_response and len(retriver_response) > 0:
#             for doc in retriver_response:
#                 if hasattr(doc, 'metadata') and isinstance(doc.metadata, dict):
#                     # Look for source or document identifier in metadata
#                     source = None
                    
#                     # Priority: 'document_name', 'source', then 'document', then 'file', then 'name'
#                     if 'document_name' in doc.metadata and doc.metadata['document_name']:
#                         source = doc.metadata['document_name']
#                     elif 'source' in doc.metadata and doc.metadata['source']:
#                         source = doc.metadata['source']
#                     elif 'document' in doc.metadata and doc.metadata['document']:
#                         source = doc.metadata['document']
#                     elif 'file' in doc.metadata and doc.metadata['file']:
#                         source = doc.metadata['file']
#                     elif 'name' in doc.metadata and doc.metadata['name']:
#                         source = doc.metadata['name']
                    
#                     if source and source not in sources:
#                         sources.append(source)
        
#         # Build knowledge base string
#         if sources:
#             source_str = ", ".join(sources[:3])  # Limit to 3 sources for brevity
#             kb = f"{index_name}: [{source_str}]"
#         else:
#             kb = index_name if index_name else "general"
        
#         logger.info(f"[EVAL] Knowledge base extracted: {kb}")
#         return kb
        
#     except Exception as e:
#         logger.error(f"[EVAL] Error extracting knowledge base: {e}")
#         return "general"
