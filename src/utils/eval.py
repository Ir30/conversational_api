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


def add_faithfulness_to_docs(docs, faithfulness_scores):
    """
    Add faithfulness scores to document metadata.
    
    Args:
        docs: List of documents (modified in place)
        faithfulness_scores: List of faithfulness scores (0-10) from evaluator
    
    Returns:
        List of documents with faithfulness scores added to metadata
    """
    if not docs or not faithfulness_scores:
        return docs
    
    for i, doc in enumerate(docs):
        if i < len(faithfulness_scores):
            doc.metadata['faithfulness'] = faithfulness_scores[i]
        else:
            doc.metadata['faithfulness'] = 0

    return docs


def filter_by_faithfulness(docs, min_faithfulness=6):
    """
    Filter documents by faithfulness score, keeping only high-contributing chunks.
    
    Args:
        docs: List of documents with faithfulness scores in metadata
        min_faithfulness: Minimum faithfulness score threshold (default: 6, "high contribution")
    
    Returns:
        Filtered list of documents, sorted by faithfulness (highest first)
    """
    if not docs:
        return docs
    
    # Filter documents with faithfulness >= threshold
    filtered = [d for d in docs if d.metadata.get('faithfulness', 0) >= min_faithfulness]
    
    # Sort by faithfulness score (highest first)
    filtered.sort(key=lambda d: d.metadata.get('faithfulness', 0), reverse=True)

    return filtered


def sort_by_relevance_score(docs, size=7):
    """
    Sort documents by relevance score with normalization.
    Handles mixed BM25 and Vector results by normalizing per-source.
    Returns a sorted copy without modifying the original list.
    
    Args:
        docs: List of documents from EnsembleRetriever (first `size` are BM25, next `size` are Vector)
        size: Number of documents per retriever (default: 7, from RETRIEVED_DOCUMENT_SIZE config)
    
    Returns:
        Sorted list of documents by normalized relevance score
    """
    if not docs:
        return docs
    
    # Ensure size is an integer (config values may be strings)
    size = int(size)
    
    # Create a copy to avoid modifying the original
    docs_copy = [doc for doc in docs]
    
    # Separate by list position (EnsembleRetriever returns BM25 first, then Vector)
    # First `size` docs are from BM25, next `size` are from Vector
    bm25_docs = docs_copy[:size]
    vector_docs = docs_copy[size:size*2]
    
    # Normalize each group separately
    def normalize_group(group, weight=0.5):
        if not group:
            return []
        scores = [d.metadata.get('_score', 0) for d in group]
        min_s, max_s = min(scores), max(scores)
        
        if max_s == min_s:
            # All scores equal, assign same normalized score
            for doc in group:
                doc.metadata['_normalized_score'] = weight
        else:
            # Min-max normalization to 0-1, then apply weight
            for doc in group:
                orig = doc.metadata.get('_score', 0)
                normalized = (orig - min_s) / (max_s - min_s)
                doc.metadata['_normalized_score'] = normalized * weight
        return group
    
    # Normalize both groups with equal weight (0.5 each)
    normalize_group(bm25_docs, weight=0.5)
    normalize_group(vector_docs, weight=0.5)
    
    # Combine and sort by normalized score (highest first)
    all_docs = bm25_docs + vector_docs
    all_docs.sort(key=lambda d: d.metadata.get('_normalized_score', 0), reverse=True)
    
    logger.info(f"[SORT] Sorted {len(all_docs)} documents by relevance score (BM25: {len(bm25_docs)}, Vector: {len(vector_docs)})")
    
    return all_docs


def _serialize_contexts(ret_contexts, max_total_length=None):
    """
    Serialize retrieval contexts to string format for evaluator API.
    
    The evaluator processes each chunk independently in parallel (via abatch),
    so there's no need to limit total size - each chunk gets its own LLM call.
    
    Args:
        ret_contexts: List of contexts (LangChain Documents, dicts, or strings)
        max_total_length: Legacy parameter, no longer enforced (kept for compatibility)
    
    Returns:
        str: String representation of a list (e.g., "['context1', 'context2']")
    """
    if not ret_contexts:
        return "[]"
    
    contexts = []
    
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
        
        contexts.append(text)
    
    # Return as string representation of Python list
    # This allows ast.literal_eval() to parse it on the backend
    result = str(contexts)
    return result


def eval_context_relevancy(query, ret_contexts):
    """
    Evaluate the relevancy of retrieved contexts to the query.
    
        float: Context relevancy score (0-1), or None if evaluation fails
    """
    try:
        # Properly serialize contexts using helper function
        serialized_contexts = _serialize_contexts(ret_contexts)
        
        req_obj = {
            "query": query,
            "retrieval_context": serialized_contexts
        }
        
        # Environment-based authentication logic
        headers = {"Content-Type": "application/json"}
        
        # For test/accp: generate token and add to headers
        if config.env in ['test', 'accp']:
            generate_token = GenerateToken()
            access_token = generate_token.get_app_access_token(
                config.eval_app_id,
                config.eval_vault_path
            )
            headers["Authorization"] = f"Bearer {access_token}"
        
        # Use the configured EVAL_API_URL and replace endpoint
        url = config.eval_api_url.replace('/eval_reason', '/eval_context')
        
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
        
        result = ast.literal_eval(response.text)
        
        metric_values = result.get("context_relevancy", {}).get("score")
        return metric_values
        
    except Exception as e:
        logger.error(f"[EVAL] ERROR in eval_context_relevancy: {str(e)}", exc_info=True)
        traceback.print_exc()
        return None


def eval_faithful_answer(query, ret_contexts, response):
    """
    Evaluate the faithfulness and relevancy of the LLM response.
    
        tuple: (answer_relevancy_score, faithfulness_score), or (None, None) if evaluation fails
    """
    try:
        # Properly serialize contexts using helper function
        serialized_contexts = _serialize_contexts(ret_contexts)
        
        req_obj = {
            "query": query,
            "retrieval_context": serialized_contexts,
            "llm_output": response
        }
        
        # Environment-based authentication logic
        headers = {"Content-Type": "application/json"}
        
        # For test/accp: generate token and add to headers
        if config.env in ['test', 'accp']:
            generate_token = GenerateToken()
            access_token = generate_token.get_app_access_token(
                config.eval_app_id,
                config.eval_vault_path
            )
            headers["Authorization"] = f"Bearer {access_token}"
        
        # Use the configured EVAL_API_URL and replace endpoint
        url = config.eval_api_url.replace('/eval_reason', '/eval_faithful_answer_score')
        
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
        
        result = ast.literal_eval(response.text)
        
        answer_relevancy_score = result.get("answer_relevancy", {}).get("score")
        faithfulness_score = result.get("faithfulness", {}).get("score")
        
        return answer_relevancy_score, faithfulness_score
        
    except Exception as e:
        logger.error(f"[EVAL] ERROR in eval_faithful_answer: {str(e)}", exc_info=True)
        traceback.print_exc()
        return None, None


def calculate_confidence_score(answer_relevancy_score, faithfulness_score=None):
    """
    Calculate confidence score based on answer relevancy and faithfulness.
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
        
        avg_faith = sum(faithfulness_score) / len(faithfulness_score) if faithfulness_score else 0
        
        # Weight: 70% on relevancy, 30% on faithfulness
        confidence = (answer_relevancy * 0.7 + avg_faith * 0.3) * 10
        confidence = max(0, min(100, int(confidence)))
        logger.info(f"[EVAL] Final confidence_score: {confidence} (relevancy: {answer_relevancy})")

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
        confidence_score: Final confidence (0-100)
        answer: Generated answer text
        answer_relevancy_score: How well answer addresses question (0-10)
        faithfulness_score: List of context support scores (0-10 each)
        eval_failed: Whether convo API failed to generate answer
        retriver_response: Retrieved documents (to check if KB empty)
        hallucination_support_threshold: Support ratio below which to flag hallucination (default: 0.2 = 20%)
        weak_answer_relevancy_threshold: Relevancy score below which answer is weak (default: 5 = 50%)
        - None if confidence >= 80 (high confidence)
        - "Low Confidence" if 50 <= confidence < 80
        - Specific reason if confidence < 50:
            1. "API Break" - Technical error during answer generation
            2. "No Answer" - No relevant information found (empty/needs clarification)
            3. "KB Not Found" - No documents retrieved from knowledge base
            4. "Wrong Answer" - Poor answer relevancy (doesn't address question)
            5. "Hallucination" - Good relevancy but poor KB support
    """
    try:
        # TIER 1: High confidence (>= 80) → no reason field
        if confidence_score >= 80:
            logger.info(f"[EVAL] High confidence score {confidence_score} >= 80")
            return "High Confidence"
        
        if 70 <= confidence_score <= 79:
            logger.info(f"[EVAL] Reason: Medium Confidence (confidence {confidence_score} in 70-79 range)")
            return "Medium Confidence"
        
        # TIER 2: Low confidence 
        if 50 <= confidence_score <= 69:
            logger.info(f"[EVAL] Reason: Low Confidence (confidence {confidence_score} in 50-69 range)")
            return "Low Confidence"
        
        # TIER 3: Very low confidence (< 50) → determine specific reason
        if confidence_score < 50:
            # 1. API Break: Technical error during answer generation
            # Type-safe check for error message prefix
            if isinstance(answer, str) and answer.startswith("Error generating answer:"):
                logger.info("[EVAL] Reason: API Break (answer generation failed)")
                return "API Break"
            
            # 2. No Answer: Empty response or needs clarification
            if (not answer or not answer.strip() or 
                (isinstance(answer, str) and "NEEDS_CLARIFICATION" in answer)):
                logger.info("[EVAL] Reason: No Answer (no relevant information found)")
                return "No Answer"
            
            # 3. KB Not Found: No documents retrieved from knowledge base
            if not retriver_response or len(retriver_response) == 0:
                logger.info("[EVAL] Reason: KB Not Found (no retrieved documents)")
                return "KB Not Found"
            
            if answer_relevancy_score is not None and answer_relevancy_score < weak_answer_relevancy_threshold:
                logger.info(f"[EVAL] Reason: Wrong Answer (poor relevancy {answer_relevancy_score} < {weak_answer_relevancy_threshold})")
                return "Wrong Answer"
            
            # Check for hallucination: good relevancy but poor KB support
            if (answer_relevancy_score is not None and answer_relevancy_score >= 5 and 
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


def eval_reason(query, retrieval_context, llm_output):
    """
    Call /eval_reason endpoint to get confidence score, reason code, user message, and faithfulness scores.
    
    This is the unified evaluation endpoint that combines answer relevancy and faithfulness evaluation
    with intelligent reason generation.
    
    Args:
        query: The question being asked
        retrieval_context: List of retrieved documents (LangChain Documents, dicts, or strings)
        llm_output: The generated answer/response
    
    Returns:
        tuple: (confidence_score, reason_code, user_message, faithfulness_scores)
            - confidence_score (int): 0-100 confidence score
            - reason_code (str): Reason category (e.g., "High Confidence", "Low Confidence", "No Answer")
            - user_message (str): Detailed explanation for the user
            - faithfulness_scores (list): Per-chunk faithfulness scores (0-10) showing which chunks contributed
        
        Returns (0, "Evaluator API Break", None, []) if the API call fails
    """
    try:
        # Serialize contexts using helper function
        serialized_contexts = _serialize_contexts(retrieval_context)
        
        req_obj = {
            "query": query,
            "retrieval_context": serialized_contexts,
            "llm_output": llm_output
        }
        
        # Environment-based authentication logic
        headers = {"Content-Type": "application/json"}
        
        # For test/accp: generate token and add to headers
        if config.env in ['test', 'accp']:
            generate_token = GenerateToken()
            access_token = generate_token.get_app_access_token(
                config.eval_app_id,
                config.eval_vault_path
            )
            headers["Authorization"] = f"Bearer {access_token}"
            logger.info(f"[EVAL] Using token-based auth for {config.env} environment")
        else:
            # For uat/prod: no token needed (ALB handles routing)
            logger.info(f"[EVAL] Using ALB direct access for {config.env} environment (no token)")
        
        # Use the configured EVAL_API_URL directly
        url = config.eval_api_url
        
        response = requests.post(
            url,
            headers=headers,
            json=req_obj,
            verify=os.environ.get("SSL_CERT_FILE", False),
            timeout=30
        )
        
        if response.status_code != 200:
            logger.error(f"[EVAL] Evaluator API returned {response.status_code}: {response.text}")
            return 0, "Evaluator API Break", None, []

        result = response.json()
        
        # Extract response fields
        confidence_score = result.get("confidence_score", 0)
        reason_code = result.get("reason_code", "Unknown")
        user_message = result.get("user_message")
        faithfulness_scores = result.get("faithfulness_score", [])

        return confidence_score, reason_code, user_message, faithfulness_scores
        
    except Exception as e:
        logger.error(f"[EVAL] ERROR in eval_reason: {str(e)}", exc_info=True)
        traceback.print_exc()
        return 0, "Evaluator API Break", None, []

def extract_kb_filenames(retriever_response, max_docs=3):
    """
    Extract filenames from the first N retrieved documents.
    Based on logic from trial_metadata_fetch.py for consistent filename extraction.
    
    Args:
        retriever_response: List of LangChain Document objects from retrieval
        max_docs: Maximum number of filenames to extract (default: 3)
        
    Returns:
        list: Up to max_docs filenames, e.g. ["document1.pdf", "document2.pdf"]
              Returns None if no documents or no filenames found
    """
    try:
        if not retriever_response:
            return None
        
        filenames = []
        
        # Process only the first max_docs documents
        for idx, doc in enumerate(retriever_response[:max_docs]):
            if not hasattr(doc, 'metadata'):
                continue
                
            metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
            if not metadata:
                continue
            
            filename = None
            
            # Priority order for filename fields (same as trial_metadata_fetch.py)
            filename_fields = ['document_name', 'file_name', 'filename', 'document', 'file', 'name']
            
            for field in filename_fields:
                if field in metadata and metadata[field]:
                    filename = metadata[field]
                    break
            
            # Fallback: extract filename from 'source' path if not found above
            if not filename and 'source' in metadata and metadata['source']:
                try:
                    filename = os.path.basename(metadata['source'])
                except Exception as e:
                    logger.warning(f"[EVAL] Error extracting filename from source: {e}")
            
            # Add to list if filename found and not already in list
            if filename and filename not in filenames:
                filenames.append(filename)
        
        if filenames:
            return filenames
        return None
        
    except Exception as e:
        logger.error(f"[EVAL] Error extracting KB filenames: {e}", exc_info=True)
        return None

def _is_wiki_document(metadata):
    """
    Check if a document is from wiki (Confluence) based on metadata.
    
    Uses primary check only: "wiki" in filename (Confluence URL)
    
    Example wiki URL: https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/...
    Non-wiki: Mobile Device Policy.docx, Data Governance Policy.docx
    
    Args:
        metadata: Document metadata dictionary
        
    Returns:
        bool: True if document is from Confluence wiki, False otherwise
    """
    if not isinstance(metadata, dict):
        return False
    
    # Primary check: Look for "wiki" in the filename (Confluence URL)
    # This is the most reliable indicator - actual wiki documents have URLs with "wiki"
    filename = metadata.get('filename', '')
    if filename and 'wiki' in str(filename).lower():
        return True
    
    return False


def filter_to_wiki_documents(documents):
    """
    Filter a list of documents to only wiki (Confluence) documents.
    
    Args:
        documents: List of LangChain Document objects
        
    Returns:
        list: Filtered list containing only wiki documents
    """
    if not documents:
        return []
    
    wiki_docs = []
    for doc in documents:
        metadata = doc.metadata if isinstance(getattr(doc, 'metadata', None), dict) else {}
        if _is_wiki_document(metadata):
            wiki_docs.append(doc)
    
    return wiki_docs


def extract_kb_metadata(retriever_response, max_docs=3, wiki_only=False):
    """
    Extract S3 paths and filenames from retrieved documents with deduplication.
    
    Args:
        retriever_response: List of LangChain Document objects from retrieval
        max_docs: Maximum number of documents to extract metadata from (default: 3)
        wiki_only: If True, filter to return only wiki documents; if False, return all docs (default: False)
        
    Returns:
        list: Up to max_docs unique metadata dicts with s3_path and filename
              e.g., [{"s3_path": "path/to/doc.pdf", "filename": "doc.pdf"}]
              Returns None if no documents or no metadata found
              Duplicates are removed (same s3_path = same document)
    """
    try:
        if not retriever_response:
            return None
        
        metadata_list = []
        seen_s3_paths = set()  # Track seen paths for deduplication
        
        # Process only the first max_docs documents
        for idx, doc in enumerate(retriever_response[:max_docs]):
            if not hasattr(doc, 'metadata'):
                continue
                
            metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
            if not metadata:
                continue
            
            # Filter by wiki_only if requested
            if wiki_only and not _is_wiki_document(metadata):
                continue
            
            # Get the source (full S3 path/key)
            s3_path = metadata.get('source', '')
            
            if s3_path:
                # Deduplicate: skip if we've already seen this s3_path
                if s3_path in seen_s3_paths:
                    logger.debug(f"[EVAL] Skipping duplicate s3_path: {s3_path}")
                    continue
                
                seen_s3_paths.add(s3_path)
                
                # For wiki docs, use the 'filename' field which contains the Confluence URL
                # For other docs, extract filename from S3 path
                filename = metadata.get('filename')
                if not filename:
                    # Fallback: Extract filename from S3 path (last part after final /)
                    filename = os.path.basename(s3_path)
                
                metadata_list.append({
                    "s3_path": s3_path,
                    "filename": filename
                })
        
        if metadata_list:
            doc_type = "wiki" if wiki_only else "total"
            logger.info(f"[EVAL] Successfully extracted {len(metadata_list)} unique {doc_type} KB metadata entries")
            return metadata_list
        return None
        
    except Exception as e:
        logger.error(f"[EVAL] Error extracting KB metadata: {e}", exc_info=True)
        return None
