from src.auth.aws import AWSClass
from langchain_aws import BedrockEmbeddings
from src.config import config
from src.utils import helper
from src.db.osHelper import OpenSearchHelper, OSRetriver
from functools import partial
from langchain.retrievers import EnsembleRetriever
import time
from src.services.chains import Chains
import asyncio
from src.db.redisHelper import RedisHelper
from src.utils import prompts
import logging
import re
from src.utils.process_docs_prompts import MULTIPLE_CHOICE_PROMPT, TEXT_PROMPT

logger = logging.getLogger(__name__)

class QueryEngine():
    def __init__(self, embedding_function):
        self.embedding_function = embedding_function
        self.opensearch_url = config.opensearch_host
        self.prompts = prompts

    def construct_retriever(self, size):
        os_helper = OpenSearchHelper(self.embedding_function)
        os_client = os_helper.os_client()
        bm25_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.bm25_query, size=size),
                                    content_field="text")
        vector_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.extract_vector_query, size=size),
                                    content_field="text")
        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5], c=60)
    
    async def retrieve_documents(self, query):
        start = time.perf_counter()
        retriever = self.construct_retriever(size=config.retrieved_document_size)
        docs = await retriever.ainvoke(query)
        end = time.perf_counter()
        print(f"Retrieval completed in {end-start} seconds.")
        return docs

    async def query(self, query, verbose=True):

        # Check for empty input
        if not query or not str(query).strip():
            result_ = {
                "context": [],
                "question": query,
                "answer": self.prompts.input_mismatch_response,
                "status_code": 400
            }
            logger.warning("Received empty or unexpected input for query.")
            return result_
        
        retriver_response = await self.retrieve_documents(query)
        st = time.time()
        result_ = {"context": retriver_response, "question": query}
        answer = await Chains().question_answer(retriver_docs=retriver_response, question=query, verbose=verbose)
        result_["answer"] = answer
        et = time.time()
        logger.info("RAG chain completed in {} seconds.".format(et - st))
        result_["status_code"] = 200
        return result_

class RetrievalAugmentedRunner:
    def __init__(self):
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                               model_id="amazon.titan-embed-text-v2:0")

    async def __call__(self, query, verbose=True):
        query_engine = QueryEngine(self.embedding_function)
        return await query_engine.query(query, verbose)

class Chat:
    def __init__(self, user_id, conversation_id,chat_type):
        self.model = RetrievalAugmentedRunner()
        self.memory = ""
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.chat_type = chat_type
        self.error_count = 0
        self.redis = RedisHelper()

    async def converse(self, question, verbose=True):
        res = {}
        res = await self.model(query=question, verbose=verbose)
        res = self.process_response(question, res)
        self.redis.add_conversation(self.user_id, self.conversation_id, question, res.get('answer'),self.chat_type) 
        return res
    
    def process_response(self, question, res):
        answer = res['answer']
        # Remove followup tags
        answer = re.sub(r'<followup>(.*?)</followup>', r'\1', answer, flags=re.S)
        # Remove introductory phrases like "Based on the documents,"
        answer = re.sub(r'^(Based on the (provided )?documents[:,]?)[\s\S]*?\n+', '', answer, flags=re.I)
        res['answer'] = answer.strip()
        return res
    
    async def get_response_by_type(self, qitem):
        res = {}
        question = helper.input_sanitize(qitem.question)
        qtype = getattr(qitem, "question_type", None) or "text"
        # Check for empty input
        if not question or not str(question).strip():
            return {
                "question": question,
                "answer": prompts.input_mismatch_response,
                "question_type": qtype,
                "status_code": 400
            }        

        # Use QueryEngine to retrieve context documents
        query_engine = QueryEngine(self.model.embedding_function)
        if qtype == "multiple_choice" and hasattr(qitem, "choices") and qitem.choices:
            prompt = MULTIPLE_CHOICE_PROMPT.format(
                question=question,
                choices=", ".join(qitem.choices)
            )
            res = await query_engine.query(prompt, verbose=False)
            res = self.process_response(question, res)
            return {
                'question': question,
                'choices': qitem.choices,
                'answer': res.get('answer'),
                'question_type': 'multiple_choice',
                'status_code': res.get('status_code')
            }
        else:
            prompt = TEXT_PROMPT.format(question=question)
            res = await query_engine.query(prompt, verbose=False)
            res = self.process_response(question, res)
            return {
                'question': question,
                'answer': res.get('answer'),
                'question_type': 'text',
                'status_code': res.get('status_code')
            }

    async def process_docs(self, questions: list):
        tasks = [self.get_response_by_type(q) for q in questions]
        responses = await asyncio.gather(*tasks)
        return responses