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

class QueryEngine():
    def __init__(self, embedding_function):
        self.embedding_function = embedding_function
        self.opensearch_url = config.opensearch_host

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
    
class RetrievalAugmentedRunner:
    def __init__(self):
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                               model_id="amazon.titan-embed-text-v2:0")

    async def __call__(self, query):
        query_engine = QueryEngine(self.embedding_function)
        return await query_engine.retrieve_documents(query)

class Chat:
    def __init__(self, user_id, conversation_id):
        self.model = RetrievalAugmentedRunner()
        self.memory = ""
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.error_count = 0
        self.redis = RedisHelper()

    async def converse(self, question, verbose=True):
        retriver_response = await self.model(query=question)
        answer = await Chains().question_answer(retriver_docs=retriver_response, question=question, verbose=verbose)
        self.redis.add_conversation(self.user_id, self.conversation_id, question, answer)
        return answer, retriver_response
    
    async def process_docs(self, questions: list):
        loop = asyncio.get_event_loop()
        responses = []

        async def get_response(question):
            question = helper.input_sanitize(question)
            answer, _ = await self.converse(question, verbose=False)
            return {
                'question': question,
                'answer': answer
            }

        tasks = [get_response(q) for q in questions]
        responses = await asyncio.gather(*tasks)
        return responses


    

   
