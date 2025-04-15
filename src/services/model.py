from src.utils.cacheHelper import CustomSemanticCache
from src.auth.aws import AWSClass
from langchain_aws import BedrockEmbeddings
from src.config import config
from src.db.osHelper import OpenSearchHelper

class QueryEngine():
    def __init__(self, embedding_function, semantic_cache):
        self.embedding_function = embedding_function
        self.semantic_cache = semantic_cache
        self.opensearch_url = config.opensearch_host

    def construct_retriever(self, size):
        os_helper = OpenSearchHelper(self.embedding_function)
        os_client = os_helper.os_client()
        bm25_retriever = 



class RetrievalAugmentedRunner:
    def __init__(self, semantic_cache):
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                               model_id="amazon.titan-embed-text-v2:0")
        self.semantic_cache = semantic_cache

    async def __call__(self, query, memory, version, stream):
        query_engine = QueryEngine(self.embedding_function, self.semantic_cache)
        return await query_engine.query(query, memory, version, stream)

class Chat:
    def __init__(self, user_id, conversation_id):
        self.semantic_cache = CustomSemanticCache()
        self.model = RetrievalAugmentedRunner(self.semantic_cache)
