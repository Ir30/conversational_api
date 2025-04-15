from langchain_core.caches import BaseCache
from src.config import config
from src.auth.aws import AWSClass
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import OpenSearchVectorSearch
from opensearchpy import RequestsHttpConnection
from typing import Optional
from opensearchpy.exceptions import AuthorizationException



class CustomSemanticCache(BaseCache):
    def __init__(self, 
                opensearch_url: str= config.opensearch_host,
                index_name: str = '',
                score_threshold:float = 1.95):
        
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                                    model_id='amazon.titan-embed-text-v2:0')
        self.opensearch_url = opensearch_url
        self.score_threshold = score_threshold
        self.index_name = index_name
        self.awsauth = AWSClass().get_awsauth(config.service)
        self.vectorstore = self._get_llm_cache()

    def _get_llm_cache(self) -> OpenSearchVectorSearch:
        print('Getting Semantic Cache')
        self.vectorstore = OpenSearchVectorSearch(
            index_name=self.index_name,
            embedding_function=self.embedding_function,
            opensearch_url=self.opensearch_url,
            http_auth = self.awsauth,
            timeout = 300,
            use_ssl = True,
            verify_certs = True,
            http_compress=True,
            connection_class=RequestsHttpConnection,
            bulk_size=5000
        )

        try:
            if not self.vectorstore.index_exists():
                print('Creating Semantic index')
                _embedding = self.embedding_function.embed_query(text='test')
                self.vectorstore.create_index(len(_embedding), self.index_name)
        except Exception as e:
            print(f'Error creating index {self.index_name} : {e}')

        return self.vectorstore
    
    def lookup(self, question:str) -> Optional[dict]:
        print(f"Lookup Semantic Cache question: {question}")

        results = self.vectorstore.similarity_search(query=question,
                                                     k=1, score_threshold=self.score_threshold,
                                                     search_type = 'script_scoring',
                                                     space_type = 'cosinesimil')
        print(f"Lookup Semantic Cache results: \n{results}")
        if results:
            return {'answer' : results[0].metadata['response'],
                    'context' : results[0].metadata['context'],
                    'question': question, 'is_cached':True, 'status_code':200}
        return None
    
    def update(self, question: str, response: str, context:list) ->None:
        print(f"Update Semantic Cache for question: {question}")
        metadata = {"question": question, "response": response, "context": context}
        print(f"Update Semantic Cache metadata: \n{metadata}")
        try:
            self.vectorstore.add_texts(texts=[question], metadatas=[metadata])
        except AuthorizationException:
            print(AuthorizationException)
            