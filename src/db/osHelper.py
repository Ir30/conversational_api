from src.config import config
from src.auth.aws import AWSClass
from opensearchpy import OpenSearch, RequestsHttpConnection
from langchain_community.vectorstores import OpenSearchVectorSearch
from typing import Dict, Any, Callable, List, Mapping, Optional, Sequence, Union, cast
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
import time

class OSRetriver(BaseRetriever):
    os_client: OpenSearch
    index_name: Union[str, Sequence[str]]
    body_func: Callable[[str], Dict]
    content_field: Optional[Union[str, Mapping[str, str]]] = None
    document_mapper: Optional[Callable[[Mapping], Document]] = None

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self.content_field is None and self.document_mapper is None:
            raise ValueError("One of content_field or document_mapper must be defined.")
        if self.content_field is not None and self.document_mapper is not None:
            raise ValueError(
                "Both content_field and document_mapper are defined. "
                "Please provide only one."
            )
        if not self.document_mapper:
            if isinstance(self.content_field, str):
                self.document_mapper = self._single_field_mapper
            elif isinstance(self.content_field, Mapping):
                self.document_mapper = self._multi_field_mapper
            else:
                raise ValueError(
                    "unknown type for content_field, expected string or dict."
                )
            
    def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        if not self.os_client or not self.document_mapper:
            raise ValueError("faulty configuration")  # should not happen
        body = self.body_func(query)
        start_time = time.time()
        results = self.os_client.search(index=self.index_name, body=body)
        end_time = time.time() - start_time
        print(f'Doc search completed in {end_time} seconds.')
        return [self.document_mapper(hit) for hit in results["hits"]["hits"]]
    
    def _single_field_mapper(self, hit: Mapping[str, Any]) -> Document:
        content = hit["_source"].pop(self.content_field)
        metadata = hit["_source"]["metadata"]
        metadata["_score"] = hit["_score"]  # Preserve OpenSearch relevance score
        return Document(page_content=content, metadata=metadata)
    
    def _multi_field_mapper(self, hit: Mapping[str, Any]) -> Document:
        self.content_field = cast(Mapping, self.content_field)
        field = self.content_field[hit["_index"]]
        content = hit["_source"].pop(field)
        return Document(page_content=content, metadata=hit["_source"]["metadata"])


class OpenSearchHelper:
    def __init__(self, embedding_function=None, index_name=config.index_name):
        self.embedding_function = embedding_function
        self.index_name = index_name
        self.opensearch_url = config.opensearch_host
        self.awsauth = AWSClass().get_awsauth(service=config.service)

    def os_client(self):
        os_client = OpenSearch(
            hosts=[{'host': self.opensearch_url.replace('https://', ''), 'port': config.opensearch_port}],
            http_auth=self.awsauth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30  # Increased timeout for slow network
        )
        return os_client
    
    def load_db(self, docs=[]):
        docsearch = OpenSearchVectorSearch.from_documents(
            docs,
            self.embedding_function,
            opensearch_url=self.opensearch_url,
            http_auth=self.awsauth,
            timeout=300,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            index_name=self.index_name,
            engine="nmslib",
            bulk_size=5000,
        )
        return docsearch
    
    def check_if_index_exists(self, index_name: str) -> bool:
        exists = self.os_client().indices.exists(index_name)
        return exists

    def get_db(self):
        docsearch = OpenSearchVectorSearch(
            index_name=self.index_name,
            embedding_function=self.embedding_function,
            opensearch_url=self.opensearch_url,
            http_auth=self.awsauth,
            use_ssl=True,
            verify_certs=True,
            http_compress=True,  # enables gzip compression for request bodies
            connection_class=RequestsHttpConnection,
            bulk_size=5000,
        )
        return docsearch
    
    def bm25_query(self, search_query: str, size: int = 4) -> Dict:
        query = {
            "size": size,
            "_source": ["text", "metadata.*"],
            "query": {
                "bool": {
                    "must": [
                        {"match": {
                            "text": {
                                "query": search_query,
                                "analyzer": "english"
                            }
                        }},
                        {"match": {
                            "text": {
                                "query": search_query,
                                "boost": 3
                            }
                        }}
                    ]
                }
            }
        }
        return query

    def extract_vector_query(self, search_query: str, size: int = 4, space_type: str = "cosinesimil") -> Dict:
        vector = self.embedding_function.embed_query(search_query)
        query = {
            "size": size,
            "_source": ["text", "metadata.*"],
            "query": {
                "script_score": {
                    "query": {
                        "match_all": {}
                    },
                    "script": {
                        "source": "knn_score",
                        "lang": "knn",
                        "params": {
                            "field": "vector_field",
                            "query_value": vector,
                            "space_type": space_type
                        }
                    }
                }
            }
        }
        return query