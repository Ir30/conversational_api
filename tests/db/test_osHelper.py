import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.db.osHelper import OSRetriver, OpenSearchHelper
from langchain_core.documents import Document
from opensearchpy import OpenSearch, RequestsHttpConnection
import time

@pytest.fixture
def mock_os_client():
    mock = Mock(spec=OpenSearch)
    # Make the mock pass isinstance checks
    mock.__class__ = OpenSearch
    return mock

@pytest.fixture
def mock_aws_class():
    with patch('src.db.osHelper.AWSClass') as mock:
        mock_instance = Mock()
        mock_instance.get_awsauth.return_value = "mock_auth"
        mock.return_value = mock_instance
        yield mock

@pytest.fixture
def mock_config():
    """Mock the configuration for tests"""
    env_values = {
        'INDEX_NAME': 'test_index',
        'OPENSEARCH:HOST': 'https://test.opensearch.host',
        'OPENSEARCH:PORT': '443',
        'SERVICE': 'es'
    }
    patcher1 = patch.dict(os.environ, env_values)
    patcher1.start()

    from src.config import config
    # Create a base mock that directly returns the values without any property magic
    mock = MagicMock(spec=config)
    mock.index_name = 'test_index'
    mock.opensearch_host = 'https://test.opensearch.host'
    mock.opensearch_port = 443
    mock.service = 'es'
    
    # Create a property-based mock to override the module import
    module_mock = MagicMock()
    for attr in ['index_name', 'opensearch_host', 'opensearch_port', 'service']:
        setattr(module_mock, attr, getattr(mock, attr))
    
    patcher2 = patch('src.db.osHelper.config', module_mock)
    patcher2.start()
    
    yield mock
    
    patcher1.stop()
    patcher2.stop()

@pytest.fixture
def mock_opensearch():
    with patch('src.db.osHelper.OpenSearch') as mock:
        mock_client = Mock()
        mock.return_value = mock_client
        yield mock

@pytest.fixture
def mock_vectorsearch():
    with patch('src.db.osHelper.OpenSearchVectorSearch') as mock:
        mock_instance = Mock()
        mock.from_documents.return_value = mock_instance
        mock.return_value = mock_instance
        yield mock

class TestOSRetriver:
    def test_init_with_content_field_str(self):
        """Test initialization with string content field"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        retriever = OSRetriver(
            os_client=mock_client,
            index_name="test_index",
            body_func=lambda x: {"query": x},
            content_field="content"
        )
        assert retriever.document_mapper == retriever._single_field_mapper

    def test_init_with_content_field_dict(self):
        """Test initialization with dictionary content field"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        retriever = OSRetriver(
            os_client=mock_client,
            index_name="test_index",
            body_func=lambda x: {"query": x},
            content_field={"index1": "field1"}
        )
        assert retriever.document_mapper == retriever._multi_field_mapper

    def test_init_with_invalid_content_field(self):
        """Test initialization with invalid content field type"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        from pydantic_core._pydantic_core import ValidationError
        with pytest.raises(ValidationError) as exc_info:
            OSRetriver(
                os_client=mock_client,
                index_name="test_index",
                body_func=lambda x: {"query": x},
                content_field=123  # invalid type
            )
        assert "Input should be a valid string" in str(exc_info.value)

    def test_init_with_both_mappers(self):
        """Test initialization with both content_field and document_mapper"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        with pytest.raises(ValueError, match="Both content_field and document_mapper are defined"):
            OSRetriver(
                os_client=mock_client,
                index_name="test_index",
                body_func=lambda x: {"query": x},
                content_field="content",
                document_mapper=lambda x: x
            )

    def test_init_with_no_mapper(self):
        """Test initialization with neither content_field nor document_mapper"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        with pytest.raises(ValueError, match="One of content_field or document_mapper must be defined"):
            OSRetriver(
                os_client=mock_client,
                index_name="test_index",
                body_func=lambda x: {"query": x}
            )

    def test_get_relevant_documents(self, mock_os_client):
        """Test retrieving relevant documents"""
        mock_os_client.search.return_value = {
            "hits": {
                "hits": [
                    {
                        "_index": "test_index",
                        "_score": 0.95,
                        "_source": {
                            "content": "test content",
                            "metadata": {"source": "test"}
                        }
                    }
                ]
            }
        }

        retriever = OSRetriver(
            os_client=mock_os_client,
            index_name="test_index",
            body_func=lambda x: {"query": x},
            content_field="content"
        )

        docs = retriever._get_relevant_documents("test query", run_manager=Mock())
        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert docs[0].page_content == "test content"
        assert docs[0].metadata["source"] == "test"
        assert docs[0].metadata["_score"] == 0.95

    def test_single_field_mapper(self):
        """Test single field document mapper"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        
        hit = {
            "_index": "test_index",
            "_score": 0.85,
            "_source": {
                "content": "test content",
                "metadata": {"source": "test"}
            }
        }
        
        retriever = OSRetriver(
            os_client=mock_client,
            index_name="test_index",
            body_func=lambda x: {"query": x},
            content_field="content"
        )

        hit = {
            "_index": "test_index",
            "_score": 0.85,
            "_source": {
                "content": "test content",
                "metadata": {"source": "test"}
            }
        }

        doc = retriever._single_field_mapper(hit)
        assert isinstance(doc, Document)
        assert doc.page_content == "test content"
        assert doc.metadata["source"] == "test"
        assert doc.metadata["_score"] == 0.85

    def test_multi_field_mapper(self):
        """Test multi-field document mapper"""
        mock_client = Mock(spec=OpenSearch)
        mock_client.__class__ = OpenSearch
        retriever = OSRetriver(
            os_client=mock_client,
            index_name="test_index",
            body_func=lambda x: {"query": x},
            content_field={"index1": "field1"}
        )

        hit = {
            "_index": "index1",
            "_source": {
                "field1": "test content",
                "metadata": {"source": "test"}
            }
        }

        doc = retriever._multi_field_mapper(hit)
        assert isinstance(doc, Document)
        assert doc.page_content == "test content"
        assert doc.metadata == {"source": "test"}

class TestOpenSearchHelper:
    def test_init(self, mock_aws_class, mock_config):
        """Test initialization of OpenSearchHelper"""
        # In real environments, config.index_name would be '#{index_name}' until it's resolved by a configuration system
        mock_config.index_name = '#{index_name}'
        helper = OpenSearchHelper()
        
        # Test that the helper correctly uses the config values as-is
        assert helper.index_name == '#{index_name}'
        assert helper.opensearch_url == mock_config.opensearch_host

    def test_os_client(self, mock_opensearch, mock_aws_class, mock_config):
        """Test OpenSearch client creation"""
        helper = OpenSearchHelper()
        client = helper.os_client()
        
        mock_opensearch.assert_called_once_with(
            hosts=[{'host': 'test.opensearch.host', 'port': 443}],
            http_auth="mock_auth",
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30
        )
        assert client == mock_opensearch.return_value

    def test_load_db(self, mock_vectorsearch, mock_aws_class, mock_config):
        """Test loading documents into OpenSearch"""
        helper = OpenSearchHelper(embedding_function=Mock())
        docs = [Document(page_content="test", metadata={})]
        
        result = helper.load_db(docs)
        
        mock_vectorsearch.from_documents.assert_called_once_with(
            docs,
            helper.embedding_function,
            opensearch_url=helper.opensearch_url,
            http_auth="mock_auth",
            timeout=300,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            index_name=helper.index_name,
            engine="nmslib",
            bulk_size=5000
        )
        assert result == mock_vectorsearch.from_documents.return_value

    def test_check_if_index_exists(self, mock_opensearch, mock_aws_class, mock_config):
        """Test checking if an index exists"""
        mock_opensearch.return_value.indices.exists.return_value = True
        
        helper = OpenSearchHelper()
        exists = helper.check_if_index_exists("test_index")
        
        assert exists is True
        mock_opensearch.return_value.indices.exists.assert_called_once_with("test_index")

    def test_get_db(self, mock_vectorsearch, mock_aws_class, mock_config):
        """Test getting OpenSearch vector store instance"""
        helper = OpenSearchHelper(embedding_function=Mock())
        result = helper.get_db()
        
        mock_vectorsearch.assert_called_once_with(
            index_name=helper.index_name,
            embedding_function=helper.embedding_function,
            opensearch_url=helper.opensearch_url,
            http_auth="mock_auth",
            use_ssl=True,
            verify_certs=True,
            http_compress=True,
            connection_class=RequestsHttpConnection,
            bulk_size=5000
        )
        assert result == mock_vectorsearch.return_value

    def test_bm25_query(self, mock_aws_class, mock_config):
        """Test BM25 query generation"""
        helper = OpenSearchHelper()
        query = helper.bm25_query("test query", size=3)
        
        expected_query = {
            "size": 3,
            "_source": ["text", "metadata.*"],
            "query": {
                "bool": {
                    "must": [
                        {"match": {
                            "text": {
                                "query": "test query",
                                "analyzer": "english"
                            }
                        }},
                        {"match": {
                            "text": {
                                "query": "test query",
                                "boost": 3
                            }
                        }}
                    ]
                }
            }
        }
        assert query == expected_query

    def test_extract_vector_query(self, mock_aws_class, mock_config):
        """Test vector query generation"""
        mock_embedding_function = Mock()
        mock_embedding_function.embed_query.return_value = [0.1, 0.2, 0.3]
        
        helper = OpenSearchHelper(embedding_function=mock_embedding_function)
        query = helper.extract_vector_query("test query", size=3)
        
        expected_query = {
            "size": 3,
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
                            "query_value": [0.1, 0.2, 0.3],
                            "space_type": "cosinesimil"
                        }
                    }
                }
            }
        }
        assert query == expected_query
        mock_embedding_function.embed_query.assert_called_once_with("test query")