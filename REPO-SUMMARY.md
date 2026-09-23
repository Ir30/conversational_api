# Repository Summary: Chief Technology Officer Assistant - Conversational API

## Overview

A FastAPI-based conversational AI assistant with document processing capabilities, powered by AWS Bedrock and LangChain. This application provides intelligent question answering, document extraction, and automated questionnaire processing with citation support.

---

## Directory Layout

```
chief.technology.officer.assistant.conversational.api/
├── main.py                          # FastAPI application entry point
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── models/                          # Pydantic data models for request/response
│   ├── chat.py                      # Chat request models
│   ├── process_document.py          # Document processing models
│   └── users.py                     # User and conversation models
├── routes/                          # API endpoint definitions
│   ├── __init__.py
│   ├── chat.py                      # Chat endpoints
│   ├── user.py                      # User/conversation management
│   ├── extraction.py                # Document question extraction
│   ├── process_document.py          # Document processing v1
│   ├── process_document_v2.py       # Document processing v2 (S3, citations, eval)
│   └── rico_process_document.py     # RICO questionnaire processing (OAuth, RICO schema)
├── src/                             # Core application logic
│   ├── __init__.py
│   ├── auth/                        # Authentication and security
│   │   ├── __init__.py
│   │   ├── aws.py                   # AWS session and client management
│   │   ├── middleware.py            # Security headers middleware
│   │   ├── token_generator.py       # OAuth2 token generation
│   │   └── vaultapi.py              # HashiCorp Vault integration
│   ├── batch/                       # Background jobs
│   │   └── chat_backup.py           # Redis to S3 conversation backup
│   ├── config/                      # Configuration management
│   │   ├── __init__.py
│   │   ├── config.py                # Configuration loader
│   │   ├── dev.env                  # Development environment variables
│   │   ├── accp.env                 # Acceptance environment variables
│   │   └── env.properties           # Deployment environment properties
│   ├── db/                          # Database and storage helpers
│   │   ├── __init__.py
│   │   ├── osHelper.py              # OpenSearch client and retrievers
│   │   ├── redisHelper.py           # Redis conversation management
│   │   ├── sfHelper.py              # Snowflake status tracking (process_document_v2)
│   │   └── rico_sf_helper.py        # RICO Snowflake with OAuth and RICO schema
│   ├── services/                    # Business logic services
│   │   ├── chains.py                # LangChain LLM chains (Q&A, extraction)
│   │   ├── email_notification.py    # Email notification service
│   │   └── model.py                 # Query engine and chat orchestration
│   └── utils/                       # Utility functions
│       ├── __init__.py
│       ├── citations.py             # LLM-based citation injection
│       ├── ensemble_retriever.py    # BM25 + vector hybrid retrieval
│       ├── eval.py                  # Answer quality evaluation (confidence, faithfulness)
│       ├── Ext_prompt2.py           # Full document extraction prompt
│       ├── extraction_prompt.py     # Question extraction prompt
│       ├── format_response.py       # Response formatting utilities
│       ├── helper.py                # Input sanitization and document loading
│       ├── logging_helper.py        # Logging configuration
│       ├── process_docs_prompts.py  # Prompts for document processing
│       ├── prompts.py               # Chat Q&A prompts
│       ├── response_handler.py      # HTTP response formatting
│       └── short_ext_prompt.py      # Short extraction prompt (for Excel sheets)
├── templates/                       # Email templates
│   ├── email_template.html          # Notification email template (process_document_v2)
│   └── rico_email_template.html     # RICO questionnaire notification template
└── tests/                           # Test suite
    ├── conftest.py                  # Pytest fixtures
    ├── helpers.py                   # Test helper functions
    ├── test_main.py                 # Main application tests
    ├── auth/                        # Authentication tests
    │   ├── test_aws.py
    │   ├── test_middleware.py
    │   ├── test_token_generator.py
    │   └── test_vaultapi.py (multiple)
    ├── batch/                       # Batch job tests
    │   ├── __init__.py
    │   ├── test_chat_backup.py (multiple)
    │   └── validate_chat_backup.py
    ├── db/                          # Database helper tests
    │   ├── conftest.py
    │   ├── test_osHelper.py
    │   ├── test_redisHelper.py (multiple)
    │   └── test_sfHelper.py (multiple)
    ├── mocks/                       # Mock objects for testing
    │   ├── aws_mock.py
    │   ├── redis_mock.py
    │   ├── snowflake_mock.py
    │   └── vault_mock.py
    ├── models/                      # Model tests
    │   └── test_process_document.py
    ├── routes/                      # API endpoint tests
    │   ├── test_chat.py
    │   ├── test_extraction.py
    │   ├── test_extraction_prompt.py
    │   ├── test_process_document_route.py
    │   ├── test_process_document_v2.py
    │   ├── test_rico_process_document.py
    │   └── test_user.py
    ├── services/                    # Service tests
    │   ├── conftest.py
    │   ├── test_chains.py (multiple)
    │   ├── test_email_notification.py
    │   └── test_model.py (multiple)
    └── utils/                       # Utility tests
        ├── test_citations.py
        ├── test_ensemble_retriever.py
        ├── test_eval.py
        ├── test_format_response.py (multiple)
        ├── test_helper.py (multiple)
        ├── test_logging_helper.py (multiple)
        ├── test_process_docs_prompts.py
        └── test_response_handler.py
```

---

## File Catalog

### Root Files

| File | Description |
|------|-------------|
| `main.py` | FastAPI application entry point that configures CORS middleware, security headers middleware, registers all API routers, initializes LLMOps observability with trace capturing, and provides health check endpoint. Main orchestrator for application lifecycle. |
| `requirements.txt` | Python package dependencies including FastAPI, LangChain/LangSmith, boto3 (AWS SDK), opensearch-py, redis, snowflake-connector-python, Pydantic, Jinja2, and custom llmops_observability SDK. |
| `README.md` | Complete project documentation covering local setup, environment configuration, API endpoint specifications, AWS service integration, testing instructions with pytest, and deployment guide for AWS EKS. |

### Models (`models/`)

| File | Description |
|------|-------------|
| `chat.py` | Pydantic request validation model defining ChatModel with fields: user_prompt (required), user_id (defaults to "test_user"), conversation_id (optional, auto-generated), and chat_type (defaults to "cto"). Enforces type safety and validation on incoming chat requests. |
| `process_document.py` | Pydantic models for structured document processing including QuestionItem (question with type and optional choices) and DocumentRequest (container for questions list). Enables type-safe batch question answering with support for text and multiple-choice formats. |
| `users.py` | Pydantic models for conversation lifecycle management including ConversationModel (base), GetConversationModel (retrieve), RateMessageRequest (feedback), NameConversationRequest (rename), and DeleteConversationRequest (delete). Ensures consistent validation across conversation operations. |

### Routes (`routes/`)

| File | Description |
|------|-------------|
| `__init__.py` | Python package initializer |
| `chat.py` | POST /chat endpoint implementing conversational Q&A with RAG pipeline. Generates conversation_id if missing, sanitizes user input, retrieves answers using hybrid retrieval (BM25 + vector), maintains conversation history in Redis, and updates LLMOps traces with session metadata. Returns JSON with conversation_id, question, and answer. |
| `user.py` | Conversation management API with four endpoints for retrieving conversations, naming conversations, rating messages with feedback, and deleting conversations (single or all). All operations interact with Redis storage and include comprehensive error handling. |
| `extraction.py` | POST /extraction endpoint for intelligent question extraction from documents. Accepts multipart file upload (PDF, DOCX, XLSX, XLS, TXT), validates and parses content using appropriate loaders, invokes LangChain extraction chain with AWS Bedrock to identify questions with grouping and type detection, and returns structured JSON. |
| `process_document.py` | POST /process_document v1 endpoint for batch question answering against knowledge base. Accepts list of questions, processes them in parallel using asyncio, retrieves answers via RAG pipeline, and returns consolidated results with individual status codes. Legacy endpoint replaced by v2. |
| `process_document_v2.py` | POST /process_document_v2 endpoint with enterprise features for automated questionnaire processing. Accepts s3_path and submission_id, downloads file from S3, launches background processing pipeline (extraction → generation → evaluation → citation injection → S3 upload → email notification), updates Snowflake status via sfHelper at each phase, and implements retry logic for failures. Returns immediately with output_s3_path for async processing. Uses standard Snowflake schema and basic Vault authentication. |
| `rico_process_document.py` | POST /rico_process_document endpoint for RICO questionnaire processing with OAuth authentication. Similar to process_document_v2 but uses RICO-specific infrastructure: rico_sf_helper with OAuth2/JWT authentication, RICO schema tables (RICO_QUESTIONNAIRE_SUBMISSIONS, RICO_SUBMISSION_STATUS_HISTORY, RICO_SUBMISSION_ARTIFACT), rico_email_template.html for notifications, and RICO-specific Snowflake warehouse/role. Implements same pipeline (extraction → generation → evaluation → S3 upload → email) with retry logic and Redis memory per entity. |

### Authentication (`src/auth/`)

| File | Description |
|------|-------------|
| `__init__.py` | Python package initializer |
| `aws.py` | Centralized AWS service factory providing singleton AWSClass for session management. Creates boto3 session with configurable region and timeouts, provides factory methods for Bedrock (LLM inference), S3 (document storage), OpenSearch (AWS4Auth), and Vault authentication. Ensures consistent AWS configuration across all services. |
| `middleware.py` | SecurityHeadersMiddleware implementing defense-in-depth HTTP security headers on all responses including HSTS, CSP, X-Frame-Options, X-Content-Type-Options, and other security headers. Critical for production security compliance. |
| `token_generator.py` | OAuth2 token management with intelligent caching via GenerateToken class. Fetches client credentials from Vault, requests OAuth2 access tokens, caches them in Redis with TTL, and checks cache first before generation to reduce Vault API calls. Handles token refresh automatically with comprehensive error handling. |
| `vaultapi.py` | HashiCorp Vault KV secrets integration using VaultApi class. Authenticates with Vault using AWS credentials via X-Vault-Auth header, retrieves secrets from KV v2 paths, and provides secure credential fetching for Redis, Snowflake, and OAuth2 client secrets. |

### Batch Jobs (`src/batch/`)

| File | Description |
|------|-------------|
| `chat_backup.py` | Production batch job for archiving Redis conversations to S3 with multiprocessing parallelization. Determines backup type (partial/full) and date range from environment variables, spawns parallel workers to retrieve conversation history (active, deleted, disabled), creates structured JSON with metadata, and uploads to S3 with date-based partitioning. Supports dry-run mode and command-line configuration for bucket name and flags. |

### Configuration (`src/config/`)

| File | Description |
|------|-------------|
| `__init__.py` | Python package initializer |
| `config.py` | Centralized configuration management that checks environment variables first, falls back to env.properties file for local development, and exposes configuration as module-level variables. Loads AWS region, OpenSearch cluster, Bedrock model IDs, Redis, Snowflake, SMTP, LLMOps settings, and index names. Supports environment-specific overrides (dev, accp, prod) without code changes. |
| `dev.env` | Development environment configuration file with local settings for testing including AWS region, local OpenSearch/Redis instances, Snowflake dev database, and LLMOps endpoint. Used for local debugging without affecting production. |
| `accp.env` | Acceptance/staging environment configuration with pre-production AWS resources, QA clusters, staging databases, and LLMOps staging endpoint. Used for integration and user acceptance testing before production deployment. |
| `env.properties` | Production deployment configuration template with all required environment variables documented including AWS services, Bedrock models, Redis cluster, Snowflake database, SMTP server, and LLMOps endpoint. Values injected via Kubernetes ConfigMap/Secret at deployment time. |

### Database Helpers (`src/db/`)

| File | Description |
|------|-------------|
| `__init__.py` | Python package initializer |
| `osHelper.py` | OpenSearch integration providing OpenSearchHelper class for vector database operations and custom OSRetriver for LangChain compatibility. Creates authenticated OpenSearch client, manages vector embeddings, supports index management, builds BM25 keyword and vector similarity queries, and exposes LangChain-compatible retrievers for RAG pipeline. Central to hybrid retrieval strategy combining semantic and keyword search. |
| `redisHelper.py` | Redis conversation and memory management via RedisHelper class. Stores conversation history as sorted sets with timestamp-based scoring, provides CRUD operations for conversations (add, get, delete, rate, name), handles soft deletion with recovery support, implements entity-based memory for document-specific Q&A context storage, and maintains separate namespaces for active/deleted/disabled conversations. Critical for stateful conversation management and context persistence. |
| `sfHelper.py` | Snowflake status tracking integration with Snowflake class managing database connection and status updates. Authenticates using Vault credentials, provides phase-specific status functions for extraction and generation (start, complete, failed), implements audit trail with sf_update_history, and fetches metadata for email notifications. Used in process_document_v2 pipeline for questionnaire processing observability. |
| `rico_sf_helper.py` | RICO-specific Snowflake integration with RicoSnowflake class providing OAuth2 authentication and RICO schema access. Supports dual authentication modes: OAuth2 with JWT verification (Okta token exchange, PyJWKClient signature validation) for production and direct credentials for local development. Connects to RICO schema with dedicated warehouse/role. Provides RICO-specific status tracking functions (rico_sf_ext_start, rico_sf_gen_start, rico_sf_ext_complete, rico_sf_gen_complete, rico_sf_ext_failed, rico_sf_gen_failed) targeting RICO_QUESTIONNAIRE_SUBMISSIONS table. Implements rico_sf_get_status_ids for status transitions, rico_sf_update_history for audit trail in RICO_SUBMISSION_STATUS_HISTORY, rico_sf_fetch_email for submitter notification, and rico_sf_insert_output_artifact for tracking completed outputs in RICO_SUBMISSION_ARTIFACT. Used exclusively by rico_process_document endpoint. |

### Services (`src/services/`)

| File | Description |
|------|-------------|
| `chains.py` | LangChain orchestration with Chains class providing LLM interaction patterns. Initializes AWS Bedrock ChatBedrock instances, implements question_answer method with custom prompt templates including conversation history and security instructions, provides document formatting helpers, and implements question extraction from uploaded files with specialized Excel handling. Core orchestration layer bridging LangChain abstractions and AWS Bedrock runtime. |
| `email_notification.py` | SMTP email notification service with HTML templating. Implements send_notification_email async function that fetches metadata from Snowflake, renders Jinja2 HTML template with context variables, and sends email via SMTP with TLS encryption and proper MIME headers. Used in process_document_v2 to notify users when questionnaire processing completes. |
| `model.py` | RAG orchestration with three core classes: QueryEngine (retrieval and query execution with wiki-only citation support), RetrievalAugmentedRunner (stateless RAG wrapper), and Chat (stateful conversation manager). QueryEngine constructs EnsembleRetriever combining BM25 and vector retrievers, executes full RAG pipeline with conversation history support, sorts and filters documents by relevance and faithfulness scores, extracts wiki-only KB metadata for source attribution, and applies citations selectively to wiki documents only. Chat class manages conversation lifecycle, loads/saves conversation history from Redis, handles text and multiple_choice questions with specialized prompts, processes questions in parallel, and integrates with evaluation system. Central orchestration layer coordinating retrieval, LLM inference, memory, citation injection, and conversation state. |

### Utilities (`src/utils/`)

| File | Description |
|------|-------------|
| `__init__.py` | Python package initializer |
| `citations.py` | Intelligent citation injection using LLM to determine source attribution for wiki documents only. Implements inject_citations async function that checks for wiki sources using filename metadata detection, formats top 3 sources with numbered markers, prompts Claude to analyze which answer lines are supported by which sources with maximum 2 citations per line, parses LLM response, and applies citation markers inline using bracket notation. Skips citation injection entirely if no wiki documents are present in sources. Used in process_document_v2 and chat endpoint for text answers to improve trustworthiness while maintaining focused citations from Confluence wiki knowledge base. |
| `ensemble_retriever.py` | Custom EnsembleRetriever class extending LangChain BaseRetriever for hybrid search. Combines multiple retriever instances (BM25 and vector) running searches in parallel, merges results preserving relevance scores, provides sync and async retrieval methods, and enables sophisticated retrieval strategies. Critical component providing best-of-both-worlds retrieval combining keyword precision with semantic understanding. |
| `eval.py` | Comprehensive answer quality evaluation system with confidence scoring, faithfulness analysis, and wiki-filtered KB metadata extraction. Implements eval_reason as primary entry point returning confidence_score (0-100), reason_code, user_message, and faithfulness_scores. Calculates confidence using answer_relevancy and faithfulness boost, provides filtering and sorting utilities for retrieved documents by relevance and faithfulness scores, extracts knowledge base metadata with S3 path deduplication and optional wiki-only filtering to support selective citation of Confluence wiki sources. Includes _is_wiki_document helper that detects wiki documents by checking for "wiki" in filename metadata. Central to answer quality assurance, user trust building, and intelligent source attribution for citation system. |
| `Ext_prompt2.py` | Full document extraction prompt template for comprehensive question identification from lengthy documents. Provides detailed instructions to identify all questions, group related questions, classify question types, extract choice options, and return structured JSON format. Used for standard document processing. |
| `extraction_prompt.py` | Advanced question extraction prompt with grouping, type detection, and few-shot examples. Instructs LLM to analyze document structure, identify question groups, detect question types automatically, extract choices with labels, handle nested sub-questions, and includes examples demonstrating expected output. Used as primary extraction prompt for complex questionnaires. |
| `format_response.py` | Response formatting utilities for standardized API output. Provides functions to format different question types with consistent structure, adds metadata fields, normalizes error responses, handles encoding, and ensures JSON serialization compatibility. |
| `helper.py` | Input validation and document loading utilities providing critical security and data processing. Implements input_sanitize removing malicious patterns and prompt injection markers, provides allowed_file validating extensions against whitelist, and implements load_document with factory pattern dispatching to appropriate loaders (PDF, DOCX, Excel, TXT). Central utility for secure input handling and multi-format document ingestion. |
| `logging_helper.py` | Centralized logging configuration with setup_logging function providing production-ready logging infrastructure. Creates log directory, configures rotating file handler with size-based rotation, adds console handler, sets format with timestamp/level/module/message, and disables noisy third-party loggers. Invoked at application startup. |
| `process_docs_prompts.py` | Specialized prompts for document processing question answering. Contains TEXT_ANSWER_PROMPT for open-ended questions and MULTIPLE_CHOICE_PROMPT for option-based questions. Both prompts emphasize grounding in retrieved context, admitting knowledge gaps, and avoiding speculation. Used by Chat.get_response_by_type. |
| `prompts.py` | Core chat Q&A prompt template for conversational retrieval. Defines CHAT_PROMPT with system instructions to answer using knowledge base context, incorporate conversation history, admit knowledge gaps, resist prompt injection attempts, and maintain focus on answering questions. Includes placeholders for context, chat_history, and question. Security-hardened with injection resistance instructions. |
| `response_handler.py` | HTTP response factory with ResponseHandler class providing static methods for standardized API responses. Implements methods for 400/404/500/401 errors and 200 success responses. All methods return FastAPI JSONResponse with consistent CORS headers, proper Content-Type, and error message structure. Used throughout routes for all endpoint responses. |
| `short_ext_prompt.py` | Lightweight extraction prompt optimized for Excel sheets and simple tabular data. Provides brief instructions to identify questions quickly, extract choices, return minimal JSON structure, skip grouping logic, and prioritize speed over comprehensiveness. Used by Chains._process_excel for sheet-by-sheet processing. |

### Templates (`templates/`)

| File | Description |
|------|-------------|
| `email_template.html` | Jinja2 HTML email template for questionnaire completion notifications used by process_document_v2 endpoint. Styled responsive design displays submission_id, document_name, and timestamp with call-to-action link. Renders correctly across email clients with mobile viewport support. Template variables: {{submission_id}}, {{document_name}}, {{timestamp}}. Rendered by email_notification.py. |
| `rico_email_template.html` | Jinja2 HTML email template for RICO questionnaire notifications used by rico_process_document endpoint. Features dark navbar with "Risk and Compliance" branding, displays document_name in notification body. Template variable: {{document_name}}. Simpler design than standard template, focused on RICO-specific branding. Rendered by email_notification.py with template_name parameter. |

### Tests (`tests/`)

Comprehensive test suite with 100+ test files providing unit tests, integration tests, and mock objects for all major components:

| Category | Coverage |
|----------|----------|
| **Authentication Tests** (`tests/auth/`) | Tests for AWS session management, security middleware headers, Vault API integration, and OAuth2 token generation with Redis caching. Validates credential fetching, token refresh logic, and error handling. |
| **Batch Job Tests** (`tests/batch/`) | Tests for chat backup job including multiprocessing behavior, S3 upload verification, date range parsing, partial vs full backup logic, dry-run mode, and error handling. Includes validate_chat_backup.py for post-backup validation. |
| **Database Helper Tests** (`tests/db/`) | Tests for OpenSearch client creation, index management, vector/BM25 retrievers, Redis conversation CRUD operations, memory management, Snowflake status updates, and connection handling. Uses extensive mocking to avoid external dependencies. |
| **Mock Objects** (`tests/mocks/`) | Reusable mock implementations for AWS services (aws_mock.py), Redis operations (redis_mock.py), Snowflake queries (snowflake_mock.py), and Vault API (vault_mock.py). Enables isolated unit testing without external service dependencies. |
| **Model Tests** (`tests/models/`) | Pydantic validation tests for request/response models ensuring type safety, required field enforcement, default value behavior, and serialization correctness. |
| **Route Tests** (`tests/routes/`) | End-to-end API endpoint tests using FastAPI TestClient. Validates request validation, response format, status codes, error handling, CORS headers, and business logic for all routes (chat, user, extraction, process_document, process_document_v2, rico_process_document). Includes integration with mocked services and RICO-specific OAuth/Snowflake connection testing. |
| **Service Tests** (`tests/services/`) | Tests for LangChain chains (Q&A and extraction), email notification delivery, query engine retrieval, RAG runner execution, and Chat class conversation management. Validates async behavior, error handling, and integration patterns. |
| **Utility Tests** (`tests/utils/`) | Tests for citation injection, ensemble retriever merging, evaluation scoring (confidence, faithfulness, relevancy), response formatting, input sanitization, document loading, logging configuration, and prompt rendering. Ensures utility functions handle edge cases correctly. |
| **Test Infrastructure** | conftest.py files provide pytest fixtures for common test dependencies (clients, mocks, sample data). helpers.py contains shared test utilities. Test execution via pytest with coverage reporting, parametrized tests for multiple scenarios, async test support with pytest-asyncio, and CI/CD integration. |

Test suite ensures code correctness, prevents regressions, validates security controls, documents expected behavior, and enables confident refactoring. Run with `pytest tests/` for full suite or `pytest tests/routes/` for specific category.

---

## Function Details

### `main.py`

#### Functions

**`get_health()`**
- Arguments: None
- Returns: JSON response with "Healthy end point" message
- Description: Health check endpoint for monitoring service availability

---

### `models/chat.py`

#### Classes

**`ChatModel(BaseModel)`**
- Fields:
  - `user_prompt: str` - User's input question
  - `user_id: Optional[str]` - User identifier (default: "test_user")
  - `conversation_id: Optional[str]` - Conversation identifier (default: None)
  - `chat_type: str` - Type of chat (default: "cto")
- Description: Pydantic model for chat requests

---

### `models/process_document.py`

#### Classes

**`QuestionItem(BaseModel)`**
- Fields:
  - `question: str` - Question text
  - `question_type: Optional[Literal["text", "multiple_choice"]]` - Question type (default: "text")
  - `choices: Optional[List[str]]` - Multiple choice options (default: None)
- Description: Model for individual questions in document processing

**`DocumentRequest(BaseModel)`**
- Fields:
  - `questions: List[QuestionItem]` - List of questions to process
- Description: Model for document processing request

---

### `models/users.py`

#### Classes

**`ConversationModel(BaseModel)`**
- Fields:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Description: Base model for conversation operations

**`GetConversationModel(ConversationModel)`**
- Fields:
  - `conversation_id: Optional[str]` - Conversation identifier (default: None)
  - `chat_type: str` - Type of chat (default: "cto")
- Description: Model for retrieving conversations

**`RateMessageRequest(BaseModel)`**
- Fields:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
  - `msg_index: int` - Message index to rate
  - `rating: int` - Rating value (default: 0)
  - `comment: str` - Optional comment (default: "")
- Description: Model for rating messages

**`NameConversationRequest(BaseModel)`**
- Fields:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `name: str` - Conversation name
- Description: Model for naming conversations

**`DeleteConversationRequest(BaseModel)`**
- Fields:
  - `user_id: str` - User identifier
  - `conversation_id: Optional[str]` - Conversation identifier (default: "")
  - `chat_type: str` - Type of chat (default: "cto")
- Description: Model for deleting conversations

---

### `routes/chat.py`

#### Functions

**`chat_endpoint(request: ChatModel)`** (async)
- Arguments:
  - `request: ChatModel` - Chat request with user prompt and conversation details
- Returns: JSON response with conversation_id, question, and answer
- Description: Main chat endpoint that processes user queries with conversation context
- Features:
  - Generates conversation_id if not provided
  - Updates LLMOps trace with user and session info
  - Sanitizes input
  - Retrieves answer using RAG
  - Returns 400 for bad requests, 500 for server errors

---

### `routes/user.py`

#### Functions

**`get_conversations(request: GetConversationModel)`** (async)
- Arguments:
  - `request: GetConversationModel` - Request with user_id, optional conversation_id, and chat_type
- Returns: JSON response with list of conversations
- Description: Retrieves one or all conversations for a user

**`name_conversation(request: NameConversationRequest)`** (async)
- Arguments:
  - `request: NameConversationRequest` - Request with user_id, conversation_id, and name
- Returns: JSON response with success/failure message
- Description: Updates the name of a conversation

**`rate_message(request: RateMessageRequest)`** (async)
- Arguments:
  - `request: RateMessageRequest` - Request with user_id, conversation_id, msg_index, rating, and comment
- Returns: JSON response with success message
- Description: Updates rating and comment for a specific message

**`delete_conversation(request: DeleteConversationRequest)`** (async)
- Arguments:
  - `request: DeleteConversationRequest` - Request with user_id, conversation_id (or "all"), and chat_type
- Returns: JSON response with success status
- Description: Deletes one or all conversations for a user

---

### `routes/extraction.py`

#### Functions

**`extraction_endpoint(file: UploadFile)`** (async)
- Arguments:
  - `file: UploadFile` - Uploaded file (PDF, DOCX, XLSX, XLS, TXT)
- Returns: JSON response with extracted questions
- Description: Extracts questions from uploaded documents using LLM
- Features:
  - Validates file type
  - Creates temporary file
  - Loads document content
  - Extracts questions using LangChain
  - Returns structured JSON with questions

---

### `routes/process_document.py`

#### Functions

**`process_document_endpoint(request: DocumentRequest)`** (async)
- Arguments:
  - `request: DocumentRequest` - Request with list of questions
- Returns: JSON response with answers for all questions
- Description: Processes questions against knowledge base (v1 endpoint)
- Features:
  - Creates chat instance
  - Processes questions in parallel
  - Returns results with status codes

---

### `routes/process_document_v2.py`

#### Functions

**`process_document(request: ProcessDocumentRequest, background_tasks: BackgroundTasks)`** (async)
- Arguments:
  - `request: ProcessDocumentRequest` - Request with s3_path and submission_id
  - `background_tasks: BackgroundTasks` - FastAPI background tasks
- Returns: JSON response with output_s3_path
- Description: Enhanced document processing with S3 integration (v2 endpoint)
- Features:
  - Downloads file from S3
  - Creates placeholder output file
  - Starts background processing
  - Returns immediately with output path

**`process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id, retry_from_generation=False, extracted_questions=None)`**
- Arguments:
  - `temp_file_path: str` - Path to temporary file
  - `bucket: str` - S3 bucket name
  - `output_s3_path: str` - S3 output path
  - `entity_key: str` - Entity identifier for memory
  - `submission_id: int` - Snowflake submission ID
  - `retry_from_generation: bool` - Whether to retry from generation phase (default: False)
  - `extracted_questions: dict` - Pre-extracted questions for retry (default: None)
- Returns: None (uploads to S3)
- Description: Background task for LLM processing with retry logic
- Features:
  - Extracts questions from document (or loads from backup on retry)
  - Updates Snowflake status at each phase
  - Processes questions with retrieval and evaluation
  - Calculates confidence scores and faithfulness
  - Injects citations for text answers
  - Stores Q&A in Redis memory
  - Uploads results to S3
  - Sends email notification
  - Implements retry logic for generation failures

**`sanitize(text: str)`**
- Arguments:
  - `text: str` - Text to sanitize
- Returns: Cleaned text string
- Description: Removes XML tags and normalizes whitespace

---

### `routes/rico_process_document.py`

#### Functions

**`rico_process_document(request: ProcessDocumentRequest, background_tasks: BackgroundTasks)`** (async)
- Arguments:
  - `request: ProcessDocumentRequest` - Request with s3_path and submission_id
  - `background_tasks: BackgroundTasks` - FastAPI background tasks
- Returns: JSON response with output_s3_path
- Description: RICO questionnaire processing endpoint with OAuth authentication and RICO schema
- Features:
  - Downloads file from S3
  - Creates placeholder output in /output/ path
  - Starts background processing with RICO connection
  - Returns immediately with output path

**`process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id, retry_from_generation=False, extracted_questions=None)`**
- Arguments:
  - `temp_file_path: str` - Path to temporary file
  - `bucket: str` - S3 bucket name
  - `output_s3_path: str` - S3 output path
  - `entity_key: str` - Entity identifier for Redis memory
  - `submission_id: int` - RICO submission ID
  - `retry_from_generation: bool` - Whether to retry from generation phase (default: False)
  - `extracted_questions: dict` - Pre-extracted questions for retry (default: None)
- Returns: None (uploads to S3 and updates RICO tables)
- Description: Background RICO processing task with retry logic and OAuth connection
- Features:
  - Creates RicoSnowflake connection with OAuth2/JWT
  - Extracts questions and saves backup for retry
  - Updates RICO_QUESTIONNAIRE_SUBMISSIONS status via rico_sf_helper functions
  - Tracks status transitions in RICO_SUBMISSION_STATUS_HISTORY
  - Processes questions with retrieval, evaluation, and confidence scoring
  - Filters documents by faithfulness (min=6)
  - Uses Redis entity memory (last 3 Q&A pairs per document)
  - Uploads results to S3
  - Inserts artifact record in RICO_SUBMISSION_ARTIFACT
  - Sends email via rico_email_template.html
  - Implements retry from generation phase on failure

**`_process_llm_and_upload(..., rico_sf_connection=None)`**
- Arguments: Same as process_llm_and_upload plus rico_sf_connection
- Returns: None
- Description: Internal implementation with explicit connection management for retry logic

**`sanitize(text: str)`**
- Arguments:
  - `text: str` - Text to sanitize
- Returns: Cleaned text string
- Description: Removes XML/followup tags and normalizes whitespace

---

### `src/auth/aws.py`

#### Classes

**`AWSClass`**

##### Methods

**`__init__()`**
- Arguments: None
- Description: Initializes AWS session with region and timeout configuration

**`get_credentials()`**
- Arguments: None
- Returns: AWS credentials object
- Description: Returns AWS credentials from session

**`get_bedrock_client()`**
- Arguments: None
- Returns: Bedrock runtime client
- Description: Creates Bedrock client for LLM operations

**`get_s3_client()`**
- Arguments: None
- Returns: S3 client
- Description: Creates S3 client with SSL disabled and retries

**`get_s3_resource()`**
- Arguments: None
- Returns: S3 resource
- Description: Creates S3 resource for object operations

**`get_awsauth(service: str)`**
- Arguments:
  - `service: str` - AWS service name (e.g., "es" for OpenSearch)
- Returns: AWS4Auth object
- Description: Creates AWS signature authentication for service

**`get_base64_auth()`**
- Arguments: None
- Returns: Base64-encoded auth string
- Description: Encodes AWS credentials as base64 for Vault authentication

**`get_boto3_session()`**
- Arguments: None
- Returns: boto3 Session object
- Description: Returns the boto3 session instance

---

### `src/auth/middleware.py`

#### Classes

**`SecurityHeadersMiddleware(BaseHTTPMiddleware)`**

##### Methods

**`dispatch(request, call_next)`** (async)
- Arguments:
  - `request` - HTTP request
  - `call_next` - Next middleware function
- Returns: HTTP response with security headers
- Description: Adds security headers to all responses
- Headers Added:
  - Strict-Transport-Security
  - X-Content-Type-Options
  - Content-Security-Policy
  - X-Frame-Options
  - Referrer-Policy
  - X-XSS-Protection
  - X-Download-Options
  - X-Permitted-Cross-Domain-Policies

---

### `src/auth/token_generator.py`

#### Classes

**`GenerateToken`**

##### Methods

**`__init__()`**
- Arguments: None
- Description: Initializes with token URL and Redis helper

**`generate_access_token(app_id: str, vault_path: str)`**
- Arguments:
  - `app_id: str` - Application identifier
  - `vault_path: str` - Vault path for credentials
- Returns: Access token string
- Description: Fetches credentials from Vault and requests OAuth2 token
- Features:
  - Retrieves client credentials from Vault
  - Requests token from OAuth2 endpoint
  - Caches token in Redis with TTL
  - Handles errors and timeouts

**`get_app_access_token(app_id: str, vault_path: str)`**
- Arguments:
  - `app_id: str` - Application identifier
  - `vault_path: str` - Vault path for credentials
- Returns: Cached or new access token
- Description: Retrieves token from Redis cache or generates new one
- Features:
  - Checks Redis cache first
  - Falls back to token generation
  - Handles cache misses

---

### `src/auth/vaultapi.py`

#### Classes

**`VaultApi`**

##### Methods

**`__init__(aws_class=AWSClass())`**
- Arguments:
  - `aws_class: AWSClass` - AWS helper instance (default: new AWSClass())
- Description: Initializes Vault API client with AWS authentication headers

**`get_kv(path=None)`**
- Arguments:
  - `path: str` - Vault key-value path (default: None)
- Returns: requests.Response object
- Description: Retrieves secrets from Vault using AWS credentials
- Features:
  - Uses X-Vault-Auth header with base64 AWS credentials
  - Supports key-value path parameter

---

### `src/batch/chat_backup.py`

#### Functions

**`check_partial_and_get_date_range()`**
- Arguments: None
- Returns: Tuple of (is_partial: bool, start_date: str, end_date: str)
- Description: Determines backup type and date range from environment variables
- Features:
  - Defaults to yesterday for partial backups
  - Validates date format and range
  - Supports full backups with date range

**`backup_conversation_history_to_s3(redis_helper, user_id, chat_type, conversations, s3_backup_directory, partial, s3_client, bucket_name)`**
- Arguments:
  - `redis_helper: RedisHelper` - Redis client instance
  - `user_id: str` - User identifier
  - `chat_type: str` - Type of chat
  - `conversations: list` - List of conversation tuples
  - `s3_backup_directory: str` - Base S3 directory
  - `partial: bool` - Whether partial backup
  - `s3_client` - S3 client
  - `bucket_name: str` - S3 bucket name
- Returns: List of uploaded S3 paths
- Description: Backs up conversations to S3 with metadata
- Features:
  - Retrieves active, deleted, and disabled conversations
  - Creates structured JSON with metadata
  - Uploads to S3 with date-based partitioning
  - Handles errors gracefully

**`backup_and_collect_user_conversations(user_tuple, s3_backup_directory, start_time, end_time, partial, bucket_name, dry_run=False)`**
- Arguments:
  - `user_tuple: tuple` - (user_id, chat_type)
  - `s3_backup_directory: str` - Base S3 directory
  - `start_time: int` - Start timestamp
  - `end_time: int` - End timestamp
  - `partial: bool` - Whether partial backup
  - `bucket_name: str` - S3 bucket name
  - `dry_run: bool` - Whether to skip upload (default: False)
- Returns: List of backed up conversation IDs or paths
- Description: Backs up all conversations for a single user
- Features:
  - Queries Redis for conversations in time range
  - Supports dry-run mode
  - Returns paths or conversation IDs

**`main()`**
- Arguments: None
- Returns: Boolean indicating success
- Description: Main entry point for backup job
- Features:
  - Scans Redis for all users
  - Uses multiprocessing for parallel backup
  - Supports command-line arguments (bucket, dry-run)
  - Reports summary statistics

---

### `src/config/config.py`

#### Functions

**`load_properties_configuration_file()`**
- Arguments: None
- Returns: Dictionary of environment variables
- Description: Loads configuration from environment or properties file
- Features:
  - Checks environment variables first
  - Falls back to env.properties file
  - Parses key-value pairs
  - Skips comments and empty lines

#### Module-level Variables

Configuration variables extracted from environment (includes AWS region, OpenSearch, Bedrock, Redis, Snowflake, SMTP, and LLMOps settings)

---

### `src/db/osHelper.py`

#### Classes

**`OSRetriver(BaseRetriever)`**

Custom OpenSearch retriever with configurable query function and field mapping.

##### Methods

**`__init__(**kwargs)`**
- Arguments: Keyword arguments for parent class
- Description: Initializes custom OpenSearch retriever

**`_get_relevant_documents(query: str, run_manager)`**
- Arguments:
  - `query: str` - Search query
  - `run_manager: CallbackManagerForRetrieverRun` - Callback manager
- Returns: List of Document objects
- Description: Retrieves documents from OpenSearch with relevance scores

**`_single_field_mapper(hit)`**
- Arguments:
  - `hit: dict` - OpenSearch hit
- Returns: Document object
- Description: Maps single-field OpenSearch result to Document

**`_multi_field_mapper(hit)`**
- Arguments:
  - `hit: dict` - OpenSearch hit
- Returns: Document object
- Description: Maps multi-field OpenSearch result to Document

**`OpenSearchHelper`**

Helper class for OpenSearch operations including index management and query building.

##### Methods

**`__init__(embedding_function=None, index_name=config.index_name)`**
- Arguments:
  - `embedding_function` - Embedding function (default: None)
  - `index_name: str` - OpenSearch index name
- Description: Initializes OpenSearch helper

**`os_client()`**
- Arguments: None
- Returns: OpenSearch client
- Description: Creates OpenSearch client with AWS authentication

**`load_db(docs=[])`**
- Arguments:
  - `docs: list` - List of documents to load
- Returns: OpenSearchVectorSearch object
- Description: Loads documents into OpenSearch

**`check_if_index_exists(index_name: str)`**
- Arguments:
  - `index_name: str` - Index name
- Returns: Boolean
- Description: Checks if index exists

**`get_db()`**
- Arguments: None
- Returns: OpenSearchVectorSearch object
- Description: Returns OpenSearch vector store client

**`bm25_query(search_query: str, size: int = 4)`**
- Arguments:
  - `search_query: str` - Search query
  - `size: int` - Number of results
- Returns: OpenSearch query dictionary
- Description: Builds BM25 keyword search query

**`extract_vector_query(search_query: str, size: int = 4, space_type: str = "cosinesimil")`**
- Arguments:
  - `search_query: str` - Search query
  - `size: int` - Number of results
  - `space_type: str` - Distance metric
- Returns: OpenSearch query dictionary
- Description: Builds vector similarity search query

---

### `src/db/redisHelper.py`

#### Classes

**`RedisHelper`**

Redis client wrapper for conversation management, memory, and caching.

##### Methods

**`__init__(aws_class=AWSClass())`**
- Arguments:
  - `aws_class: AWSClass` - AWS helper instance
- Description: Initializes Redis client with Vault or environment password

**`get_client()`**
- Arguments: None
- Returns: Redis client
- Description: Returns the Redis client instance

**`add_conversation(user_id, conversation_id, user_msg, bot_msg, chat_type, ts=None)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `user_msg: str` - User message
  - `bot_msg: str` - Bot response
  - `chat_type: str` - Type of chat
  - `ts: float` - Timestamp (default: current time)
- Returns: None
- Description: Adds message pair to conversation

**`get_conversation(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Returns: List of message dictionaries
- Description: Retrieves full conversation history

**`get_conversation_name(user_id, conversation_id)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
- Returns: Conversation name string
- Description: Retrieves conversation name

**`name_conversation(user_id, conversation_id, name)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `name: str` - New name
- Returns: Boolean indicating success
- Description: Updates conversation name

**`get_user_conversations(user_id, chat_type, conversation_ids=None)`**
- Arguments:
  - `user_id: str` - User identifier
  - `chat_type: str` - Type of chat
  - `conversation_ids: list` - Specific conversation IDs (default: None = all)
- Returns: List of conversation dictionaries
- Description: Retrieves one or all conversations for a user

**`rate_msg(user_id, conversation_id, chat_type, msg_index, rating=0, comment="")`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
  - `msg_index: int` - Message index
  - `rating: int` - Rating value
  - `comment: str` - Comment text
- Returns: Boolean indicating success
- Description: Updates rating and comment for a message

**`del_conversation(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Returns: Boolean indicating success
- Description: Marks conversation as deleted

**`del_all_conversations(user_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `chat_type: str` - Type of chat
- Returns: List of deleted conversations
- Description: Deletes all conversations for a user

**`get_deleted_conversation(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Returns: List of message dictionaries
- Description: Retrieves deleted conversation history

**`get_conversation_recent(user_id, conversation_id, chat_type, n=5)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
  - `n: int` - Number of recent messages
- Returns: List of recent message dictionaries
- Description: Retrieves last N messages

**`get_disabled_conversation(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Returns: List of message dictionaries
- Description: Retrieves disabled conversation history

**`disable_conversation(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Returns: Boolean indicating success
- Description: Disables conversation

**`add_memory_entry(entity_id, question, answer, max_len=50, ts=None)`**
- Arguments:
  - `entity_id: str` - Entity identifier (e.g., S3 path)
  - `question: str` - Question text
  - `answer: str` - Answer text
  - `max_len: int` - Maximum entries to keep
  - `ts: float` - Timestamp (default: current time)
- Returns: None
- Description: Adds Q&A entry to entity memory

**`get_memory_recent(entity_id, n=3)`**
- Arguments:
  - `entity_id: str` - Entity identifier
  - `n: int` - Number of recent entries
- Returns: List of memory entry dictionaries
- Description: Retrieves last N memory entries

**`clear_memory(entity_id)`**
- Arguments:
  - `entity_id: str` - Entity identifier
- Returns: Number of deleted keys
- Description: Clears all memory entries

**`_flush()`**
- Arguments: None
- Returns: Boolean indicating success
- Description: Flushes entire Redis database (testing only)

---

### `src/db/sfHelper.py`

#### Classes

**`Snowflake`**

Snowflake connection manager with Vault credential support.

##### Methods

**`__init__(aws_class=AWSClass())`**
- Arguments:
  - `aws_class: AWSClass` - AWS helper instance
- Description: Initializes Snowflake connection

#### Functions

**`sf_ext_start(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Ext_Start"

**`sf_gen_start(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Gen_Start"

**`sf_ext_complete(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Ext_Complete"

**`sf_gen_complete(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Gen_Complete"

**`sf_ext_failed(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Ext_Failed"

**`sf_gen_failed(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Updates status to "AI_Gen_Failed"

**`sf_update_history(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Query results or None
- Description: Inserts status history record

**`sf_fetch_email(submission_id: int)`**
- Arguments:
  - `submission_id: int` - Submission ID
- Returns: Tuple of (file_name, email) or (None, None)
- Description: Fetches file name and submitter email

---

### `src/db/rico_sf_helper.py`

#### Classes

**`RicoSnowflake`**

RICO-specific Snowflake connection manager with OAuth2 authentication and RICO schema access.

##### Methods

**`__init__(aws_class=None)`**
- Arguments:
  - `aws_class: AWSClass` - AWS helper instance (default: None)
- Description: Initializes RICO Snowflake connection with dual authentication modes
- Features:
  - Local mode: Uses SF_USER and SF_PASSWORD from dev.env when ENVIRONMENT=local
  - Production mode: OAuth2 flow with Okta token exchange and JWT verification
  - OAuth process: Fetches client credentials from Vault → requests Okta token → verifies JWT signature with PyJWKClient → connects with oauth authenticator
  - Connects to RICO schema with dedicated warehouse and role
  - Validates JWT claims (audience, issuer, signature) before connection

#### Functions

**`_resolve_connection(connection)`**
- Arguments:
  - `connection` - Existing connection or None
- Returns: Tuple of (connection, owns_connection: bool)
- Description: Helper to create new connection if None, or reuse existing

**`rico_sf_get_status_ids(submission_id, status_code, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `status_code: str` - Target status code (e.g., "AI_EXT_START")
  - `connection` - Optional existing connection
- Returns: Tuple of (current_status_id, target_status_id)
- Description: Fetches current and target status IDs from RICO tables for status transitions

**`rico_sf_ext_start(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_EXT_START"

**`rico_sf_gen_start(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_GEN_START"

**`rico_sf_ext_complete(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_EXT_COMPLETE"

**`rico_sf_gen_complete(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_GEN_COMPLETE"

**`rico_sf_ext_failed(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_EXT_FAILED"

**`rico_sf_gen_failed(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Updates RICO submission status to "AI_GEN_FAILED"

**`rico_sf_update_history(submission_id, from_status_id, to_status_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `from_status_id: int` - Previous status ID
  - `to_status_id: int` - New status ID
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Inserts status transition record into RICO_SUBMISSION_STATUS_HISTORY with timestamp and submitter

**`rico_sf_fetch_email(submission_id, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `connection` - Optional existing connection
- Returns: Email string with @verisk.com domain or None
- Description: Fetches SUBMITTED_BY from RICO_QUESTIONNAIRE_SUBMISSIONS and ensures @verisk.com domain

**`rico_sf_insert_output_artifact(submission_id, file_name, s3_file_path, connection=None)`**
- Arguments:
  - `submission_id: int` - RICO submission ID
  - `file_name: str` - Output file name
  - `s3_file_path: str` - Full S3 path to output artifact
  - `connection` - Optional existing connection
- Returns: Row count or None on error
- Description: Inserts completed output artifact record into RICO_SUBMISSION_ARTIFACT with type='OUTPUT' and status='ACTIVE'

---

### `src/services/chains.py`

#### Classes

**`Chains`**

LangChain chain manager for Q&A and document extraction.

##### Methods

**`__init__()`**
- Arguments: None
- Description: Initializes LangChain chains with Bedrock models

**`format_docs(docs)`**
- Arguments:
  - `docs: list` - List of Document objects
- Returns: String with concatenated document content
- Description: Formats documents for LLM

**`question_answer(retriver_docs, question, memory, verbose=True)`**
- Arguments:
  - `retriver_docs: list` - Retrieved documents
  - `question: str` - User question
  - `memory: str` - Conversation history
  - `verbose: bool` - Include chat history
- Returns: Coroutine that resolves to answer string
- Description: Generates answer using RAG

**`extract_questions(input_text)`** (async)
- Arguments:
  - `input_text: str` - Document text
- Returns: JSON string with extracted questions
- Description: Extracts questions from text (deprecated)

**`extract_questions_from_document(document_file_path)`** (async)
- Arguments:
  - `document_file_path: str` - Path to document file
- Returns: JSON string with extracted questions
- Description: Extracts questions from document file

**`_process_excel(excel_path)`** (async)
- Arguments:
  - `excel_path: str` - Path to Excel file
- Returns: JSON string with extracted questions
- Description: Processes Excel file by sheets

**`_async_bedrock_converse(inferenceConfig, messages)`** (async)
- Arguments:
  - `inferenceConfig: dict` - Bedrock inference configuration
  - `messages: list` - Bedrock message format
- Returns: Bedrock response dictionary
- Description: Async wrapper for Bedrock converse API

---

### `src/services/email_notification.py`

#### Functions

**`send_notification_email(submission_id: int, email_id: str, document_name: str = "Document")`** (async)
- Arguments:
  - `submission_id: int` - Submission ID
  - `email_id: str` - Email address
  - `document_name: str` - Document name
- Returns: None
- Description: Sends HTML email notification

**`send_email_security_questionnair(toaddr, subject, content, body_type='html', fromaddr=from_addr, attachments=None, ccaddr=[])`**
- Arguments:
  - `toaddr: list` - Recipient email addresses
  - `subject: str` - Email subject
  - `content: str` - Email body
  - `body_type: str` - Content type
  - `fromaddr: str` - From address
  - `attachments: list` - Attachments
  - `ccaddr: list` - CC addresses
- Returns: None
- Description: Sends email via SMTP

---

### `src/services/model.py`

#### Classes

**`QueryEngine`**

Query engine with retrieval and RAG.

##### Methods

**`__init__(embedding_function)`**
- Arguments:
  - `embedding_function` - Embedding function
- Description: Initializes query engine

**`construct_retriever(size)`**
- Arguments:
  - `size: int` - Number of documents per retriever
- Returns: EnsembleRetriever
- Description: Creates hybrid retriever

**`retrieve_documents(query)`** (async)
- Arguments:
  - `query: str` - Search query
- Returns: List of Document objects
- Description: Retrieves documents

**`query(query, memory, verbose=True)`** (async)
- Arguments:
  - `query: str` - User question
  - `memory: str` - Chat history
  - `verbose: bool` - Include followup
- Returns: Dictionary with context, question, answer, knowledge_base, status_code
- Description: Executes full RAG query with wiki-only citation support
- Features:
  - Retrieves documents using ensemble retriever
  - Generates answer using LangChain
  - Sorts retrieved documents by relevance score
  - Filters documents by faithfulness (min_faithfulness=6)
  - Extracts KB metadata with wiki_only=True flag
  - Applies citations only if wiki sources are present
  - Always includes knowledge_base field (either with metadata or None)

**`RetrievalAugmentedRunner`**

RAG runner wrapper.

##### Methods

**`__init__()`**
- Arguments: None
- Description: Initializes RAG runner

**`__call__(query, memory, verbose=True)`** (async)
- Arguments:
  - `query: str` - User question
  - `memory: str` - Chat history
  - `verbose: bool` - Include followup
- Returns: Dictionary with query results
- Description: Callable interface for query execution

**`Chat`**

Chat manager with memory.

##### Methods

**`__init__(user_id, conversation_id, chat_type)`**
- Arguments:
  - `user_id: str` - User identifier
  - `conversation_id: str` - Conversation identifier
  - `chat_type: str` - Type of chat
- Description: Initializes chat instance

**`load_memory()`**
- Arguments: None
- Returns: Boolean indicating if conversation is valid
- Description: Loads conversation history from Redis

**`save_memory(question, answer)`**
- Arguments:
  - `question: str` - User question
  - `answer: str` - Bot answer
- Returns: None
- Description: Saves Q&A pair to Redis

**`converse(question, verbose=True)`** (async)
- Arguments:
  - `question: str` - User question
  - `verbose: bool` - Include chat history
- Returns: Dictionary with answer and status
- Description: Main conversation method

**`process_response(question, res)`**
- Arguments:
  - `question: str` - User question
  - `res: dict` - Raw response
- Returns: Cleaned response dictionary
- Description: Post-processes LLM response

**`get_response_by_type(qitem)`** (async)
- Arguments:
  - `qitem: QuestionItem` - Question item
- Returns: Dictionary with answer and metadata
- Description: Processes question based on type

**`process_docs(questions: list)`** (async)
- Arguments:
  - `questions: list` - List of QuestionItem objects
- Returns: List of answer dictionaries
- Description: Processes multiple questions in parallel

---

### `src/utils/citations.py`

#### Functions

**`_is_wiki_document(document)`**
- Arguments:
  - `document` - LangChain Document object
- Returns: Boolean
- Description: Checks if document is from Confluence wiki by looking for "wiki" in filename metadata

**`_has_wiki_sources(source_docs)`**
- Arguments:
  - `source_docs: list` - List of source documents
- Returns: Boolean
- Description: Checks if any source documents are from wiki

**`_document_name(document)`**
- Arguments:
  - `document` - Document object
- Returns: Document name string
- Description: Extracts document name from metadata

**`_format_sources(source_docs)`**
- Arguments:
  - `source_docs: list` - List of source documents
- Returns: Formatted source string
- Description: Formats top 3 sources with numbers

**`_parse_citation_decisions(citation_response, line_count, source_count)`**
- Arguments:
  - `citation_response: str` - LLM citation response
  - `line_count: int` - Number of answer lines
  - `source_count: int` - Number of sources
- Returns: Dictionary mapping line numbers to source lists (max 2 sources per line)
- Description: Parses citation decisions from LLM and limits to maximum 2 sources per line

**`_apply_citation_decisions(answer, decisions)`**
- Arguments:
  - `answer: str` - Original answer text
  - `decisions: dict` - Citation decisions
- Returns: Answer with citation markers
- Description: Applies citation markers to answer

**`inject_citations(query, answer, source_docs)`** (async)
- Arguments:
  - `query: str` - Original question
  - `answer: str` - Generated answer
  - `source_docs: list` - Source documents
- Returns: Answer with injected citations (wiki docs only) or original answer if no wiki sources
- Description: Uses LLM to determine and inject citations for wiki documents only. Checks for wiki sources first using _has_wiki_sources, skips citation injection entirely if no wiki documents present, limits citations to maximum 2 sources per line, and logs citation application results.

---

### `src/utils/ensemble_retriever.py`

#### Classes

**`EnsembleRetriever(BaseRetriever)`**

Ensemble retriever combining multiple retrievers.

##### Methods

**`_get_relevant_documents(query, run_manager)`**
- Arguments:
  - `query: str` - Search query
  - `run_manager` - Callback manager
- Returns: List of Document objects
- Description: Synchronous retrieval from all retrievers

**`_aget_relevant_documents(query, run_manager)`** (async)
- Arguments:
  - `query: str` - Search query
  - `run_manager` - Callback manager
- Returns: List of Document objects
- Description: Async retrieval from all retrievers

---

### `src/utils/eval.py`

#### Functions

**`add_faithfulness_to_docs(docs, faithfulness_scores)`**
- Arguments:
  - `docs: list` - List of documents
  - `faithfulness_scores: list` - Faithfulness scores
- Returns: Modified docs list
- Description: Adds faithfulness scores to metadata

**`filter_by_faithfulness(docs, min_faithfulness=6)`**
- Arguments:
  - `docs: list` - Documents with faithfulness scores
  - `min_faithfulness: int` - Threshold
- Returns: Filtered and sorted list
- Description: Filters high-contributing documents

**`sort_by_relevance_score(docs, size=7)`**
- Arguments:
  - `docs: list` - Documents from EnsembleRetriever
  - `size: int` - Documents per retriever
- Returns: Sorted copy of documents
- Description: Sorts documents by normalized relevance

**`_serialize_contexts(ret_contexts, max_total_length=None)`**
- Arguments:
  - `ret_contexts: list` - List of contexts
  - `max_total_length: int` - Legacy parameter
- Returns: String representation of list
- Description: Serializes contexts for API

**`eval_context_relevancy(query, ret_contexts)`**
- Arguments:
  - `query: str` - User query
  - `ret_contexts: list` - Retrieved contexts
- Returns: Context relevancy score or None
- Description: Evaluates context relevancy (deprecated)

**`eval_faithful_answer(query, ret_contexts, response)`**
- Arguments:
  - `query: str` - User query
  - `ret_contexts: list` - Retrieved contexts
  - `response: str` - Generated answer
- Returns: Tuple of (answer_relevancy, faithfulness) or (None, None)
- Description: Evaluates answer faithfulness (deprecated)

**`calculate_confidence_score(answer_relevancy_score, faithfulness_score=None)`**
- Arguments:
  - `answer_relevancy_score: float` - Answer relevancy (0-10)
  - `faithfulness_score: list` - Faithfulness scores
- Returns: Confidence score (0-100)
- Description: Calculates confidence score

**`determine_reason(confidence_score, answer, ...)`**
- Arguments: Multiple parameters for reason determination
- Returns: Reason string or None
- Description: Determines reason for confidence level

**`eval_reason(query, retrieval_context, llm_output)`**
- Arguments:
  - `query: str` - User question
  - `retrieval_context: list` - Retrieved documents
  - `llm_output: str` - Generated answer
- Returns: Tuple of (confidence_score, reason_code, user_message, faithfulness_scores)
- Description: Unified evaluation endpoint

**`extract_kb_filenames(retriever_response, max_docs=3)`**
- Arguments:
  - `retriever_response: list` - Retrieved documents
  - `max_docs: int` - Max filenames
- Returns: List of filenames or None
- Description: Extracts filenames (deprecated)

**`_is_wiki_document(metadata)`**
- Arguments:
  - `metadata: dict` - Document metadata dictionary
- Returns: Boolean
- Description: Checks if document is from Confluence wiki by looking for "wiki" in filename field. Primary indicator for wiki documents which have URLs containing "wiki" (e.g., https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/...)

**`extract_kb_metadata(retriever_response, max_docs=3, wiki_only=False)`**
- Arguments:
  - `retriever_response: list` - Retrieved documents
  - `max_docs: int` - Max documents (default: 3)
  - `wiki_only: bool` - If True, filter to return only wiki documents; if False, return all docs (default: False)
- Returns: List of unique metadata dicts with s3_path and filename, or None if no documents found
- Description: Extracts S3 paths and filenames from retrieved documents with deduplication by s3_path. When wiki_only=True, filters documents using _is_wiki_document helper to return only Confluence wiki sources. Prevents duplicate entries from same S3 document. Logs extraction results showing number of unique wiki or total KB metadata entries.

---

### `src/utils/helper.py`

#### Functions

**`input_sanitize(input)`**
- Arguments:
  - `input: str` - User input text
- Returns: Sanitized string
- Description: Sanitizes user input

**`allowed_file(filename)`**
- Arguments:
  - `filename: str` - File name
- Returns: Boolean
- Description: Validates file extension

**`load_document(file_path: str)`**
- Arguments:
  - `file_path: str` - Path to document
- Returns: List of Document objects
- Description: Loads document from file

---

### `src/utils/logging_helper.py`

#### Functions

**`setup_logging(log_dir="logs", log_level=logging.INFO)`**
- Arguments:
  - `log_dir: str` - Directory for logs
  - `log_level` - Logging level
- Returns: Configured logger instance
- Description: Sets up logging configuration

---

### `src/utils/response_handler.py`

#### Classes

**`ResponseHandler`**

Static response helper class.

##### Static Methods

**`create_invalid_response(error)`**
- Arguments:
  - `error` - Error message
- Returns: JSONResponse with status 400
- Description: Creates bad request response

**`create_not_found_response(error)`**
- Arguments:
  - `error` - Error message
- Returns: JSONResponse with status 404
- Description: Creates not found response

**`create_internal_server_error_response(error)`**
- Arguments:
  - `error` - Error message
- Returns: JSONResponse with status 500
- Description: Creates internal server error response

**`create_unauthorized_response(error)`**
- Arguments:
  - `error` - Error message
- Returns: JSONResponse with status 401
- Description: Creates unauthorized response

**`create_valid_response()`**
- Arguments: None
- Returns: JSONResponse with status 200
- Description: Creates success response

**`create_valid_response_with_body(data)`**
- Arguments:
  - `data` - Response data
- Returns: JSONResponse with status 200 and data
- Description: Creates success response with body

---

## Key Features

### Chat & Conversation Management
- Conversational Q&A with context awareness
- Conversation history stored in Redis
- Rating and feedback system
- Conversation naming and deletion

### Document Processing
- Question extraction from PDFs, Word docs, Excel sheets, and text files
- Batch question answering with parallel processing
- S3 integration for input/output
- Snowflake status tracking
- Email notifications on completion

### Retrieval Augmented Generation (RAG)
- Hybrid search (BM25 + vector embeddings)
- OpenSearch for document storage
- AWS Bedrock for LLM inference
- Guardrails for security and quality

### Answer Quality & Citations
- Confidence scoring (0-100)
- Faithfulness evaluation (context support)
- Answer relevancy scoring
- Intelligent reason determination
- Automatic citation injection with source markers (wiki documents only)
- Filtered knowledge base metadata with wiki-only option
- Document deduplication by S3 path

### Security & Observability
- Security headers middleware
- Prompt injection protection with salt
- Input sanitization
- HashiCorp Vault for secrets
- OAuth2 token caching
- LLMOps observability with traces

### Background Jobs
- Chat conversation backup to S3
- Multiprocessing for parallel operations
- Date-based partitioning
- Dry-run support

---

## Dependencies

Key external packages:
- FastAPI - Web framework
- LangChain - LLM orchestration
- LangSmith - LLM observability
- AWS SDK (boto3) - AWS service integration
- OpenSearch-py - Vector database client
- Redis - Conversation storage
- Snowflake - Status tracking
- Pydantic - Data validation
- Jinja2 - Email templates
- llmops_observability - Custom observability SDK

---

## Testing

Comprehensive test suite with unit tests, integration tests, mock objects for external services, and test fixtures in conftest.py files.

---

## Deployment

Deployed to AWS EKS with environment-based configuration, LoadBalancer for external access, and integration with AWS Bedrock, S3, OpenSearch, Redis, and Snowflake.

---

Generated on 2026-09-23
