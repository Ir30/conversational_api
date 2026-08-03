# Chief Technology Officer Assistant - Conversational API

A FastAPI-based conversational AI assistant with document processing capabilities, powered by AWS Bedrock and LangChain.

## Prerequisites

- Python 3.10 or higher
- Access to AWS services (Bedrock, S3)
- OpenSearch cluster
- Redis instance
- Snowflake account

## Project Structure

```
├── main.py                          # FastAPI application entry point
├── requirements.txt                 # Python dependencies
├── models/                          # Pydantic data models
├── routes/                          # API endpoint definitions
│   ├── chat.py                      # Chat endpoints
│   ├── user.py                      # User/conversation endpoints
│   ├── extraction.py                # Document extraction
│   ├── process_document.py          # Document processing v1
│   └── process_document_v2.py       # Document processing v2 (S3)
├── src/
│   ├── auth/                        # Authentication & security (AWS, Vault, tokens)
│   ├── batch/                       # Background jobs (chat backup)
│   ├── config/                      # Configuration (env.properties, dev.env)
│   ├── db/                          # Database helpers (OpenSearch, Redis, Snowflake)
│   ├── services/                    # Business logic (LangChain, email)
│   └── utils/                       # Utilities (prompts, logging, helpers)
├── templates/                       # Email templates
└── tests/                           # Test suite
```

## Setup

1. **Clone the Repository**

```bash
git clone <repository-url>
cd chief.technology.officer.assistant.conversational.api
```

2. **Install Dependencies**

```bash
pip install -r requirements.txt
```

3. **Configure Environment**

For local development, uncomment these lines in `src/config/config.py`:

```python
from dotenv import load_dotenv
load_dotenv('./src/config/dev.env')
```

Then update `src/config/dev.env` with your configuration values.

For deployed environments, set all required environment variables (see `src/config/config.py`).

## Deployment

This application is deployed to AWS EKS.

Once deployed, access the application via the LoadBalancer URL provided by EKS.

## Local Development

1. **Start the Application**

```bash
python main.py
```

Or use uvicorn with auto-reload:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

2. **Access the Application**

- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

## API Endpoints

**Health Check**
- `GET /health` - API health status

**Chat**
- `POST /chat` - Send message to AI assistant
- `POST /getConversations` - Retrieve user conversations
- `POST /name_conversation` - Name a conversation
- `POST /rateMsg` - Rate a message
- `DELETE /conversation` - Delete conversation(s)

**Document Processing**
- `POST /extraction` - Extract questions from uploaded file (PDF, DOCX, XLSX, XLS)
- `POST /process_document` - Process questions against document context
- `POST /process_document_v2` - Enhanced processing with S3 integration

## Testing

```bash
pytest
```

With coverage:

```bash
pytest --cov=. --cov-report=html
```

## Custom OpenAPI

The OpenAPI schema can be accessed at:
- **Production**: http://\<load-balancer-url\>/docs
- **Local**: http://localhost:8000/docs

