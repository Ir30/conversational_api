import time
import re
import os
import tempfile
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader
)

def input_sanitize(input):
    sanitize = input
    sanitize = sanitize.strip()
    #keep alphanumeric characters, whitespace, and specified punctuation
    sanitize = re.sub(r'[^\w\s.,!?():;$&-]', '', sanitize)
    #reduce multiple consecutive punctuation marks to a single instance
    sanitize = re.sub(r'([.,!?():;-])\1+', r'\1', sanitize)
    #remove spaces
    sanitize = re.sub(r'\s+', ' ', sanitize)
    return sanitize

def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'pdf', 'docx', 'xlsx', 'xls', 'txt'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_document(file_path: str) -> str:
    """
    Loads a document from a file path based on extension.
    Supports PDF, DOCX, TXT, MSG. Uses UnstructuredExcelLoader for XLSX/XLS.
    Returns a list of Document objects.
    """
    _, file_extension = os.path.splitext(file_path.lower())
    print(file_extension)
    loader = None
    docs = []
    
    try:
        if file_extension == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
        elif file_extension == ".docx":
            loader = Docx2txtLoader(file_path)
            docs = loader.load()
        elif file_extension in [".xlsx", ".xls"]:
            loader = UnstructuredExcelLoader(
                file_path, 
                mode='elements',
                encoding="utf-8")
            docs = loader.load()
        elif file_extension == ".txt":
            # Simple text file - read as single document
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            docs = [Document(page_content=content, metadata={"source": file_path})]
        else:
            print(f"Warning: load_document called with unsupported extension: {file_extension}")
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
    return docs
