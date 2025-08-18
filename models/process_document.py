from typing import List
from pydantic import BaseModel

class DocumentQuestion(BaseModel):
    question: str

class DocumentRequest(BaseModel):
    questions: List[DocumentQuestion]