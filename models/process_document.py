from typing import List, Literal, Optional
from pydantic import BaseModel

class QuestionItem(BaseModel):
    question: str
    question_type: Optional[Literal["text", "multiple_choice"]] = "text"
    choices: Optional[List[str]] = None  

class DocumentRequest(BaseModel):
    questions: List[QuestionItem]