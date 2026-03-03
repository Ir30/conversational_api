"""
Test suite for models/process_document.py
Tests cover Pydantic model validation and serialization
"""

import pytest
from models.process_document import QuestionItem, DocumentRequest


class TestQuestionItem:
    """Test cases for QuestionItem model"""

    def test_question_item_minimal(self):
        """Test QuestionItem with only required field"""
        item = QuestionItem(question="What is AI?")
        assert item.question == "What is AI?"
        assert item.question_type == "text"
        assert item.choices is None

    def test_question_item_with_type(self):
        """Test QuestionItem with question_type specified"""
        item = QuestionItem(
            question="Choose an option",
            question_type="multiple_choice"
        )
        assert item.question == "Choose an option"
        assert item.question_type == "multiple_choice"
        assert item.choices is None

    def test_question_item_with_choices(self):
        """Test QuestionItem with multiple choice options"""
        choices = ["Option A", "Option B", "Option C"]
        item = QuestionItem(
            question="Which one?",
            question_type="multiple_choice",
            choices=choices
        )
        assert item.question == "Which one?"
        assert item.question_type == "multiple_choice"
        assert item.choices == choices
        assert len(item.choices) == 3

    def test_question_item_text_type_default(self):
        """Test that text type is default"""
        item = QuestionItem(question="Text question")
        assert item.question_type == "text"

    def test_question_item_with_empty_choices(self):
        """Test QuestionItem with empty choices list"""
        item = QuestionItem(
            question="Question?",
            question_type="multiple_choice",
            choices=[]
        )
        assert item.choices == []

    def test_question_item_long_question(self):
        """Test QuestionItem with long question text"""
        long_question = "A" * 1000
        item = QuestionItem(question=long_question)
        assert item.question == long_question
        assert len(item.question) == 1000

    def test_question_item_special_characters(self):
        """Test QuestionItem with special characters"""
        item = QuestionItem(
            question="What is <AI> & 'ML'?",
            choices=["Yes!", "No.", "Maybe?"]
        )
        assert item.question == "What is <AI> & 'ML'?"
        assert item.choices[0] == "Yes!"

    def test_question_item_unicode_text(self):
        """Test QuestionItem with unicode characters"""
        item = QuestionItem(
            question="What is 算法?",
            choices=["算法", "数据", "系统"]
        )
        assert item.question == "What is 算法?"
        assert "算法" in item.choices

    def test_question_item_dict_conversion(self):
        """Test QuestionItem dictionary conversion"""
        item = QuestionItem(
            question="Test?",
            question_type="text",
            choices=None
        )
        item_dict = item.model_dump()
        assert item_dict["question"] == "Test?"
        assert item_dict["question_type"] == "text"
        assert item_dict["choices"] is None

    def test_question_item_invalid_type(self):
        """Test QuestionItem with invalid question_type raises error"""
        with pytest.raises(ValueError):
            QuestionItem(
                question="Test?",
                question_type="invalid_type"
            )

    def test_question_item_json_serialization(self):
        """Test QuestionItem JSON serialization"""
        item = QuestionItem(
            question="What?",
            question_type="multiple_choice",
            choices=["A", "B"]
        )
        json_str = item.model_dump_json()
        assert "What?" in json_str
        assert "multiple_choice" in json_str

    def test_question_item_none_question_raises_error(self):
        """Test that None question raises validation error"""
        with pytest.raises(ValueError):
            QuestionItem(question=None)


class TestDocumentRequest:
    """Test cases for DocumentRequest model"""

    def test_document_request_single_question(self):
        """Test DocumentRequest with single question"""
        request = DocumentRequest(
            questions=[
                QuestionItem(question="What is AI?")
            ]
        )
        assert len(request.questions) == 1
        assert request.questions[0].question == "What is AI?"

    def test_document_request_multiple_questions(self):
        """Test DocumentRequest with multiple questions"""
        request = DocumentRequest(
            questions=[
                QuestionItem(question="Q1"),
                QuestionItem(question="Q2"),
                QuestionItem(question="Q3")
            ]
        )
        assert len(request.questions) == 3
        assert request.questions[0].question == "Q1"
        assert request.questions[2].question == "Q3"

    def test_document_request_mixed_question_types(self):
        """Test DocumentRequest with mixed question types"""
        request = DocumentRequest(
            questions=[
                QuestionItem(question="Text question", question_type="text"),
                QuestionItem(
                    question="Multiple choice",
                    question_type="multiple_choice",
                    choices=["A", "B"]
                )
            ]
        )
        assert len(request.questions) == 2
        assert request.questions[0].question_type == "text"
        assert request.questions[1].question_type == "multiple_choice"

    def test_document_request_empty_questions(self):
        """Test DocumentRequest with empty questions list"""
        request = DocumentRequest(questions=[])
        assert len(request.questions) == 0

    def test_document_request_dict_conversion(self):
        """Test DocumentRequest dictionary conversion"""
        request = DocumentRequest(
            questions=[
                QuestionItem(question="Q?", question_type="text")
            ]
        )
        request_dict = request.model_dump()
        assert "questions" in request_dict
        assert len(request_dict["questions"]) == 1

    def test_document_request_json_serialization(self):
        """Test DocumentRequest JSON serialization"""
        request = DocumentRequest(
            questions=[
                QuestionItem(question="Q1?"),
                QuestionItem(question="Q2?")
            ]
        )
        json_str = request.model_dump_json()
        assert "Q1?" in json_str
        assert "Q2?" in json_str

    def test_document_request_large_list(self):
        """Test DocumentRequest with large number of questions"""
        questions = [
            QuestionItem(question=f"Question {i}")
            for i in range(100)
        ]
        request = DocumentRequest(questions=questions)
        assert len(request.questions) == 100
        assert request.questions[99].question == "Question 99"

    def test_document_request_no_questions_raises_error(self):
        """Test that missing questions field raises error"""
        with pytest.raises(ValueError):
            DocumentRequest()

    def test_document_request_invalid_questions_type(self):
        """Test that non-list questions raises error"""
        with pytest.raises(ValueError):
            DocumentRequest(questions="not a list")

    def test_document_request_complex_structure(self):
        """Test DocumentRequest with complex nested structure"""
        request = DocumentRequest(
            questions=[
                QuestionItem(
                    question="What are the main components?",
                    question_type="multiple_choice",
                    choices=["A", "B", "C", "D", "E"]
                ),
                QuestionItem(
                    question="Explain your choice",
                    question_type="text"
                ),
                QuestionItem(
                    question="Rate the difficulty",
                    question_type="multiple_choice",
                    choices=["Easy", "Medium", "Hard"]
                )
            ]
        )
        assert len(request.questions) == 3
        assert len(request.questions[0].choices) == 5
