import pytest
from src.utils.format_response import format_response_by_type

def test_format_response_multiple_choice():
    """Test formatting multiple choice response."""
    question = "What is your favorite color?"
    answer = "Blue"
    choices = ["Red", "Blue", "Green"]
    
    result = format_response_by_type(
        question=question,
        answer=answer,
        question_type="multiple_choice",
        choices=choices
    )
    
    assert result == {
        'question': question,
        'choices': choices,
        'answer': answer,
        'type': 'multiple_choice'
    }

def test_format_response_text():
    """Test formatting text response."""
    question = "Describe your day."
    answer = "It was great!"
    
    result = format_response_by_type(
        question=question,
        answer=answer,
        question_type="text"
    )
    
    assert result == {
        'question': question,
        'answer': answer,
        'type': 'text'
    }

def test_format_response_multiple_choice_without_choices():
    """Test formatting multiple choice response without choices defaults to text."""
    question = "What is your favorite color?"
    answer = "Blue"
    
    result = format_response_by_type(
        question=question,
        answer=answer,
        question_type="multiple_choice"
    )
    
    assert result == {
        'question': question,
        'answer': answer,
        'type': 'text'
    }