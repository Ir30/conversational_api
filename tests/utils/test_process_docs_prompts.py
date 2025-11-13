"""Tests for process_docs_prompts.py format strings."""

import pytest
from src.utils.process_docs_prompts import MULTIPLE_CHOICE_PROMPT, TEXT_PROMPT


def test_multiple_choice_prompt_format():
    """Test that MULTIPLE_CHOICE_PROMPT can be formatted with question and choices."""
    test_question = "What color is the sky?"
    test_choices = ["Blue", "Red", "Green"]
    formatted = MULTIPLE_CHOICE_PROMPT.format(question=test_question, choices=test_choices)
    # Verify key elements are present
    assert test_question in formatted
    assert str(test_choices) in formatted
    assert "You are an expert assistant" in formatted
    assert "Do not add any explanation" in formatted


def test_text_prompt_format():
    """Test that TEXT_PROMPT can be formatted with a question."""
    test_question = "What is the capital of France?"
    formatted = TEXT_PROMPT.format(question=test_question)
    # Verify key elements are present
    assert test_question in formatted
    assert "You are an expert assistant" in formatted
    assert "Answer the following question" in formatted