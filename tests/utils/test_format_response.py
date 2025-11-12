import unittest
from src.utils.format_response import format_response_by_type

class TestFormatResponse(unittest.TestCase):
    def test_format_multiple_choice_response(self):
        """Test formatting a multiple choice question with choices"""
        question = "What is the capital of France?"
        answer = "Paris"
        choices = ["London", "Paris", "Berlin", "Madrid"]
        question_type = "multiple_choice"

        result = format_response_by_type(
            question=question,
            answer=answer,
            question_type=question_type,
            choices=choices
        )

        self.assertEqual(result["question"], question)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["type"], "multiple_choice")
        self.assertEqual(result["choices"], choices)
        self.assertEqual(len(result.keys()), 4)  # Should have exactly 4 keys

    def test_format_text_response(self):
        """Test formatting a text question without choices"""
        question = "Describe the process of photosynthesis."
        answer = "Photosynthesis is the process by which plants convert sunlight into energy."
        question_type = "text"

        result = format_response_by_type(
            question=question,
            answer=answer,
            question_type=question_type
        )

        self.assertEqual(result["question"], question)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["type"], "text")
        self.assertEqual(len(result.keys()), 3)  # Should have exactly 3 keys
        self.assertNotIn("choices", result)

    def test_multiple_choice_without_choices(self):
        """Test handling of multiple choice question when choices are not provided"""
        question = "Which color is the sky?"
        answer = "Blue"
        question_type = "multiple_choice"

        result = format_response_by_type(
            question=question,
            answer=answer,
            question_type=question_type,
            choices=None
        )

        # Should fall back to text format
        self.assertEqual(result["question"], question)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["type"], "text")
        self.assertEqual(len(result.keys()), 3)
        self.assertNotIn("choices", result)

    def test_with_empty_choices(self):
        """Test handling of multiple choice question with empty choices list"""
        question = "Which season is it?"
        answer = "Summer"
        question_type = "multiple_choice"
        choices = []

        result = format_response_by_type(
            question=question,
            answer=answer,
            question_type=question_type,
            choices=choices
        )

        # Empty choices list is treated as falsy, so it should default to text type
        self.assertEqual(result["question"], question)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["type"], "text")
        self.assertNotIn("choices", result)
        self.assertEqual(len(result.keys()), 3)

    def test_unknown_question_type(self):
        """Test handling of unknown question type"""
        question = "Test question?"
        answer = "Test answer"
        question_type = "unknown_type"

        result = format_response_by_type(
            question=question,
            answer=answer,
            question_type=question_type
        )

        # Should default to text format
        self.assertEqual(result["question"], question)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["type"], "text")
        self.assertEqual(len(result.keys()), 3)
        self.assertNotIn("choices", result)