import unittest
import sys
from langchain_core.prompts.chat import ChatPromptTemplate


class TestExtractionPrompt(unittest.TestCase):
    def test_question_extraction_prompt_structure(self):
        # Import after the shim
        from src.utils import extraction_prompt

        # Get the prompt
        prompt = extraction_prompt.QUESTION_EXTRACTION_PROMPT
        self.assertIsInstance(prompt, ChatPromptTemplate)

        # The messages should be two items: system and human templates
        msgs = prompt.messages
        self.assertEqual(len(msgs), 2)

        system_msg, human_msg = msgs
        # Basic content checks
        self.assertIn("expert question extraction assistant", str(system_msg).lower())
        # Ensure the human prompt contains the salt placeholder and JSON requirement 
        human_str = str(human_msg)
        self.assertIn("salt-{salt}", human_str)
        self.assertIn("return only a valid json array", human_str.lower())

