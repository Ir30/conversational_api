import json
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

    def test_short_prompt_requires_strict_json_and_null_section_titles(self):
        from src.utils.short_ext_prompt import extraction_human_prompt

        requirements = (
            'use JSON null as the section title, never Python None or the string "null"',
            "Use strict JSON syntax: double-quoted strings, commas between fields and items, and null for missing section titles.",
            "Never output Python None, True, or False.",
            "Return ONLY the JSON array.",
        )
        for requirement in requirements:
            with self.subTest(requirement=requirement):
                self.assertIn(requirement, extraction_human_prompt)

    def test_short_prompt_formats_with_only_salt_variable(self):
        from src.utils.short_ext_prompt import extraction_human_prompt

        prompt = ChatPromptTemplate.from_messages([
            ("human", extraction_human_prompt),
        ])

        self.assertEqual(prompt.input_variables, ["salt"])
        rendered = prompt.format_messages(salt="test-salt")[0].content
        self.assertIn("<salt-test-salt>", rendered)
        self.assertIn("</salt-test-salt>", rendered)
        self.assertNotIn("{salt}", rendered)
        self.assertIn('"section_title": null', rendered)

    def test_short_prompt_missing_section_title_example_is_valid_json(self):
        from src.utils.short_ext_prompt import extraction_human_prompt

        rendered = extraction_human_prompt.format(salt="test-salt")
        text_example = rendered.split("1. Text question:", 1)[1].split(
            "2. Multiple choice:", 1
        )[0].strip()
        question = json.loads(text_example)

        self.assertIsNone(question["section_title"])
        self.assertEqual(question["question_type"], "text")
        self.assertEqual(question["question_label"], "1")
        self.assertIsInstance(question["question"], str)

