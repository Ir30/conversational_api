import sys
import types
from unittest.mock import Mock


langchain_aws_mod = types.ModuleType("langchain_aws")
langchain_aws_mod.ChatBedrock = Mock()
sys.modules.setdefault("langchain_aws", langchain_aws_mod)

langchain_core_mod = types.ModuleType("langchain_core")
langchain_core_output_parsers_mod = types.ModuleType("langchain_core.output_parsers")
langchain_core_prompts_mod = types.ModuleType("langchain_core.prompts")
langchain_core_prompts_chat_mod = types.ModuleType("langchain_core.prompts.chat")
langchain_core_output_parsers_mod.StrOutputParser = Mock()
langchain_core_prompts_chat_mod.ChatPromptTemplate = Mock()
langchain_core_mod.output_parsers = langchain_core_output_parsers_mod
langchain_core_mod.prompts = langchain_core_prompts_mod
langchain_core_prompts_mod.chat = langchain_core_prompts_chat_mod
sys.modules.setdefault("langchain_core", langchain_core_mod)
sys.modules.setdefault("langchain_core.output_parsers", langchain_core_output_parsers_mod)
sys.modules.setdefault("langchain_core.prompts", langchain_core_prompts_mod)
sys.modules.setdefault("langchain_core.prompts.chat", langchain_core_prompts_chat_mod)

from src.utils.citations import _apply_citation_decisions, _parse_citation_decisions


def test_parses_citation_decisions_inside_json_fence():
    response = "```json\n{\"citations\": [{\"line\": 2, \"sources\": [1, 2]}]}\n```"

    assert _parse_citation_decisions(response, line_count=3, source_count=3) == {2: [1, 2]}


def test_ignores_invalid_citation_lines_and_sources():
    response = """{
        "citations": [
            {"line": 0, "sources": [1]},
            {"line": 2, "sources": [4]},
            {"line": 3, "sources": [2, 2, 1]}
        ]
    }"""

    assert _parse_citation_decisions(response, line_count=3, source_count=3) == {3: [2, 1]}


def test_appends_citation_markers_without_changing_answer_text():
    answer = "Heading\nA supported claim.\nAn uncited claim."

    result = _apply_citation_decisions(answer, {2: [1, 3]})

    assert result == "Heading\nA supported claim.[1][3]\nAn uncited claim."