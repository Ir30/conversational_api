import json
import logging
import os
import re

from langchain_aws import ChatBedrock
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts.chat import ChatPromptTemplate

from src.auth.aws import AWSClass
from src.config import config


logger = logging.getLogger(__name__)


def _document_name(document):
    metadata = document.metadata if isinstance(getattr(document, "metadata", None), dict) else {}
    for field in ("filename", "document_name", "file_name", "name"):
        if metadata.get(field):
            return str(metadata[field])
    return os.path.basename(metadata.get("source", "")) or "Unknown document"


def _format_sources(source_docs):
    sources = []
    for index, document in enumerate(source_docs[:3], start=1):
        content = getattr(document, "page_content", "")
        if content:
            sources.append(f"[{index}] {_document_name(document)}\n{content}")
    return "\n\n".join(sources)


def _parse_citation_decisions(citation_response, line_count, source_count):
    try:
        cleaned_response = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", citation_response)
        parsed_response = json.loads(cleaned_response)
        citations = parsed_response.get("citations", [])
    except (TypeError, json.JSONDecodeError, AttributeError):
        return {}

    decisions = {}
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        line_number = citation.get("line")
        sources = citation.get("sources")
        if not isinstance(line_number, int) or not 1 <= line_number <= line_count:
            continue
        if not isinstance(sources, list):
            continue
        valid_sources = []
        for source in sources:
            if isinstance(source, int) and 1 <= source <= source_count and source not in valid_sources:
                valid_sources.append(source)
        if valid_sources:
            decisions[line_number] = valid_sources
    return decisions


def _apply_citation_decisions(answer, decisions):
    lines = answer.splitlines(keepends=True)
    for line_number, sources in decisions.items():
        index = line_number - 1
        line = lines[index]
        line_content = line.rstrip("\r\n")
        line_ending = line[len(line_content):]
        if line_content.strip():
            markers = "".join(f"[{source}]" for source in sources)
            lines[index] = f"{line_content}{markers}{line_ending}"
    return "".join(lines)


async def inject_citations(query, answer, source_docs):
    """Append source markers to the original answer using LLM citation decisions."""
    sources = _format_sources(source_docs)
    if not isinstance(answer, str) or not answer or not sources:
        return answer

    answer_lines = answer.splitlines()
    numbered_answer = "\n".join(
        f"[L{index}] {line}" for index, line in enumerate(answer_lines, start=1) if line.strip()
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You select source citations for answer lines. Return valid JSON only."),
        ("human", """Question:
{query}

Text answer lines:
{numbered_answer}

Sources:
{sources}

Return this exact JSON shape:
{{"citations": [{{"line": 1, "sources": [1, 2]}}]}}

DO:
- Select only lines containing factual claims directly supported by the sources.
- Use only source numbers 1 through 3 and preserve their supplied order.
- Use one entry per cited line; include all supporting sources in its sources list.
- Return {{"citations": []}} when no lines are directly supported.

DO NOT:
- Do not return answer text, Markdown, code fences, explanations, or additional JSON fields.
- Do not cite headings, questions, transitions, speculative statements, or unsupported claims.
- Do not use source numbers outside 1 through 3."""),
    ])

    try:
        model = ChatBedrock(
            client=AWSClass().get_bedrock_client(),
            model_id=config.bedrock_haiku_4_5_model_id,
            model_kwargs={"max_tokens": 3000, "temperature": 0.0, "top_k": 1},
            guardrails={
                "guardrailIdentifier": config.bedrock_guardrail_id,
                "guardrailVersion": config.bedrock_guardrail_version,
                "trace": False,
            },
            provider="anthropic",
        )
        cited_answer = await (prompt | model | StrOutputParser()).ainvoke({
            "query": query,
            "numbered_answer": numbered_answer,
            "sources": sources,
        })
        decisions = _parse_citation_decisions(cited_answer, len(answer_lines), min(len(source_docs), 3))
        if decisions:
            logger.info("[CITATIONS] Applied citations to %s answer lines", len(decisions))
            return _apply_citation_decisions(answer, decisions)
        logger.info("[CITATIONS] No supported citation decisions returned")
    except Exception as error:
        logger.error("[CITATIONS] Citation generation failed: %s", error)

    return answer