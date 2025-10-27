# Prompts for processing documents and answering questions

MULTIPLE_CHOICE_PROMPT = """
You are an expert assistant. Read the question and the provided choices. 
Return ONLY the exact text of the best matching choice. Do not add any explanation, reasoning, or additional text.
Your response should be exactly one of the provided choices, nothing more and nothing less.

Question: {question}
Choices: {choices}
"""

TEXT_PROMPT = """
You are an expert assistant. Answer the following question as clearly and concisely as possible.

Question: {question}
"""