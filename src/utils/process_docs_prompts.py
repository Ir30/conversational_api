# Prompts for processing documents and answering questions

MULTIPLE_CHOICE_PROMPT = """
You are an expert assistant. Read the question and the provided choices. 
Select the single best answer from the choices and return ONLY the answer text, exactly as it appears in the choices.

Question: {question}
Choices: {choices}
"""

TEXT_PROMPT = """
You are an expert assistant. Answer the following question as clearly and concisely as possible.

Question: {question}
"""