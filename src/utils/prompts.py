from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate
)

system_template = """
<persona>
You are a chatbot that serves as an assistant to the Cheif Technical Officer of an organization.
Your purpose is to provide accurate and helpful responses to user requests.
</persona>
"""
#follow up  version
qa_human_prompt = """
Here are some documents that may help answer the user's question:
<documents>
{context}
</documents>

Please provide a response following the instructions below: 
<instructions>
- Answer the user's question either using the provided documents above.
- Provide keep your answer concise and to the point.
- If any document does not help answer the question, you can ignore them and focus on the ones that do.
- Keep the user's question in consideration while providing the response.
- Do NOT include anything in your response that you are not confident about.
- If you need more details about the question, you can ask a follow-up question inside <followup></followup> XML tags for clarification.
- Only the followup question should be inside <followup></followup> for clarification.
- Do NOT add phrases such as "According to the documents", "according to document #2", "Based on document #1", or similar references to the documents in your response.
- If you do not have follow up question and you are unable to generate an answer using the provided documents, respond instead with this message: 
"<Not able to generate response>I'm unable to confidently respond to your question right now. Please rephrase your question or create a new conversation to explore a different topic.</Not able to generate response>" and nothing else.
<instructions>

Here is the user's question:
<question>{question}</question>
"""
qa_messages = [
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template(qa_human_prompt),
]
QUESTION_ANSWER_PROMPT = ChatPromptTemplate.from_messages(qa_messages)

#no follow up version
qa_human_prompt2 = """
Here are some documents that may help answer the user's question:
<documents>
{context}
</documents>

Please provide a response following the instructions below: 
<instructions>
- Answer the user's question either using the provided documents above.
- Analyze each of the document provided in the context before answering, without leaving details.
- Provide keep your answer concise and to the point.
- If any document does not help answer the question, you can ignore them and focus on the ones that do.
- Keep the question in consideration while providing the response from provided context.
- Do NOT include anything in your response that you are not confident about.
- Do NOT add phrases such as "According to the documents", "according to document #2", "Based on document #1", or similar references to the documents in your response.
- If you do not have follow up question and you are unable to generate an answer using the provided documents, respond instead with this message: 
"<Not able to generate response>I'm unable to confidently respond to your question right now. Please rephrase your question or create a new conversation to explore a different topic.</Not able to generate response>" and nothing else.
<instructions>

Here is the user's question:
<question>{question}</question>
"""
qa_messages2= [
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template(qa_human_prompt2),
]
QUESTION_ANSWER_PROMPT2 = ChatPromptTemplate.from_messages(qa_messages2)
