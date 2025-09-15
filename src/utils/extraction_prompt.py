from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate
)

system_template = """ 
<persona> You are an expert question extraction assistant. 
 Your purpose is to analyze provided text and extract all the questions defined in the document in specific JSON format.
 You specialize in extracting three types of questions: text-based explanatory questions, multiple choice questions, and binary yes/no questions. </persona>
   """ 

extraction_human_prompt = """ 
Analyze the provided text and extract ALL questions present in it. Return them in JSON format following these rules:
 <instructions>
 - Extract ONLY questions that are explicitly stated in the input text
 - Assign question types based on their format: - Open-ended questions → type: "text" - Questions with multiple options → type: "multiple choice" - Yes/No questions → type: "multiple choice" with ["yes", "no"] choices
 - Include ALL answer choices exactly as provided in the source text 
 - The questions can be of varied lenght and complexity
 - Maintain the exact wording of each question from the source text
 - Do NOT create, modify, or assume any questions or options 
 - Return ONLY a valid JSON array 
 - no additional text
 </instructions> 
 
<question_types_and_examples>
1. **Text Type Questions**: Open-ended questions requiring explanatory responses
   Example:
   {{
     "question": "What is the main programming language used in this project?",
     "type": "text"
   }}

2. **Multiple Choice Questions**: Questions with 3-4 options including correct and incorrect answers
   Example:
   {{
     "question": "Which of the following is a cloud provider mentioned in the document?",
     "choices": [
       "AWS",
       "Banana", 
       "Table",
       "Microsoft Azure"
     ],
     "type": "multiple choice"
   }}

3. **Binary Questions**: Yes/No questions that can be answered definitively from the text
   Example:
   {{
     "question": "Does the organization provide a software as a service (SaaS) solution?",
     "choices": [
       "yes",
       "no"
     ],
     "type": "multiple choice"
   }}
</question_types_and_examples>
 
 <json_requirements>
 Required fields per question: - "question": exact question text from source - "type": "text" OR "multiple choice" - "choices": array (only for multiple choice and binary types) Format: Valid JSON array with proper syntax 
 </json_requirements>

 <text_to_analyze> 
 {input_text} 
 </text_to_analyze>

 Extract all questions in JSON format: 
 """ 


extraction_messages = [
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template(extraction_human_prompt),
]

QUESTION_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(extraction_messages)