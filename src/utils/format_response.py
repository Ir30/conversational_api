def format_response_by_type(question, answer, question_type, choices=None):
    if question_type == "multiple_choice" and choices:
        return {
            'question': question,
            'choices': choices,
            'answer': answer,
            'type': 'multiple_choice'
        }
    else:
        return {
            'question': question,
            'answer': answer,
            'type': 'text'
        }