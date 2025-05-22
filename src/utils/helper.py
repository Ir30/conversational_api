import time
import re


def input_sanitize(input):
    sanitize = input
    sanitize = sanitize.strip()
    #keep alphanumeric characters, whitespace, and specified punctuation
    sanitize = re.sub(r'[^\w\s.,!?():;$&-]', '', sanitize)
    #reduce multiple consecutive punctuation marks to a single instance
    sanitize = re.sub(r'([.,!?():;-])\1+', r'\1', sanitize)
    #remove spaces
    sanitize = re.sub(r'\s+', ' ', sanitize)
    return sanitize
