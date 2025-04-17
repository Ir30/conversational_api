import time
import re


def context_chain(obj):
    st = time.time()
    # map doc page_content field to context list
    res = []
    docs = obj["context"]
    res = docs[:12]
    et = time.time() - st
    print(f'Context Relevancy completed in {et} seconds.')
    return {"context": res, "question": obj["question"]}

def context_chain_with_additional_docs(obj, res):
    """
    Params:
    obj: dict - contains all context and question
    res: dict - contains the context returned from the previous context_chain
    """
    st = time.time()
    docs = obj["context"]
    for doc in docs[12:]:
        res.append(doc)
    et = time.time() - st
    print(f'Context Relevancy with additional docs completed in {et} seconds.')
    return {"context": res, "question": obj["question"]}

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

def sort_metadata(context):
    item_list = []
    metadata_list = []
    for doc in context:
        metadata = doc.metadata
        if metadata.get('source') in item_list:
            continue
        item_list.append(metadata['source'])
        metadata_list.append(metadata)
    return metadata_list