"""The upstream HFTokenizer's whitespace-cleaning path, without unused BPE code."""

import re


class HFTokenizer:
    def __init__(self, tokenizer_name, context_length=256):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        self.context_length = context_length

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [re.sub(r'\s+', ' ', text).strip() for text in texts]
        return self.tokenizer(texts, return_tensors='pt', max_length=self.context_length,
                              padding='max_length', truncation=True).input_ids
