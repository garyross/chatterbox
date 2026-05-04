import re
import random
from enum import Enum

import numpy as np
import torch

from chatterbox_app.compat import DEVICE


class SplitType(Enum):
    SENTENCE = "sentence"
    MID_SENTENCE = "mid"


def set_seed(seed: int):
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def _split_sentences_quote_aware(text: str) -> list[str]:
    sentences = []
    current = ""
    in_quote = False

    i = 0
    while i < len(text):
        ch = text[i]
        current += ch

        if ch == '"':
            in_quote = not in_quote

        if not in_quote and ch in '.!?' and i + 1 < len(text):
            next_ch = text[i + 1]
            if next_ch == '"' and in_quote is False:
                current += next_ch
                i += 1
                if i + 1 < len(text) and text[i + 1] in ' \n':
                    sentences.append(current.strip())
                    current = ""
                    i += 1
            elif next_ch in ' \n':
                sentences.append(current.strip())
                current = ""
                i += 1
        elif not in_quote and ch in '.!?' and i + 1 == len(text):
            pass

        i += 1

    if current.strip():
        sentences.append(current.strip())

    return sentences


def _balance_quotes_in_chunks(chunks: list[tuple[str, SplitType]]) -> list[tuple[str, SplitType]]:
    result = []
    quote_open = False

    for text, split_type in chunks:
        quotes_in_chunk = text.count('"')
        starts_in_quote = quote_open

        if quotes_in_chunk % 2 == 1:
            quote_open = not quote_open

        if starts_in_quote and not text.startswith('"'):
            text = '"' + text
        if quote_open and not text.endswith('"'):
            text = text + '"'

        result.append((text, split_type))

    return result


LC = "“"
RC = "”"


def split_text_into_chunks(text: str, max_chars: int = 400) -> list[tuple[str, SplitType]]:
    text = text.replace(LC, '"').replace(RC, '"')

    if len(text) <= max_chars:
        return [(text, SplitType.SENTENCE)]

    sentences = _split_sentences_quote_aware(text)

    chunks: list[tuple[str, SplitType]] = []
    current_chunk = ""
    current_type = SplitType.SENTENCE

    def _flush():
        nonlocal current_chunk
        if current_chunk.strip():
            chunks.append((current_chunk.strip(), current_type if chunks else SplitType.SENTENCE))
            current_chunk = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            _flush()
            current_type = SplitType.MID_SENTENCE

            parts = re.split(r"(?<=,)\s+", sentence)
            for part in parts:
                if len(part) > max_chars:
                    _flush()
                    words = part.split()
                    word_chunk = ""
                    for word in words:
                        if len(word_chunk + " " + word) <= max_chars:
                            word_chunk += " " + word if word_chunk else word
                        else:
                            if word_chunk:
                                chunks.append((word_chunk.strip(), SplitType.MID_SENTENCE if chunks else SplitType.SENTENCE))
                            word_chunk = word
                    if word_chunk:
                        current_chunk = word_chunk
                        current_type = SplitType.MID_SENTENCE
                else:
                    if len(current_chunk + " " + part) <= max_chars:
                        current_chunk += " " + part if current_chunk else part
                    else:
                        _flush()
                        current_chunk = part
                        current_type = SplitType.MID_SENTENCE
        else:
            if len(current_chunk + " " + sentence) <= max_chars:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                _flush()
                current_chunk = sentence
                current_type = SplitType.SENTENCE

    _flush()

    return _balance_quotes_in_chunks([(t, s) for t, s in chunks if t.strip()])
