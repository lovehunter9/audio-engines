"""Qwen3-ASR output as (language, text), the same on every path that reads it.

Without a language hint the model answers audio it heard no speech in with `language None` and
the word "None" as its transcript. qwen-asr keeps that word as text, so a one-second reply on a
B70 came back as "None" (2026-11-29). Words after `language None` are speech and stay.
"""


def heard(language, text):
    """(language, text) with the model's no-speech answer as no text."""
    if not language and text.strip() == "None":
        return "", ""
    return language, text


def parse(raw, user_language=None):
    """qwen-asr's parse_asr_output, then `heard`."""
    from qwen_asr.inference.utils import parse_asr_output

    language, text = parse_asr_output(raw or "", user_language=user_language)
    return heard(language or "", text or "")
