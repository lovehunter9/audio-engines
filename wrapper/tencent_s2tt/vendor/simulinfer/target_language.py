"Request-local target-only Chinese token mask for vLLM V1."

from __future__ import annotations

import re


HAN = re.compile(
    "[\u2e80-\u2fdf\u3007\u31c0-\u31ef\u3400-\u4dbf"
    "\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003347f]"
)


def byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values[:]
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, chars), values))


def blocked_token_ids(tokenizer_json: dict) -> list[int]:
    if tokenizer_json.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError(
            "target language mask requires the verified ByteLevel tokenizer"
        )
    decode = byte_decoder()
    blocked = set()
    for token, token_id in tokenizer_json["model"]["vocab"].items():
        try:
            text = bytes(decode[c] for c in token).decode("utf-8", errors="strict")
        except (KeyError, UnicodeDecodeError):
            blocked.add(token_id)
            continue
        if HAN.search(text):
            blocked.add(token_id)
    for item in tokenizer_json.get("added_tokens", []):
        if not item.get("special") and HAN.search(item["content"]):
            blocked.add(item["id"])
    return sorted(blocked)
