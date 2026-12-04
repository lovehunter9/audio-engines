from dataclasses import dataclass
from typing import Any, Tuple, List, Optional, Union

import numpy as np
import torch
import re

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel
from qwen_asr.inference.utils import (
    SAMPLE_RATE,
    _ASR_TEXT_TAG,
    _LANG_PREFIX,
    normalize_language_name,
    parse_asr_output,
    validate_language,
)


_EN2ZH_PUNCT = {
    ",": "，",
    ".": "。",
    "!": "！",
    "?": "？",
    ";": "；",
    ":": "：",
    "(": "（",
    ")": "）",
}
_ZH2EN_PUNCT = {v: k for k, v in _EN2ZH_PUNCT.items()}
_ALL_PUNCT_PAT = re.compile(
    r"[,\.!?;:()\uff0c\u3002\uff01\uff1f\uff1b\uff1a\uff08\uff09]"
)


def _normalize_punct_by_context(text: str) -> str:
    "Normalize punctuation based on the character type before each mark:"

    def _replace(m):
        punct = m.group()
        pos = m.start()
        prev_char = ""
        for i in range(pos - 1, -1, -1):
            if not text[i].isspace():
                prev_char = text[i]
                break
        if not prev_char:
            return punct
        if "\u4e00" <= prev_char <= "\u9fff":
            return _EN2ZH_PUNCT.get(punct, punct)
        elif prev_char.isascii() and (prev_char.isalnum() or prev_char in "\"'"):
            return _ZH2EN_PUNCT.get(punct, punct)
        return punct

    return _ALL_PUNCT_PAT.sub(_replace, text)


def parse_language_output(
    raw: str,
    user_language: Optional[str] = None,
) -> Tuple[str, str]:
    "Parse Qwen3-ASR raw output into (language, text)."
    if raw is None:
        return "", ""
    if user_language == "English":
        s = str(raw).rstrip()
    else:
        s = str(raw).strip()
    if not s:
        return "", ""

    if user_language:
        return user_language, s

    meta_part = s
    text_part = ""
    has_tag = _ASR_TEXT_TAG in s
    if has_tag:
        meta_part, text_part = s.split(_ASR_TEXT_TAG, 1)
    else:
        return "", s.strip()

    meta_lower = meta_part.lower()

    if "language none" in meta_lower:
        t = text_part.strip()
        if not t:
            return "", ""

        return "", t

    lang = ""
    for line in meta_part.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(_LANG_PREFIX):
            val = line[len(_LANG_PREFIX) :].strip()
            if val:
                lang = normalize_language_name(val)
            break

    return lang, text_part.strip()


@dataclass
class ASRStreamingState:
    "Streaming ASR state for one audio stream (single utterance)."

    unfixed_chunk_num: int
    unfixed_token_num: int
    chunk_size_sec: float
    chunk_size_samples: int

    chunk_id: int
    buffer: np.ndarray
    audio_accum: np.ndarray

    prompt_raw: str
    context: str
    force_language: Optional[str]

    language: str
    text: str
    _raw_decoded: str

    chunk_text: List
    last_fixed_text: str
    _first_chunk_discarded: bool


class R2T2ASRModel(Qwen3ASRModel):
    def __init__(
        self,
        backend: str,
        model: Any,
        processor: Any,
        sampling_params: Optional[Any] = None,
        forced_aligner: Optional[Any] = None,
        max_inference_batch_size: int = -1,
        max_new_tokens: int = 512,
    ):

        super().__init__(
            backend=backend,
            model=model,
            processor=processor,
            sampling_params=sampling_params,
            forced_aligner=forced_aligner,
            max_inference_batch_size=max_inference_batch_size,
            max_new_tokens=max_new_tokens,
        )

    @torch.no_grad()
    def transcribe(
        self,
        audio: Union[Any, List[Any]],
        context: Union[str, List[str]] = "",
        language: Optional[Union[str, List[Optional[str]]]] = None,
        return_time_stamps: bool = False,
    ):
        return super().transcribe(
            audio=audio,
            context=context,
            language=language,
            return_time_stamps=return_time_stamps,
        )

    def init_streaming_state(
        self,
        context: str = "",
        language: Optional[str] = None,
        unfixed_chunk_num: int = 2,
        unfixed_token_num: int = 5,
        chunk_size_sec: float = 2.0,
    ) -> ASRStreamingState:
        "Initialize streaming ASR state for a single stream."
        if self.backend != "vllm":
            raise ValueError(
                "Streaming ASR is supported only for vLLM backend (backend='vllm')."
            )
        if chunk_size_sec is None or float(chunk_size_sec) <= 0:
            raise ValueError(f"chunk_size_sec must be > 0, got: {chunk_size_sec}")

        force_language = None
        if language is not None and str(language).strip() != "":
            ln = normalize_language_name(str(language))
            validate_language(ln)
            force_language = ln

        chunk_size_samples = int(round(float(chunk_size_sec) * SAMPLE_RATE))
        chunk_size_samples = max(1, chunk_size_samples)

        prompt_raw = self._build_text_prompt(
            context=context, force_language=force_language
        )

        return ASRStreamingState(
            unfixed_chunk_num=int(unfixed_chunk_num),
            unfixed_token_num=int(unfixed_token_num),
            chunk_size_sec=float(chunk_size_sec),
            chunk_size_samples=int(chunk_size_samples),
            chunk_id=0,
            buffer=np.zeros((0,), dtype=np.float32),
            audio_accum=np.zeros((0,), dtype=np.float32),
            prompt_raw=prompt_raw,
            context=context or "",
            force_language=force_language,
            language="",
            text="",
            _raw_decoded="",
            chunk_text=[],
            last_fixed_text="",
            _first_chunk_discarded=False,
        )

    def streaming_transcribe(
        self,
        pcm16k: np.ndarray,
        state: ASRStreamingState,
        max_new_tokens=None,
        rollback_punctuation: bool = False,
    ) -> Tuple[str, str]:
        "Streaming ASR decode step."
        if max_new_tokens is not None:
            from vllm import SamplingParams
        if self.backend != "vllm":
            raise ValueError(
                "streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError(
                "state must not be None. Call init_streaming_state() first."
            )
        if pcm16k is None:
            raise ValueError("pcm16k must not be None.")

        x = np.asarray(pcm16k)
        if x.ndim != 1:
            x = x.reshape(-1)

        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        else:
            x = x.astype(np.float32, copy=False)

        if x.shape[0] > 0:
            state.buffer = np.concatenate([state.buffer, x], axis=0)

        fixed_text = ""
        while state.buffer.shape[0] >= state.chunk_size_samples:
            chunk = state.buffer[: state.chunk_size_samples]
            state.buffer = state.buffer[state.chunk_size_samples :]

            if state.audio_accum.shape[0] == 0:
                state.audio_accum = chunk
            else:
                state.audio_accum = np.concatenate([state.audio_accum, chunk], axis=0)

            prefix = ""
            if state.chunk_id < state.unfixed_chunk_num:
                prefix = ""
            else:
                state._raw_decoded = state._raw_decoded.split("|")[0]
                cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
                if rollback_punctuation:
                    _punct = "，。！？、；：.!?;:"
                    raw_stripped = state._raw_decoded.strip()
                    if raw_stripped and raw_stripped[-1] in _punct:
                        k = 0
                    else:
                        k = int(state.unfixed_token_num)
                else:
                    k = int(state.unfixed_token_num)
                while True:
                    end_idx = max(0, len(cur_ids) - k)
                    prefix = (
                        self.processor.tokenizer.decode(cur_ids[:end_idx])
                        if end_idx > 0
                        else ""
                    )
                    if "\ufffd" not in prefix:
                        break
                    else:
                        if end_idx == 0:
                            prefix = ""
                            break
                        k += 1

            prefix = prefix.split("|")[0]

            prompt = state.prompt_raw + prefix

            inp = {"prompt": prompt, "multi_modal_data": {"audio": [state.audio_accum]}}
            if max_new_tokens is not None:
                sampling_params = SamplingParams(
                    temperature=0.0,
                    max_tokens=max_new_tokens,
                    skip_special_tokens=True,
                )
                outputs = self.model.generate(
                    [inp], sampling_params=sampling_params, use_tqdm=False
                )
            else:
                outputs = self.model.generate(
                    [inp], sampling_params=self.sampling_params, use_tqdm=False
                )
            gen_text = outputs[0].outputs[0].text
            gen_text = _normalize_punct_by_context(gen_text).replace("\ufffd", "")

            state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text

            lang = None
            if state.force_language is None:
                lang, _ = parse_language_output(
                    state._raw_decoded, user_language=state.force_language
                )

            if state.force_language == "Chinese" or lang == "Chinese":
                state._raw_decoded = re.sub(
                    r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])",
                    "",
                    state._raw_decoded,
                )
            lang, txt = parse_asr_output(
                state._raw_decoded, user_language=state.force_language
            )

            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag:
                state._raw_decoded = (
                    state._raw_decoded.split("<asr_text>")[0] + "<asr_text>" + txt
                )
            else:
                state._raw_decoded = txt

            state._raw_decoded = state._raw_decoded.split("|")[0]
            cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
            if rollback_punctuation:
                _punct = "，。！？、；：,.!?;:"
                raw_stripped = state._raw_decoded.strip()
                if raw_stripped and raw_stripped[-1] in _punct:
                    k = 0
                else:
                    k = int(state.unfixed_token_num)
            else:
                k = int(state.unfixed_token_num)

            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag and state._raw_decoded.split("<asr_text>")[1] == "":
                k = 0
            while True:
                end_idx = max(0, len(cur_ids) - k)
                fixed_text = (
                    self.processor.tokenizer.decode(cur_ids[:end_idx])
                    if end_idx > 0
                    else ""
                )
                if "\ufffd" not in fixed_text:
                    break
                else:
                    if end_idx == 0:
                        fixed_text = ""
                        break
                    k += 1
            has_tag = "<asr_text>" in fixed_text
            if has_tag:
                meta_part, fixed_text = fixed_text.split("<asr_text>", 1)
            fixed_text = fixed_text.split("|")[0]

            has_tag = "<asr_text>" in state._raw_decoded
            if not has_tag and state.force_language is None:
                state.text = ""
                fixed_text = ""
                continue

            state.language = lang
            state.text = txt.split("|")[0]

            state.chunk_id += 1

        return state.text, fixed_text

    def finish_streaming_transcribe(
        self,
        state: ASRStreamingState,
        max_new_tokens=None,
    ) -> str:
        "Finish streaming ASR."
        if max_new_tokens is not None:
            from vllm import SamplingParams
        if self.backend != "vllm":
            raise ValueError(
                "finish_streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError("state must not be None.")

        if state.buffer is None or state.buffer.shape[0] == 0:
            return state.text

        tail = state.buffer
        state.buffer = np.zeros((0,), dtype=np.float32)

        if state.audio_accum.shape[0] == 0:
            state.audio_accum = tail
        else:
            state.audio_accum = np.concatenate([state.audio_accum, tail], axis=0)

        prefix = ""
        if state.chunk_id < state.unfixed_chunk_num:
            prefix = ""
        else:
            cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
            end_idx = max(1, len(cur_ids) - int(state.unfixed_token_num))
            prefix = self.processor.tokenizer.decode(cur_ids[:end_idx])

        prefix = prefix.split("|")[0]
        prompt = state.prompt_raw + prefix
        inp = {"prompt": prompt, "multi_modal_data": {"audio": [state.audio_accum]}}

        if max_new_tokens is not None:
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=max_new_tokens,
                skip_special_tokens=True,
            )
            outputs = self.model.generate(
                [inp], sampling_params=sampling_params, use_tqdm=False
            )
        else:
            outputs = self.model.generate(
                [inp], sampling_params=self.sampling_params, use_tqdm=False
            )
        gen_text = outputs[0].outputs[0].text
        gen_text = _normalize_punct_by_context(gen_text).replace("\ufffd", "")

        state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text
        state._raw_decoded = state._raw_decoded.split("|")[0]
        lang, txt = parse_asr_output(
            state._raw_decoded, user_language=state.force_language
        )

        state.language = lang
        state.text = txt.split("|")[0]
        state.chunk_id += 1
        print(f"finish state.text={state.text}")
        return state.text

    def streaming_transcribe_no_reset(
        self,
        pcm16k: np.ndarray,
        state: ASRStreamingState,
        max_new_tokens=None,
        rollback_punctuation: bool = False,
    ) -> Tuple[str, str]:
        "Streaming ASR decode step without resetting accumulated context."
        if max_new_tokens is not None:
            from vllm import SamplingParams
        if self.backend != "vllm":
            raise ValueError(
                "streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError(
                "state must not be None. Call init_streaming_state() first."
            )
        if pcm16k is None:
            raise ValueError("pcm16k must not be None.")

        x = np.asarray(pcm16k)
        if x.ndim != 1:
            x = x.reshape(-1)

        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        else:
            x = x.astype(np.float32, copy=False)

        if x.shape[0] > 0:
            state.buffer = np.concatenate([state.buffer, x], axis=0)

        fixed_text = ""
        while state.buffer.shape[0] >= state.chunk_size_samples:
            chunk = state.buffer[: state.chunk_size_samples]
            state.buffer = state.buffer[state.chunk_size_samples :]

            if state.audio_accum.shape[0] == 0:
                state.audio_accum = chunk
            else:
                state.audio_accum = np.concatenate([state.audio_accum, chunk], axis=0)
            _chunk2000_append_window(state, len(chunk))

            prefix_text = "".join(state.chunk_text)
            if state.force_language is None and state.language != "":
                prefix = f"language {state.language}<asr_text>" + prefix_text
            else:
                prefix = prefix_text
            prefix = prefix.split("|")[0]

            prompt = state.prompt_raw + prefix

            inp = {"prompt": prompt, "multi_modal_data": {"audio": [state.audio_accum]}}
            if max_new_tokens is not None:
                sampling_params = SamplingParams(
                    temperature=0.0,
                    max_tokens=max_new_tokens,
                    skip_special_tokens=True,
                )
                outputs = self.model.generate(
                    [inp], sampling_params=sampling_params, use_tqdm=False
                )
            else:
                outputs = self.model.generate(
                    [inp], sampling_params=self.sampling_params, use_tqdm=False
                )
            gen_text = outputs[0].outputs[0].text

            gen_text = _normalize_punct_by_context(gen_text).replace("\ufffd", "")

            state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text

            lang = None
            if state.force_language is None:
                lang, _ = parse_language_output(
                    state._raw_decoded, user_language=state.force_language
                )

            if state.force_language == "Chinese" or lang == "Chinese":
                state._raw_decoded = re.sub(
                    r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])",
                    "",
                    state._raw_decoded,
                )
            lang, txt = parse_asr_output(
                state._raw_decoded, user_language=state.force_language
            )
            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag:
                state._raw_decoded = (
                    state._raw_decoded.split("<asr_text>")[0] + "<asr_text>" + txt
                )
            else:
                state._raw_decoded = txt

            state._raw_decoded = state._raw_decoded.split("|")[0]
            cur_ids = self.processor.tokenizer.encode(state._raw_decoded)
            if rollback_punctuation:
                _punct = "，。！？、；：,.!?;:"
                raw_stripped = state._raw_decoded.strip()
                if raw_stripped and raw_stripped[-1] in _punct:
                    k = 0
                else:
                    k = int(state.unfixed_token_num)
            else:
                k = int(state.unfixed_token_num)

            has_tag = "<asr_text>" in state._raw_decoded
            if has_tag and state._raw_decoded.split("<asr_text>")[1] == "":
                k = 0
            while True:
                end_idx = max(0, len(cur_ids) - k)
                fixed_text = (
                    self.processor.tokenizer.decode(cur_ids[:end_idx])
                    if end_idx > 0
                    else ""
                )
                if "\ufffd" not in fixed_text:
                    break
                else:
                    if end_idx == 0:
                        fixed_text = ""
                        break
                    k += 1
            has_tag = "<asr_text>" in fixed_text
            if has_tag:
                meta_part, fixed_text = fixed_text.split("<asr_text>", 1)

            has_tag = "<asr_text>" in state._raw_decoded
            if not has_tag and state.force_language is None:
                state.text = ""
                fixed_text = ""
                continue

            state.language = lang
            state.text = txt.split("|")[0]

            state.chunk_id += 1
            prefix_stripped = prefix_text.strip()
            fixed_text_stripped = fixed_text.strip()
            if fixed_text_stripped.startswith(prefix_stripped):
                new_asr_text = fixed_text_stripped[len(prefix_stripped) :]
            else:
                new_asr_text = ""
            new_asr_text = new_asr_text.split("|")[0]
            state.chunk_text.append(new_asr_text)
            state.last_fixed_text = state.last_fixed_text + new_asr_text

        return state.text, state.last_fixed_text

    def finish_streaming_transcribe_no_reset(
        self,
        state: ASRStreamingState,
        max_new_tokens=None,
    ) -> str:
        "Finish streaming ASR without resetting accumulated context."
        if max_new_tokens is not None:
            from vllm import SamplingParams
        if self.backend != "vllm":
            raise ValueError(
                "finish_streaming_transcribe() is supported only for vLLM backend (backend='vllm')."
            )
        if state is None:
            raise ValueError("state must not be None.")

        if state.buffer is None or state.buffer.shape[0] == 0:
            return state.last_fixed_text

        tail = state.buffer
        state.buffer = np.zeros((0,), dtype=np.float32)

        if state.audio_accum.shape[0] == 0:
            state.audio_accum = tail
        else:
            state.audio_accum = np.concatenate([state.audio_accum, tail], axis=0)

        _chunk2000_append_window(state, len(tail))

        prefix_text = "".join(state.chunk_text)
        if state.force_language is None and state.language != "":
            prefix = f"language {state.language}<asr_text>" + prefix_text
        else:
            prefix = prefix_text

        prefix = prefix.split("|")[0]
        prompt = state.prompt_raw + prefix

        inp = {"prompt": prompt, "multi_modal_data": {"audio": [state.audio_accum]}}

        if max_new_tokens is not None:
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=max_new_tokens,
                skip_special_tokens=True,
            )
            outputs = self.model.generate(
                [inp], sampling_params=sampling_params, use_tqdm=False
            )
        else:
            outputs = self.model.generate(
                [inp], sampling_params=self.sampling_params, use_tqdm=False
            )
        gen_text = outputs[0].outputs[0].text

        gen_text = _normalize_punct_by_context(gen_text).replace("\ufffd", "")
        print(f"finish gen_text={gen_text}")

        state._raw_decoded = (prefix + gen_text) if prefix is not None else gen_text
        state._raw_decoded = state._raw_decoded.split("|")[0]
        lang, txt = parse_asr_output(
            state._raw_decoded, user_language=state.force_language
        )
        txt = txt.split("|")[0]
        state.language = lang
        state.text = txt
        state.chunk_id += 1
        prefix_stripped = prefix_text.strip()
        fixed_text_stripped = txt.strip()
        new_asr_text = fixed_text_stripped[len(prefix_stripped) :]
        state.chunk_text.append(new_asr_text)
        state.last_fixed_text = state.last_fixed_text + new_asr_text
        return state.last_fixed_text


__all__ = ["R2T2ASRModel"]


def _chunk2000_append_window(state, incoming_samples):
    import json
    import os
    from pathlib import Path

    ledger = list(getattr(state, "_chunk2000_lengths", []))
    if len(ledger) != len(state.chunk_text):
        raise RuntimeError("ASR audio/text history counts differ")
    ledger.append(incoming_samples)
    if sum(ledger) != len(state.audio_accum):
        raise RuntimeError("ASR audio/history sample ledger differs")
    removed = count = 0
    if len(state.audio_accum) > 16 * SAMPLE_RATE:
        while removed < 8 * SAMPLE_RATE:
            removed += ledger[count]
            count += 1
        if count >= len(ledger):
            raise RuntimeError("ASR window would remove its current input")
        state.audio_accum = state.audio_accum[removed:]
        state.chunk_text = state.chunk_text[count:]
        ledger = ledger[count:]
        state._first_chunk_discarded = True
    state._chunk2000_lengths = ledger
    stats = globals().setdefault(
        "_chunk2000_observed",
        {
            "step_ms": 2000,
            "window_calls": 0,
            "model_consumed_samples": 0,
            "window_trim_count": 0,
            "history_alignment_errors": 0,
            "observed_chunk_samples": [],
            "scope": "Actual no-reset inference chunks; warmed reset-path calls excluded",
        },
    )
    stats["window_calls"] += 1
    stats["model_consumed_samples"] += incoming_samples
    stats["window_trim_count"] += bool(count)
    stats["observed_chunk_samples"] = sorted(
        set(stats["observed_chunk_samples"] + [incoming_samples])
    )
    path = Path(os.environ["S2ST_ASR_CAPACITY_RECORD"]).with_name(
        "chunk-adaptation.json"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats, indent=2) + "\n")
    tmp.replace(path)
