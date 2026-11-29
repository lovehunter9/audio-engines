"""Qwen3-ASR's answer for audio it heard no speech in, on every path that reads its output."""
import importlib
import os
import sys
import types
import unittest
from unittest import mock


def _upstream_parse(raw, user_language=None):
    """qwen-asr 0.0.6 parse_asr_output, the branches these tests reach."""
    s = (raw or "").strip()
    if not s:
        return "", ""
    if user_language:
        return user_language, s
    if "<asr_text>" not in s:
        return "", s
    meta, text = s.split("<asr_text>", 1)
    if "language none" in meta.lower():
        return "", text.strip()
    return meta.strip()[len("language "):], text.strip()


def _qwen_asr():
    utils = types.ModuleType("qwen_asr.inference.utils")
    utils.parse_asr_output = _upstream_parse
    utils.SAMPLE_RATE = 16000
    return {"qwen_asr": types.ModuleType("qwen_asr"),
            "qwen_asr.inference": types.ModuleType("qwen_asr.inference"),
            "qwen_asr.inference.utils": utils}


class NoSpeechTest(unittest.TestCase):
    """B70, 2026-11-29: a one-second 「知道。」 read without a language hint came back from the
    stream as the word "None". The raw output was `language None<asr_text>None`, the model's own
    way of saying it heard nothing, which qwen-asr keeps as text."""

    def setUp(self):
        self.modules = mock.patch.dict(sys.modules, _qwen_asr())
        self.modules.start()
        self.addCleanup(self.modules.stop)
        from wrapper import asr_text
        self.asr_text = asr_text

    def test_no_language_and_none_is_no_speech(self):
        self.assertEqual(self.asr_text.parse("language None<asr_text>None"), ("", ""))

    def test_words_without_a_language_are_kept(self):
        self.assertEqual(self.asr_text.parse("language None<asr_text>知道。"), ("", "知道。"))

    def test_the_word_none_in_a_named_language_is_kept(self):
        self.assertEqual(self.asr_text.parse("language English<asr_text>None"), ("English", "None"))

    def test_a_forced_language_is_plain_text(self):
        self.assertEqual(self.asr_text.parse("None", user_language="English"), ("English", "None"))

    def test_openvino_batch_reads_through_it(self):
        from wrapper import ov_asr_batch
        engine = ov_asr_batch.Engine.__new__(ov_asr_batch.Engine)
        engine._generate = lambda clips, prompt, n: ["language None<asr_text>None", "language None<asr_text>知道。"]
        self.assertEqual(engine.generate_many([[0.0], [0.0]]), [("", ""), ("知道。", "")])

    def test_cuda_results_read_through_it(self):
        with mock.patch.dict(os.environ, {"AUDIO_BASE": "qwen", "MODEL_SUPPORTS": "stt,stt_stream", "ENGINE_ARGS": ""}):
            m = importlib.reload(importlib.import_module("wrapper.caps.stt_stream"))
        self.assertEqual(m._text_and_language(types.SimpleNamespace(text="None", language="")), ("", ""))
        self.assertEqual(m._text_and_language(types.SimpleNamespace(text="None", language="English")), ("None", "English"))

    def test_the_stream_reads_through_it(self):
        with mock.patch.dict(os.environ, {"AUDIO_BASE": "ov", "MODEL_SUPPORTS": "stt,stt_stream", "ENGINE_ARGS": ""}):
            m = importlib.reload(importlib.import_module("wrapper.caps.stt_stream"))
            engine = types.SimpleNamespace(continue_text=lambda clip, prompt, n: "language None<asr_text>None")
            state = types.SimpleNamespace(chunk_id=0, unfixed_chunk_num=2, audio_accum=[0.0], prompt_raw="", force_language=None)
            m._stream_decode(engine, state)
        self.assertEqual((state.language, state.text), ("", ""))


if __name__ == "__main__":
    unittest.main()
