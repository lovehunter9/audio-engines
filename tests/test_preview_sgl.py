import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np

from wrapper import catalog
from wrapper.caps import preview_sgl
from wrapper.sglang_ext.moss_preview_sgl import common


class PromptTest(unittest.TestCase):
    def test_a_piece_has_the_audio_tokens_the_checkpoint_counts(self):
        # The first 28.95 s piece of a 34.7 s upload prefilled 386 tokens on the B70.
        self.assertEqual(common.num_audio_tokens(2895), 376)
        self.assertEqual(len(common.build_input_ids(2895)[0]), 386)
        self.assertEqual(common.num_audio_tokens(1000), 130)

    def test_the_placeholders_sit_between_the_audio_markers(self):
        ids, (lo, hi) = common.build_input_ids(1000)
        self.assertEqual(ids[lo - 1], common.AUDIO_START_ID)
        self.assertEqual(ids[hi + 1], common.AUDIO_END_ID)
        self.assertEqual(set(ids[lo:hi + 1]), {common.AUDIO_PAD_ID})
        self.assertNotEqual(common.AUDIO_PAD_ID, 0)

    def test_the_tower_attends_over_the_whole_clip(self):
        # SGLang's audio tower splits tokens into windows of 13 * (n_window_infer // 100).
        for frames in (37, 99, 100, 101, 799, 801, 2005, 2895, 3000, 3001, 6000):
            window = 13 * (common.attention_window_frames(frames) // 100)
            self.assertGreaterEqual(window, common.num_audio_tokens(frames), frames)
        self.assertEqual(common.attention_window_frames(500), 800)
        self.assertEqual(common.attention_window_frames(2005), 2100)


class PiecesTest(unittest.TestCase):
    rate = preview_sgl.SAMPLE_RATE

    def _noise(self, seconds):
        return np.random.default_rng(0).standard_normal(int(seconds * self.rate)).astype("float32")

    def test_a_short_clip_is_one_piece(self):
        wave = self._noise(12)
        self.assertEqual(preview_sgl.pieces(wave), [(0, len(wave))])

    def test_a_cut_lands_on_the_pause(self):
        wave = self._noise(40)
        wave[27 * self.rate:27 * self.rate + self.rate // 10] = 0
        (lo, cut), (start, hi) = preview_sgl.pieces(wave)
        self.assertEqual((lo, start, hi), (0, cut, len(wave)))
        self.assertTrue(27 * self.rate <= cut < 27 * self.rate + self.rate // 10)

    def test_every_piece_fits_the_pool(self):
        wave = self._noise(95)
        spans = preview_sgl.pieces(wave)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(wave))
        for (_, hi), (lo, _) in zip(spans, spans[1:]):
            self.assertEqual(hi, lo)
        for lo, hi in spans:
            self.assertLessEqual(hi - lo, preview_sgl.PIECE_SEC * self.rate)


@unittest.skipUnless(importlib.util.find_spec("soxr") and importlib.util.find_spec("librosa"),
                     "needs soxr and librosa")
class ResamplerTest(unittest.TestCase):
    def _wave(self, rate, seconds=3.0):
        t = np.arange(int(rate * seconds)) / rate
        return (0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 7100 * t)).astype("float32")

    def test_a_chunked_stream_reads_what_an_upload_reads(self):
        import librosa

        wave = self._wave(24000)
        r = preview_sgl._Resampler(24000)
        got = np.concatenate([r.push(wave[i:i + 2400]) for i in range(0, len(wave), 2400)] + [r.drain()])
        want = librosa.resample(wave, orig_sr=24000, target_sr=preview_sgl.SAMPLE_RATE)
        self.assertEqual(len(got), len(want))
        self.assertLess(float(np.abs(got - want).max()), 1e-5)

    def test_a_flush_keeps_every_sample(self):
        wave = self._wave(48000)
        r = preview_sgl._Resampler(48000)
        got = sum(len(r.push(wave[i:i + 4800])) for i in range(0, len(wave), 4800))
        got += len(r.drain())
        got += len(r.push(wave)) + len(r.drain())
        self.assertEqual(got, 2 * len(wave) // 3)

    def test_16k_passes_through(self):
        wave = self._wave(16000)
        r = preview_sgl._Resampler(16000)
        self.assertIs(r.push(wave), wave)
        self.assertEqual(len(r.drain()), 0)


class ModelDirTest(unittest.TestCase):
    def test_the_config_loads_without_remote_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = os.path.join(tmp, "src"), os.path.join(tmp, "dest")
            os.makedirs(src)
            with open(os.path.join(src, "config.json"), "w") as f:
                json.dump({"architectures": ["MossForConditionalGeneration"], "auto_map": {},
                           "language_config": {"model_type": "qwen3", "hidden_size": 2048},
                           "audio_config": {"d_model": 1024}, "adapter_hidden_size": 8192}, f)
            for name in ("model-00000-of-00001.safetensors", "tokenizer.json"):
                open(os.path.join(src, name), "w").close()
            preview_sgl.prepare_model_dir(src, dest)
            with open(os.path.join(dest, "config.json")) as f:
                config = json.load(f)
            self.assertEqual(config["architectures"], ["MossForCausalLM"])
            self.assertEqual(config["model_type"], "qwen3")
            self.assertEqual(config["audio_config"], {"d_model": 1024})
            self.assertNotIn("auto_map", config)
            for name in ("model-00000-of-00001.safetensors", "tokenizer.json"):
                self.assertTrue(os.path.islink(os.path.join(dest, name)))


class EngineTest(unittest.TestCase):
    def test_the_engine_runs_single_threaded_cpu_ops(self):
        old = {n: os.environ.pop(n, None) for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        self.addCleanup(lambda: [os.environ.__setitem__(n, v) for n, v in old.items() if v])
        env = preview_sgl.engine_env()
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.assertEqual(env[name], "1")
        self.assertEqual(env["SGLANG_EXTERNAL_MM_MODEL_ARCH"], "MossForCausalLM")

    def test_the_base_serves_both_stt_paths_from_this_module(self):
        self.assertEqual(catalog.module_of("moss-preview-sgl-xpu", "stt"), "preview_sgl")
        self.assertEqual(catalog.module_of("moss-preview-sgl-xpu", "stt_stream"), "preview_sgl")


if __name__ == "__main__":
    unittest.main()
