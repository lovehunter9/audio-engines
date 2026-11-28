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
