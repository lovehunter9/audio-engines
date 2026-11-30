import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "needs torch")
class ConvBucketTests(unittest.TestCase):
    """Padding the time axis to a bucket and cropping back keeps every output sample."""

    @classmethod
    def setUpClass(cls):
        from wrapper import conv_buckets

        conv_buckets.install(1.25, devices=("cpu",))
        cls.cb = conv_buckets

    def _same(self, conv, n):
        import torch

        torch.manual_seed(n)
        x = torch.randn(1, conv.in_channels, n)
        with torch.inference_mode():
            want = self.cb.unpatched(conv, x)
            got = conv(x)
        self.assertEqual(tuple(got.shape), tuple(want.shape), (conv, n))
        self.assertTrue(torch.allclose(got, want, atol=1e-5), (conv, n, (got - want).abs().max()))

    def test_convs_keep_their_output(self):
        from torch import nn

        convs = [
            nn.Conv1d(4, 6, 7, padding=3),
            nn.Conv1d(4, 6, 3, padding=2, dilation=2),
            nn.Conv1d(4, 6, 4, stride=2, padding=1),
            nn.Conv1d(4, 4, 3, padding=1, groups=4),
            nn.Conv1d(4, 6, 1),
            nn.ConvTranspose1d(4, 6, 20, stride=10, padding=5, output_padding=1),
            nn.ConvTranspose1d(4, 6, 3, stride=2, padding=1, output_padding=1),
        ]
        for conv in convs:
            for n in (2, 15, 16, 17, 31, 173, 1000):
                self._same(conv, n)

    def test_buckets_cover_every_length_once(self):
        cb = self.cb
        for n in range(1, 5000):
            b = cb.bucket(n)
            self.assertGreaterEqual(b, n)
            self.assertEqual(cb.bucket(b), b, n)
            self.assertLessEqual(b, max(cb.FLOOR, n * 1.25 + 1), n)
        steps = cb.buckets(10, 4000)
        self.assertEqual(steps, sorted(set(steps)))
        self.assertGreaterEqual(steps[-1], 4000)
        self.assertLess(len(steps), 40)

    def test_warm_compiles_each_bucket_in_range(self):
        import torch
        from torch import nn

        model = nn.Sequential(nn.Conv1d(2, 2, 3, padding=1), nn.Conv1d(2, 2, 3, padding=1))

        def calibrate():
            with torch.inference_mode():
                model(torch.zeros(1, 2, 40))
                model(torch.zeros(1, 2, 300))

        n = self.cb.warm(model, calibrate)
        self.assertEqual(n, len(self.cb.buckets(20, 300)))


if __name__ == "__main__":
    unittest.main()
