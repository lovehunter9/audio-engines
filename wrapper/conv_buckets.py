"""Conv1d / ConvTranspose1d on XPU with the time axis padded to a few lengths.

oneDNN on XPU builds a primitive for every input length it sees, about 8 ms each; Kokoro runs
93 convolutions per utterance, so every sentence of a new length paid ~0.8 s. Trailing zeros
are what a zero-padded conv reads past the end anyway, so cropping the output back to the
unpadded length gives the same numbers, and the set of lengths is small enough to warm at load.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

FLOOR = 16

_ratio = 1.25
_devices = ("xpu",)
_unpatched = {}


def bucket(n):
    if n <= FLOOR:
        return FLOOR
    return int(FLOOR * _ratio ** math.ceil(math.log(n / FLOOR, _ratio) - 1e-9))


def buckets(lo, hi):
    out, b = [], bucket(max(1, lo))
    while True:
        out.append(b)
        if b >= hi:
            return out
        b = bucket(b + 1)


def out_len(conv, n):
    k, s, p, d = conv.kernel_size[0], conv.stride[0], conv.padding[0], conv.dilation[0]
    if isinstance(conv, nn.ConvTranspose1d):
        return (n - 1) * s - 2 * p + d * (k - 1) + conv.output_padding[0] + 1
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def _padded(x):
    n = x.shape[-1]
    m = bucket(n)
    return (F.pad(x, (0, m - n)) if m > n else x), n


def install(ratio=1.25, devices=("xpu",)):
    """Patch the two classes for the life of the process; idempotent."""
    global _ratio, _devices
    if ratio <= 1.0:
        raise ValueError("bucket ratio must be above 1.0, got %r" % ratio)
    _ratio = float(ratio)
    _devices = tuple(devices)
    if _unpatched:
        return
    conv_fwd = nn.Conv1d._conv_forward
    tconv_fwd = nn.ConvTranspose1d.forward
    _unpatched[nn.Conv1d] = lambda self, x: conv_fwd(self, x, self.weight, self.bias)
    _unpatched[nn.ConvTranspose1d] = lambda self, x: tconv_fwd(self, x)

    def conv(self, x, weight, bias):
        if x.device.type not in _devices or self.padding_mode != "zeros" or isinstance(self.padding, str):
            return conv_fwd(self, x, weight, bias)
        x, n = _padded(x)
        return conv_fwd(self, x, weight, bias)[..., : out_len(self, n)]

    def tconv(self, x, output_size=None):
        if x.device.type not in _devices or output_size is not None:
            return tconv_fwd(self, x, output_size)
        x, n = _padded(x)
        return tconv_fwd(self, x)[..., : out_len(self, n)]

    nn.Conv1d._conv_forward = conv
    nn.ConvTranspose1d.forward = tconv


def unpatched(conv, x):
    """The conv as torch computes it, bypassing the padding; for tests and warming."""
    return _unpatched[type(conv)](conv, x)


def warm(model, calibrate):
    """calibrate() runs the shortest and the longest input the engine will be asked for; every
    conv then compiles each bucket in [half its shortest, its longest]. Returns how many."""
    seen = {}
    convs = [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))]

    def note(mod, inp):
        n = inp[0].shape[-1]
        lo, hi = seen.get(mod, (n, n))
        seen[mod] = (min(lo, n), max(hi, n))

    hooks = [m.register_forward_pre_hook(note) for m in convs]
    try:
        calibrate()
    finally:
        for h in hooks:
            h.remove()
    done = set()
    for mod, (lo, hi) in seen.items():
        w = mod.weight
        for b in buckets(lo // 2, hi):
            key = (type(mod), tuple(w.shape), mod.stride, mod.padding, mod.dilation, mod.groups, b)
            if key in done:
                continue
            done.add(key)
            with torch.inference_mode():
                unpatched(mod, torch.zeros(1, mod.in_channels, b, device=w.device, dtype=w.dtype))
    return len(done)
