"Isolated, non-silent acoustic input used only for backend kernel preparation."

import numpy as np


def waveform(seconds=2.0):
    t = np.arange(round(16000 * seconds), dtype=np.float32) / 16000
    envelope = np.minimum(1.0, t * 20) * np.minimum(1.0, (seconds - t) * 20)
    return (
        0.08
        * envelope
        * (np.sin(2 * np.pi * 173 * t) + 0.4 * np.sin(2 * np.pi * 311 * t))
    ).astype(np.float32)
