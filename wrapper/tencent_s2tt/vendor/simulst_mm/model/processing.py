"Audio feature methods used by the native translator."

from __future__ import annotations
import numpy as np
import torch


class SpeechMultiModalProcessor:
    def _mel_length(self, num_samples: int, hop_length: int) -> int:
        "Round the padded waveform up to a whole number of hops."
        return -(-num_samples // hop_length) * hop_length

    def _mel_features(self, audios) -> tuple[list[torch.Tensor], list[int]]:
        feature_extractor = self.info.get_feature_extractor()
        hop_length = self.info.get_hop_length()
        sampling_rate = self.info.get_sampling_rate()

        features: list[torch.Tensor] = []
        token_lens: list[int] = []
        for audio in audios:
            waveform = np.asarray(audio, dtype=np.float32)
            extracted = feature_extractor(
                [waveform],
                sampling_rate=sampling_rate,
                return_attention_mask=True,
                padding="max_length",
                max_length=self._mel_length(len(waveform), hop_length),
                return_tensors="pt",
            )
            length = int(extracted["attention_mask"].sum())
            features.append(extracted["input_features"][0, :, :length].contiguous())
            token_lens.append(self.info.tokens_per_chunk(len(waveform)))
        return features, token_lens
