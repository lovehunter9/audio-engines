"""Turns one audio clip into the MOSS-Transcribe-preview prompt and its mel feature."""

import io

import librosa
import numpy as np
import pybase64
import soundfile as sf
import torch
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.utils import load_audio
from transformers import WhisperFeatureExtractor

from moss_preview_sgl.common import (
    AUDIO_END_ID,
    AUDIO_PAD_ID,
    AUDIO_START_ID,
    HOP_LENGTH,
    N_FFT,
    NUM_MEL_BINS,
    SAMPLE_RATE,
    build_input_ids,
)
from moss_preview_sgl.models.moss_preview import MossForCausalLM


class MossPreviewProcessor(BaseMultimodalProcessor):
    models = [MossForCausalLM]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=NUM_MEL_BINS,
            sampling_rate=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT,
        )

    @staticmethod
    def _load(audio) -> np.ndarray:
        """Decode and resample like librosa.load (soxr), which the reference pipeline uses."""
        if isinstance(audio, np.ndarray):
            return audio
        if isinstance(audio, str) and audio.startswith("data:"):
            audio = pybase64.b64decode(audio.split(",", 1)[1], validate=True)
        if not isinstance(audio, bytes):
            return load_audio(audio, SAMPLE_RATE)
        try:
            wave, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        except sf.LibsndfileError:
            return load_audio(audio, SAMPLE_RATE)
        wave = wave.mean(axis=1)
        if sr != SAMPLE_RATE:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=SAMPLE_RATE)
        return wave

    def _mel(self, audio) -> np.ndarray:
        wave = np.asarray(self._load(audio), dtype=np.float32).reshape(-1)
        return self.feature_extractor._np_extract_fbank_features(wave[None], device="cpu")[0]

    async def process_mm_data_async(self, audio_data, input_text, request_obj, **kwargs):
        if not audio_data:
            return None
        clips = audio_data if isinstance(audio_data, list) else [audio_data]
        if len(clips) != 1:
            raise ValueError("MOSS-Transcribe-preview takes exactly one audio clip per request")
        mel = self._mel(clips[0])
        input_ids, offset = build_input_ids(mel.shape[-1])
        item = MultimodalDataItem(
            modality=Modality.AUDIO,
            offsets=[offset],
            feature=torch.from_numpy(mel).to(torch.bfloat16).unsqueeze(0),
        )
        return MultimodalProcessorOutput(
            mm_items=[item],
            input_ids=input_ids,
            audio_start_id=AUDIO_START_ID,
            audio_token_id=AUDIO_PAD_ID,
            audio_end_id=AUDIO_END_ID,
        )
