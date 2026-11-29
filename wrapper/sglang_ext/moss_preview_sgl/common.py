"""Prompt layout and audio-length math shared by the model and the processor."""

SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_FFT = 400
NUM_MEL_BINS = 128

# chat_template_default.py: <|im_start|>user\n<|audio_start|> ... <|audio_end|><|im_end|>\n<|im_start|>assistant\n
PROMPT_PREFIX = [151644, 872, 198, 151669]
PROMPT_SUFFIX = [151670, 151645, 198, 151644, 77091, 198]
AUDIO_START_ID = 151669
AUDIO_END_ID = 151670
END_TOKEN_ID = 151645
# The checkpoint uses id 0 as the audio placeholder. Every placeholder is replaced by an
# audio embedding before the decoder runs, so any id works; <|vision_pad|> keeps 0 out of
# the scheduler's multimodal bookkeeping (where 0 reads as "no token") and stays decodable.
AUDIO_PAD_ID = 151654


def num_audio_tokens(mel_frames: int) -> int:
    leave = mel_frames % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_frames // 100) * 13


def attention_window_frames(mel_frames: int, chunk_frames: int = 100, minimum: int = 800) -> int:
    """n_window_infer that puts a whole clip in one audio-tower attention window.

    The reference pipeline runs the tower with sdpa, which ignores cu_seqlens, so every clip
    gets global attention; the leaderboard numbers come from that. SGLang honours the
    checkpoint's 800-frame windows, which shifts the audio features by ~30% and costs WER.
    """
    return max(minimum, -(-mel_frames // chunk_frames) * chunk_frames)


def build_input_ids(mel_frames: int) -> tuple[list[int], tuple[int, int]]:
    n = num_audio_tokens(mel_frames)
    start = len(PROMPT_PREFIX)
    ids = PROMPT_PREFIX + [AUDIO_PAD_ID] * n + PROMPT_SUFFIX
    return ids, (start, start + n - 1)
