"Streaming conversation state for the native translation backend."

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from .audio import part
from .vad import create_activity, FireRedNonstreamActivity
from .noise import (
    speech_audio,
    mask_spans,
    padded_st_audio,
    speech_stats,
    detect_st_blocks,
    short_speech_policy,
)

ChatAPI = None

SRC = "<｜hy_place▁holder▁no▁790｜>"
TGT = "<｜hy_place▁holder▁no▁791｜>"
EOT = "<｜hy_EOT｜>"
EOS = "<｜hy_end▁of▁sentence｜>"
INSTRUCTIONS = {
    "zh-en": "请完成下面的同声传译任务，将陆续收到的语音翻译成英文。请结合上下文边听边译，输出能够确定的译文，不必等待整句结束。",
    "en-zh": "请完成下面的同声传译任务，将陆续收到的语音翻译成中文。请结合上下文边听边译，输出能够确定的译文，不必等待整句结束。",
}
ST_INSTRUCTIONS = {
    "zh-en": "把这段语音翻译成英文，要全部输出，不要分块。",
    "en-zh": "把这段语音翻译成中文，要全部输出，不要分块。",
}


def validate_mode(mode, direction, settings):
    if mode not in settings.models:
        raise ValueError(f"模型模式未配置: {mode}")
    if direction not in INSTRUCTIONS:
        raise ValueError("direction 必须为 zh-en 或 en-zh")


def split_reply(text, mode):
    text = text.removesuffix(EOT).removesuffix(EOS)
    if mode == "target_only":
        if SRC in text or TGT in text:
            raise ValueError("模型返回了源文分隔符，请将 mode 改为 source_target")
        return "", text
    text = text.removeprefix(SRC)
    if not text:
        return "", ""
    if TGT not in text:
        raise ValueError(
            "source_target 回答缺少TGT标记，检查模型模式、chat template及输出token上限"
        )
    source, target = text.split(TGT, 1)
    if SRC in target or TGT in target:
        raise ValueError("模型重复输出字段分隔符")
    return source, target


@dataclass
class Reply:
    source: str
    text: str
    raw: str
    ids: list[int]
    stop: str | int | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"


class VLLMSession:
    "One source timeline and one outstanding model call per session."

    def __init__(self, model, settings, mode, direction, http=None):
        self.settings, self.mode, self.direction = settings, mode, direction
        self.api = ChatAPI(model, settings, mode, direction, http)
        self.messages = []
        self.buffer = np.empty(0, dtype=np.float32)
        self.cursor = self.index = self.run = self.run_samples = self.voiced_waits = 0
        self.voiced_wait_samples = 0
        self.pending = []
        self.last_emit = None
        self.continuous_silence = 0
        self.full_text = self.full_source = ""
        self.source_segments = []
        self.closed = self.eof = False
        self.pending_attempt_key = None
        self.skipped_ms = self.empty_st_resets = self.st_count = 0
        self.activity = None
        self.preroll = np.empty(0, dtype=np.float32)
        self.session_has_speech = False
        self.last_completion_tokens = 0
        self.st_activity = None
        self.voice_revision = 0
        self.rejected_voice_revision = None

    async def prepare(self):
        if self.activity is None:
            self.activity = await asyncio.to_thread(create_activity, self.settings)

    def ready(self):
        fields = (
            "chunk_ms",
            "first_chunk_ms",
            "model_audio_format",
            "audio_mode",
            "st_context",
            "st_wait_chunks",
            "window_seconds",
            "vad_preroll_enabled",
            "simulst_crop_speech",
            "repetition_penalty",
            "st_repetition_penalty",
            "reset_after_audible_st",
            "reset_after_silence_st",
            "reset_after_empty_st",
            "st_fallback_max_seconds",
            "st_trim_trailing_silence",
            "vad_mode",
            "vad_threshold",
            "vad_release_threshold",
            "vad_pad_ms",
            "vad_leading_pad_ms",
            "vad_full_chunk_speech_ms",
            "vad_cpu_threads",
            "silence_rms",
            "trailing_silence_seconds",
            "skip_initial_silence",
            "post_speech_silence_mode",
            "st_vad_mode",
            "st_vad_threshold",
            "wait_fallback_seconds",
        )
        return {
            "event": "ready",
            "backend": "vllm",
            "mode": self.mode,
            "direction": self.direction,
            "sample_rate": 16000,
            "input_format": "f32le",
            "greedy": True,
            "time_rollover_enabled": self.settings.window_seconds > 0,
            "vad_device": "cpu"
            if self.settings.vad_mode in {"silero", "firered"}
            else None,
            **{key: getattr(self.settings, key) for key in fields},
        }

    def reset(self, event=None, reason="manual"):
        self.messages = []
        self.run_samples = 0
        self.last_emit = None
        self.preroll = self.preroll[:0]
        self.last_completion_tokens = 0
        self.continuous_silence = 0
        self.run += 1
        if not self.pending:
            self.voiced_waits = 0
            self.voiced_wait_samples = 0
            self.pending_attempt_key = None
            self.rejected_voice_revision = None
        if event is not None:
            event.update(
                window_reset=True,
                restart_reason=reason,
                recovery_context_retained=False,
                next_run=self.run,
            )

    def discard(self, blocks, event, reason):
        if not blocks:
            return
        count = sum(b[2] for b in blocks) // 16
        self.skipped_ms += count
        event.update(
            skipped_untranslated_audio_ms=event.get("skipped_untranslated_audio_ms", 0)
            + count,
            skipped_untranslated_start_ms=blocks[0][0] // 16,
            skipped_untranslated_end_ms=(blocks[-1][0] + blocks[-1][2]) // 16,
            recovery_warning=reason,
        )

    async def push(self, pcm):
        if self.closed or self.eof:
            raise ValueError("会话已结束")
        self.buffer = np.concatenate((self.buffer, pcm))
        while len(self.buffer):
            size = (
                self.settings.first_chunk_ms
                if self.index == 0
                else self.settings.chunk_ms
            ) * 16
            if len(self.buffer) < size:
                break
            chunk, self.buffer = self.buffer[:size], self.buffer[size:]
            yield await self.step(chunk, size)

    def user_turn(self, samples):
        parts = (
            []
            if self.messages
            else [{"type": "text", "text": INSTRUCTIONS[self.direction]}]
        )
        return {
            "role": "user",
            "content": parts + [part(samples, self.settings.model_audio_format)],
        }

    async def step(self, samples, valid, *, final=False):
        begin = self.cursor
        self.cursor += valid
        await self.prepare()
        if self.settings.vad_mode in {"silero", "firered"}:
            activity = await asyncio.to_thread(
                self.activity.analyze, samples[:valid], begin
            )
        else:
            activity = self.activity.analyze(samples[:valid], begin)
        speech_mask = activity.pop("_vad_speech_mask", None)
        raw_speech_mask = activity.pop("_vad_raw_speech_mask", None)
        st_metadata = None
        if (
            self.settings.st_crop_enabled
            or self.settings.st_vad_mode == "firered_nonstream"
        ):
            raw_mask = raw_speech_mask if raw_speech_mask is not None else speech_mask
            if raw_mask is None:
                raise RuntimeError("ST人声裁剪需要VAD返回人声范围")
            if len(raw_mask) != valid:
                raise RuntimeError("ST人声范围与真实音频长度不一致")
            st_metadata = {
                "original": samples[:valid].copy(),
                "speech_spans": mask_spans(raw_mask, begin),
            }
        silent = activity["is_silence"]
        mask_enabled = bool(
            self.settings.post_speech_silence_mode == "zero_fill"
            and (self.session_has_speech or not silent)
        )
        if not silent:
            self.session_has_speech = True
            self.voice_revision += 1
        self.continuous_silence = (
            activity.get(
                "vad_trailing_silence_samples", self.continuous_silence + valid
            )
            if silent
            else 0
        )
        event = {
            "event": "chunk",
            "index": self.index,
            "start_ms": begin // 16,
            "end_ms": self.cursor // 16,
            "model_audio_ms": len(samples) // 16,
            "final_padding_ms": (len(samples) - valid) // 16,
            "action": "WAIT",
            "text": "",
            "run": self.run,
            **activity,
        }
        model_samples = samples
        zeroed_samples = 0
        if mask_enabled:
            if speech_mask is None:
                if silent:
                    model_samples = np.zeros_like(samples)
                    zeroed_samples = len(samples)
            else:
                mask = np.zeros(len(samples), dtype=np.bool_)
                count = min(len(mask), len(speech_mask))
                mask[:count] = speech_mask[:count]
                if self.settings.vad_leading_pad_ms and mask.any():
                    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
                    for start in starts:
                        mask[
                            max(
                                0,
                                int(start)
                                - round(self.settings.vad_leading_pad_ms * 16),
                            ) : int(start)
                        ] = True
                raw_longest = 0
                if raw_speech_mask is not None and len(raw_speech_mask):
                    raw = np.asarray(raw_speech_mask[: len(samples)], dtype=np.bool_)
                    edges = np.flatnonzero(
                        np.diff(np.r_[False, raw, False].astype(np.int8))
                    )
                    if len(edges) >= 2:
                        raw_longest = int((edges[1::2] - edges[::2]).max())
                full_chunk_passthrough = (
                    len(samples) == self.settings.chunk_ms * 16
                    and self.settings.vad_full_chunk_speech_ms > 0
                    and raw_longest
                    >= round(self.settings.vad_full_chunk_speech_ms * 16)
                )
                activity["vad_raw_longest_speech_ms"] = raw_longest // 16
                activity["vad_full_chunk_passthrough"] = bool(full_chunk_passthrough)
                if not full_chunk_passthrough:
                    zeroed_samples = int((~mask).sum())
                    if zeroed_samples:
                        model_samples = samples.copy()
                        model_samples[~mask] = 0
                event.update(
                    vad_raw_longest_speech_ms=raw_longest // 16,
                    vad_full_chunk_passthrough=bool(full_chunk_passthrough),
                )
        zero_filled = zeroed_samples == len(samples) and bool(len(samples))
        event.update(
            post_speech_silence_mode=self.settings.post_speech_silence_mode,
            silence_zero_filled=zero_filled,
            silence_partially_zero_filled=0 < zeroed_samples < len(samples),
            silence_zero_filled_ms=zeroed_samples // 16,
            model_audio_rms=float(np.sqrt(np.mean(model_samples**2)))
            if len(model_samples)
            else 0.0,
        )
        self.index += 1
        retained_spans = None
        if self.settings.audio_mode == "noise_resistant":
            if speech_mask is None:
                raise RuntimeError("抗噪模式要求VAD返回逐采样人声范围")
            if self.settings.simulst_crop_enabled:
                model_samples, retained_spans = speech_audio(
                    samples[:valid],
                    speech_mask,
                    start_sample=begin,
                    leading_samples=round(self.settings.vad_leading_pad_ms * 16),
                )
                event.update(
                    audio_mode="noise_resistant",
                    model_audio_ms=len(model_samples) / 16,
                    final_padding_ms=0,
                    vad_removed_ms=(valid - len(model_samples)) / 16,
                    retained_source_spans_ms=[
                        [a / 16, b / 16] for a, b in retained_spans
                    ],
                    model_audio_rms=float(np.sqrt(np.mean(model_samples**2)))
                    if len(model_samples)
                    else 0.0,
                )
            else:
                event.update(audio_mode="noise_resistant", vad_removed_ms=0)

            skip_chunk = (
                not len(model_samples) if self.settings.simulst_crop_enabled else silent
            )
            if skip_chunk:
                event.update(
                    silence_skipped=True,
                    model_invoked=False,
                    audible_wait_chunks=self.voiced_waits,
                )
                if self.pending:
                    self.pending.append(
                        (begin, model_samples, valid, True, retained_spans, st_metadata)
                    )
                    self.run_samples += valid
                    if final or (
                        self.settings.trailing_silence_seconds
                        and self.continuous_silence
                        >= self.settings.trailing_silence_seconds * 16000
                    ):
                        await self.flush(
                            event,
                            force=final,
                            trigger="eof" if final else "trailing_silence",
                        )
                    if (
                        not final
                        and self.settings.window_seconds
                        and self.run_samples >= self.settings.window_seconds * 16000
                    ):
                        await self.cut(event, "time_window")
                return event
        if silent and not self.messages and self.settings.skip_initial_silence:
            if self.settings.vad_mode == "silero" and self.settings.vad_preroll_enabled:
                self.preroll = samples[:valid][-self.settings.chunk_ms * 16 :].copy()
            event.update(
                silence_skipped=True,
                model_invoked=False,
                audible_wait_chunks=self.voiced_waits,
            )
            return event

        if not self.messages and len(self.preroll):
            model_samples = np.concatenate((self.preroll, model_samples))
            event["vad_preroll_ms"] = len(self.preroll) // 16
        self.preroll = self.preroll[:0]
        turn = self.user_turn(model_samples)
        budget = (
            await self.api.budget(self.messages + [turn])
            if self.settings.token_budget_enabled
            else None
        )
        if budget is not None and not budget.fits(self.settings.max_tokens):
            await self.cut(event, "token_budget_preflight")
            if retained_spans is None:
                model_samples = samples
            turn = self.user_turn(model_samples)
            budget = await self.api.budget([turn])
        event["run"] = self.run
        reply = await self.api.generate(self.messages + [turn], budget=budget)
        self.messages.append(turn)
        raw = (
            SRC + reply.raw.removeprefix(SRC)
            if self.mode == "source_target"
            else reply.raw
        )
        self.messages.append({"role": "assistant", "content": raw})

        block = (begin, model_samples.copy(), valid, silent)
        self.pending.append(
            block if st_metadata is None else (*block, retained_spans, st_metadata)
        )
        self.run_samples += valid
        self.last_completion_tokens = reply.completion_tokens
        event.update(
            model_invoked=True,
            model_audio_ms=len(model_samples) / 16,
            stop_reason=reply.stop,
            generated_token_ids=reply.ids,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            effective_max_model_len=budget.max_model_len if budget else None,
        )
        self.publish_source(reply.source, event, [(begin, None, valid)])
        if reply.text.strip():
            self.commit(reply, event)
        elif not silent:
            self.voiced_waits += 1
            self.voiced_wait_samples += valid
        event["audible_wait_chunks"] = self.voiced_waits
        event["audible_wait_ms"] = self.voiced_wait_samples // 16
        periodic = (
            self.settings.st_wait_chunks
            and self.voiced_waits >= self.settings.st_wait_chunks
        )
        if self.settings.wait_fallback_seconds is not None:
            periodic = (
                self.settings.wait_fallback_seconds > 0
                and self.voiced_wait_samples
                >= self.settings.wait_fallback_seconds * 16000
            )
        silence_end = (
            self.voiced_waits
            and silent
            and self.settings.trailing_silence_seconds > 0
            and self.continuous_silence
            >= self.settings.trailing_silence_seconds * 16000
        )
        prior_run = self.run
        if not reply.text.strip() and (periodic or silence_end or final):
            trigger = (
                "audible_wait"
                if periodic
                else "trailing_silence"
                if silence_end
                else "eof"
            )
            await self.flush(event, force=final, trigger=trigger)
        if self.run == prior_run and not final:
            if reply.finish_reason == "length":
                event["output_truncated"] = True
                await self.cut(event, "max_tokens")
            elif (
                self.settings.window_seconds
                and self.run_samples >= self.settings.window_seconds * 16000
            ):
                await self.cut(event, "time_window")
            elif (
                budget is not None
                and reply.prompt_tokens
                + reply.completion_tokens
                + self.settings.context_reserve_tokens
                >= budget.max_model_len
            ):
                await self.cut(event, "token_budget")
        elif reply.finish_reason == "length":
            event["output_truncated"] = True
        return event

    async def cut(self, event, reason):
        run = self.run
        if any(not b[3] for b in self.pending):
            await self.flush(event, force=True, trigger=reason)
        if reason == "time_window" and self.pending:
            self.discard(
                [b for b in self.pending if not b[3]], event, "window_limit_unresolved"
            )
            self.pending = []
        if self.run == run:
            self.reset(event, reason)
        event["window_cut_trigger"] = reason

        if self.pending and all(b[3] for b in self.pending):
            self.pending = []
            self.voiced_waits = 0
            self.voiced_wait_samples = 0

    def source_for_blocks(self, blocks):
        return "".join(
            text
            for a, b, text in self.source_segments
            if any(a < block[0] + block[2] and b > block[0] for block in blocks)
        )

    def publish_source(self, text, event, blocks):
        "Source output is independent of target WAIT/EMIT decisions."
        if self.mode != "source_target" or not text or not blocks:
            return
        previous = self.full_source
        start = blocks[0][0]
        end = blocks[-1][0] + blocks[-1][2]
        self.source_segments = [
            (a, b, t) for a, b, t in self.source_segments if b <= start or a >= end
        ]
        self.source_segments.append((start, end, text))
        self.source_segments.sort(key=lambda part: part[0])
        self.full_source = "".join(t for _, _, t in self.source_segments)
        if self.full_source == previous:
            return
        if self.full_source.startswith(previous) and "source_text_full" not in event:
            event["source_text"] = (
                event.get("source_text", "") + self.full_source[len(previous) :]
            )
        else:
            event["source_text"] = ""
            event["source_text_full"] = self.full_source

    def commit(self, reply, event, *, context=None, recovered_audio=None):
        self.full_text += reply.text
        event["text"] = event.get("text", "") + reply.text
        event["action"] = "EMIT"
        blocks = recovered_audio if recovered_audio is not None else self.pending
        previous = context or {"audio": [], "source": "", "text": ""}
        self.last_emit = {
            "audio": previous["audio"] + list(blocks),
            "source": previous["source"] + self.source_for_blocks(blocks),
            "text": previous["text"] + reply.text,
        }
        self.pending = []
        self.voiced_waits = 0
        self.voiced_wait_samples = 0
        self.pending_attempt_key = None
        self.rejected_voice_revision = None

    async def flush(self, event, *, force=False, trigger="eof"):
        original = list(self.pending)
        blocks = list(original)
        if self.settings.st_trim_trailing_silence:
            while blocks and blocks[-1][3]:
                blocks.pop()
        if not blocks or not any(not b[3] for b in blocks):
            return
        if self.rejected_voice_revision == self.voice_revision and not self.eof:
            event.update(
                st_fallback_skipped="short_speech_rejection_waiting_for_new_voice",
                st_output_rejected_audio_unchanged=True,
            )
            return
        trimmed_ms = sum(b[2] for b in original[len(blocks) :]) // 16
        cap = round(self.settings.st_fallback_max_seconds * 16000)
        dropped = []
        while cap and len(blocks) > 1 and sum(b[2] for b in blocks) > cap:
            dropped.append(blocks.pop(0))
        if dropped:
            self.discard(dropped, event, "st_audio_limit")
            self.pending = self.pending[len(dropped) :]
        key = (blocks[0][0], blocks[-1][0] + blocks[-1][2])
        if key == self.pending_attempt_key and not force:
            event["st_fallback_skipped"] = "unchanged_audio"
            return
        self.pending_attempt_key = key
        context = self.last_emit if self.settings.st_context else None
        all_blocks = (context["audio"] if context else []) + blocks
        samples = np.concatenate([b[1][: b[2]] for b in all_blocks])
        guard_stats = None
        st_vad = None
        crop_blocks = all_blocks
        has_long_chunk = (
            any(
                b[2] == self.settings.chunk_ms * 16
                and len(b) > 5
                and any(
                    end - start >= self.settings.vad_full_chunk_speech_ms * 16
                    for start, end in b[5]["speech_spans"]
                )
                for b in blocks
            )
            if self.settings.vad_full_chunk_speech_ms > 0
            else False
        )
        if self.settings.st_vad_mode == "firered_nonstream":
            if self.st_activity is None:
                self.st_activity = await asyncio.to_thread(
                    FireRedNonstreamActivity,
                    self.settings.st_vad_model_path,
                    self.settings.st_vad_threshold,
                    cpu_threads=self.settings.vad_cpu_threads,
                )
            crop_blocks, st_vad = await detect_st_blocks(all_blocks, self.st_activity)
            event.update(st_vad)

            guard_stats = speech_stats(crop_blocks[-len(blocks) :])
            if not guard_stats["st_vad_segments"]:
                event.update(
                    st_vad_rejected=True,
                    st_fallback_skipped="nonstream_vad_no_speech",
                    st_fallback_audio_ms=sum(b[2] for b in blocks) / 16,
                )
                return
        if self.settings.st_crop_enabled and (
            st_vad is not None or not self.settings.simulst_crop_enabled
        ):
            if self.settings.audio_mode == "standard":
                samples, kept = padded_st_audio(
                    crop_blocks, round(self.settings.st_segment_pad_ms * 16)
                )
            else:
                samples, kept = padded_st_audio(
                    crop_blocks,
                    round(self.settings.vad_leading_pad_ms * 16),
                    round(self.settings.vad_pad_ms * 16),
                )
        elif self.settings.simulst_crop_enabled:
            kept = [span for block in all_blocks for span in block[4]]
        elif self.settings.st_crop_enabled:
            samples, kept = padded_st_audio(
                all_blocks, round(self.settings.st_segment_pad_ms * 16)
            )
        if self.settings.st_crop_enabled:
            if guard_stats is None:
                guard_stats = speech_stats(blocks)
            event.update(
                st_model_audio_ms=len(samples) / 16,
                st_vad_removed_ms=(sum(b[2] for b in all_blocks) - len(samples)) / 16,
                st_retained_source_spans_ms=[[a / 16, b / 16] for a, b in kept],
                st_segment_pad_ms=(
                    self.settings.st_segment_pad_ms
                    if self.settings.audio_mode == "standard"
                    else None
                ),
            )
            if not len(samples):
                event.update(
                    st_fallback_skipped="no_speech_after_crop", st_vad_rejected=True
                )
                return
        parts = [{"type": "text", "text": ST_INSTRUCTIONS[self.direction]}]
        parts += [
            part(samples[i : i + 480000], self.settings.model_audio_format)
            for i in range(0, len(samples), 480000)
        ]
        messages = [{"role": "user", "content": parts}]
        penalty = self.settings.st_repetition_penalty
        kwargs = {
            "max_tokens": self.settings.st_max_tokens,
            "repetition_penalty": penalty,
            "st": True,
        }
        if context and self.mode == "source_target":
            source_reply = await self.api.generate(
                messages, prefix=SRC + context["source"], source_phase=True, **kwargs
            )
            prefix = (
                SRC + context["source"] + source_reply.source + TGT + context["text"]
            )
            target = await self.api.generate(
                messages, prefix=prefix, target_only=True, **kwargs
            )
            reply = Reply(
                source_reply.source,
                target.text,
                target.raw,
                target.ids,
                target.stop,
                target.prompt_tokens,
                target.completion_tokens,
                target.finish_reason,
            )
        elif context:
            reply = await self.api.generate(
                messages, prefix=context["text"], target_only=True, **kwargs
            )
        else:
            reply = await self.api.generate(messages, **kwargs)
        self.st_count += 1
        event.update(
            st_attempted=True,
            st_context_used=context is not None,
            recovery_trigger=trigger,
            st_audio_ms=sum(b[2] for b in blocks) // 16,
            st_trimmed_silence_ms=trimmed_ms,
            st_generated_token_ids=reply.ids,
            st_stop_reason=reply.stop,
            st_prompt_tokens=reply.prompt_tokens,
            st_completion_tokens=reply.completion_tokens,
            st_context_audio_ms=sum(b[2] for b in context["audio"]) // 16
            if context
            else 0,
        )
        self.publish_source(reply.source, event, blocks)
        guard_stats = guard_stats if guard_stats is not None else st_vad
        if self.settings.st_guard_enabled and guard_stats is not None:
            policy = short_speech_policy(
                guard_stats, self.direction, has_long_chunk, trigger
            )
            limit = policy["st_short_speech_token_limit"]
            visible = (
                (await self.api.tokenize(reply.text))["count"] if reply.text else 0
            )
            event.update(**policy, st_short_speech_output_tokens=visible)
            if limit is not None and visible > limit:
                self.rejected_voice_revision = self.voice_revision
                event.update(
                    st_output_rejected=True,
                    st_output_reject_reason="short_speech_excess_tokens",
                    st_rejected_text=reply.text,
                )
                return
        if reply.finish_reason == "length":
            event["st_output_truncated"] = True
        if not reply.text.strip():
            event.update(
                st_empty=True, unresolved_audio_ms=sum(b[2] for b in blocks) // 16
            )
            if self.settings.reset_after_empty_st:
                self.discard(self.pending, event, "st_empty_reset")
                self.pending = []
                self.empty_st_resets += 1
                self.reset(event, "st_empty_reset")
            return
        self.commit(reply, event, context=context, recovered_audio=blocks)
        event["recovery"] = "st"
        should_reset = (
            (trigger == "audible_wait" and self.settings.reset_after_audible_st)
            or (trigger == "trailing_silence" and self.settings.reset_after_silence_st)
            or reply.finish_reason == "length"
        )
        if should_reset:
            reason = (
                "st_audible_reset" if trigger == "audible_wait" else "st_silence_reset"
            )
            self.reset(
                event, "st_max_tokens" if reply.finish_reason == "length" else reason
            )
        else:
            if self.messages and self.messages[-1]["role"] == "assistant":
                self.messages[-1]["content"] = (
                    SRC + reply.source + TGT + reply.text
                    if self.mode == "source_target"
                    else reply.text
                )
            event["recovery_context_retained"] = True

    async def finish(self):
        if self.eof:
            return
        self.eof = True
        if len(self.buffer):
            valid = len(self.buffer)
            size = (
                self.settings.first_chunk_ms
                if self.index == 0
                else self.settings.chunk_ms
            ) * 16
            data = np.pad(self.buffer, (0, size - valid))
            self.buffer = self.buffer[:0]
            yield await self.step(data, valid, final=True)
        elif self.pending:
            event = {
                "event": "flush",
                "text": "",
                "action": "WAIT",
                "end_ms": self.cursor // 16,
            }
            await self.flush(event, force=True, trigger="eof")
            yield event
        event = {
            "event": "done",
            "full_text": self.full_text,
            "duration_ms": self.cursor // 16,
            "num_chunks": self.index,
            "window_resets": self.run,
            "st_recovery_count": self.st_count,
            "empty_st_reset_count": self.empty_st_resets,
            "skipped_untranslated_audio_ms": self.skipped_ms,
            "unresolved_audio_ms": sum(b[2] for b in self.pending if not b[3]) // 16,
        }
        if self.mode == "source_target":
            event["source_text"] = self.full_source
        yield event

    async def close(self):
        self.closed = True
        await self.api.close()
