"""Carry existing R2T2 VAD source positions alongside unchanged ASR updates."""
import json
from collections import OrderedDict


class VoiceTimeline:
    def __init__(self):
        self.samples = 0
        self.spans = []
        self.available = True

    def observe(self, results, samples):
        begin = self.samples
        self.samples += samples
        if not isinstance(results, (list, tuple)):
            self.available = False
            return
        for index, result in enumerate(results):
            if not result.is_speech:
                continue
            start, end = begin + index * 160, min(self.samples, begin + (index + 1) * 160)
            if start >= end:
                self.available = False
                continue
            if self.spans and start <= self.spans[-1][1]:
                self.spans[-1][1] = max(end, self.spans[-1][1])
            elif len(self.spans) < 128:
                self.spans.append([start, end])
            else:
                self.available = False

    def take(self):
        value = {'source_end_ms': self.samples / 16, 'speech_spans_ms':
                 [[a / 16, b / 16] for a, b in self.spans],
                 'speech_timing_available': self.available,
                 'detector': 'r2t2_existing_firered_vad_10ms'}
        self.spans = []
        self.available = True
        return value


def install_bridge(server):
    from inference import asr
    original_parse = asr.parse_r2t2_message
    original_update = server.SpeechSession._on_asr_update
    pending = OrderedDict()

    def parse(raw):
        update = original_parse(raw)
        try:
            payload = json.loads(raw)
            timing = payload.get('msg', {}).get('speech_timing')
        except (TypeError, ValueError, AttributeError):
            return update
        if not isinstance(timing, dict):
            return update
        key = str(payload.get('requestId', ''))
        row = pending.setdefault(key, {'spans': [], 'available': True})
        while len(pending) > 16:
            pending.popitem(last=False)
        spans = timing.get('speech_spans_ms', [])
        row['available'] &= timing.get('speech_timing_available') is True and isinstance(spans, list)
        if isinstance(spans, list):
            if len(row['spans']) + len(spans) > 512:
                row['available'] = False
            else:
                row['spans'].extend(spans)
        if update is not None and update.text.strip():
            evidence = dict(timing, speech_spans_ms=list(row['spans']),
                            speech_timing_available=row['available'],
                            is_silence=not row['spans'])
            object.__setattr__(update, 'speech_timing', evidence)
            row['spans'] = []
            row['available'] = True
        return update

    async def on_update(self, value):
        timing = getattr(value, 'speech_timing', None)
        if value.text.strip() and timing is not None:
            await self.send({'type': 'speech_activity', **timing})
        return await original_update(self, value)

    asr.parse_r2t2_message = parse
    server.SpeechSession._on_asr_update = on_update
