"""Observe the existing VAD without changing its input, result or decisions."""
from collections import OrderedDict

class ObservedActivity:
    def __init__(self, activity):
        self.activity = activity
        self.observations = OrderedDict()

    def __getattr__(self, name):
        return getattr(self.activity, name)

    def analyze(self, waveform, start_sample):
        result = self.activity.analyze(waveform, start_sample)
        end_sample = start_sample + len(waveform)
        mask = result.get('_vad_raw_speech_mask')
        spans = []
        available = mask is not None and len(mask) == len(waveform)
        if available and not result['is_silence']:
            values = mask.tolist() if hasattr(mask, 'tolist') else mask
            begin = None
            for index, voiced in enumerate(values):
                if voiced and begin is None:
                    begin = index
                elif not voiced and begin is not None:
                    spans.append([(start_sample + begin) / 16, (start_sample + index) / 16])
                    begin = None
            if begin is not None:
                spans.append([(start_sample + begin) / 16, end_sample / 16])
        self.observations[(start_sample // 16, end_sample // 16)] = {
            'source_start_ms': start_sample / 16,
            'source_end_ms': end_sample / 16,
            'speech_spans_ms': spans[:64],
            'speech_timing_available': available and len(spans) <= 64,
            'is_silence': result['is_silence'],
            'detector': result.get('vad_mode'),
        }
        while len(self.observations) > 8:
            self.observations.popitem(last=False)
        return result

    def observation(self, event):
        return self.observations.get((event['start_ms'], event['end_ms']))
