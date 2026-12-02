"""Add metadata to the exact pinned services; inference statements stay intact."""
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
path = root / 'r2t2_ws_capacity.py'
source = path.read_text()
preparation = 'from session_prepare import install as install_session_prepare\ninstall_session_prepare(globals())\n\n'
original = source.replace(preparation, '')
if hashlib.sha256(original.encode()).hexdigest() != '06b9863f6442ede88d49c45e8386cfbaf33c60e4327bb7fcff42e046ec52b1e4':
    raise RuntimeError('Unexpected R2T2 source before timing-only patch')
source = 'from speech_timing import VoiceTimeline\n' + source
out = []
counts = [0, 0, 0]
for line in source.splitlines(keepends=True):
    indent = line[:len(line) - len(line.lstrip())]
    if 'out_str = {"status": "success"' in line:
        out.append(indent + "out_msg['speech_timing'] = speech_timing.take()\n")
        counts[2] += 1
    out.append(line)
    if '_recent_cost_ms = []' in line:
        out.append(indent + 'speech_timing = VoiceTimeline()\n')
        counts[0] += 1
    if 'chunk_results = stream_vad.detect_chunk(audio_seg_int16)' in line:
        out.append(indent + 'speech_timing.observe(chunk_results, len(audio_seg))\n')
        counts[1] += 1
if counts != [2, 2, 8]:
    raise RuntimeError('R2T2 timing markers changed: ' + repr(counts))
changed = ''.join(out)
compile(changed, str(path), 'exec')
path.write_text(changed)

path = root / 'source_bridge.py'
source = path.read_text()
if hashlib.sha256(source.encode()).hexdigest() != 'ee3573db3c1b261a4150a371541a543c3132f07ddd7277615caaac003faace07':
    raise RuntimeError('Unexpected source bridge before timing-only patch')
marker = "    install(server, Path.cwd() / 'source-continuity.json')\n"
if source.count(marker) != 1:
    raise RuntimeError('Source bridge timing marker changed')
source = source.replace(marker, marker + '    from speech_timing import install_bridge\n    install_bridge(server)\n')
compile(source, str(path), 'exec')
path.write_text(source)
print('Added existing-VAD timeline and ASR evidence forwarding; no inference statement changed')
