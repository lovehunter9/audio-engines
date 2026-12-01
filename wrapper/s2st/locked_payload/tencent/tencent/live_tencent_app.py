"""Original native session with a bounded initial live delivery schedule."""
import argparse
import asyncio
import dataclasses
import hashlib
import json
import re
from pathlib import Path

import uvicorn

ROOT = Path('/home/olares/s2st-original-check-20261123')


async def prime_native(translation, settings, pool, output):
    import time
    import wave
    import numpy as np

    started = time.monotonic()
    with wave.open(str(ROOT / 'inputs/zh2en-01-tech.wav'), 'rb') as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise RuntimeError('Startup source differs from the approved PCM format')
        pcm = source.readframes(160000)
    if hashlib.sha256(pcm).hexdigest() != '074cd19e0924ff3f652859c8418ddf31bf7e4ecf277f2d9c93a1fb00560e1da7':
        raise RuntimeError('Startup source differs from the approved ten-second prefix')
    session = translation.VLLMSession(None, settings, 'target_only', 'zh-en')
    terminal = None
    try:
        await session.prepare()
        async for event in session.push(np.frombuffer(pcm, '<i2').astype(np.float32) / 32768):
            pass
        async for event in session.finish():
            if event.get('event') == 'done':
                terminal = event
        if not terminal or terminal.get('duration_ms') != 10000:
            raise RuntimeError('Startup inference did not consume the approved prefix')
    finally:
        try:
            await session.close()
        finally:
            await pool.reset()
    (output / 'startup-prime.json').write_text(json.dumps({
        'scope': 'Excluded startup inference before HTTP readiness; no TTS request',
        'source_pcm_sha256': hashlib.sha256(pcm).hexdigest(),
        'frames': 160000, 'elapsed_seconds': time.monotonic() - started,
        'original_prepare_called': True,
        'official_session': True, 'native_sequences_reset': [0, 1],
    }, indent=2) + '\n')


def install_initial_policy(app, settings):
    if (settings.st_wait_chunks, settings.chunk_ms, settings.first_chunk_ms) != (4, 1600, 1600):
        raise ValueError('Initial-only policy requires the locked four/1600ms baseline')
    original_settings, original_session = app.session_settings, app.VLLMSession
    initial_wait_chunks = 1

    def request_settings(settings, use_vad, response_mode=None, model_type=None, *, transport=None):
        selected = original_settings(settings, use_vad, response_mode, model_type, transport=transport)
        return dataclasses.replace(selected, st_wait_chunks=initial_wait_chunks) if transport == 'ws' else selected

    class InitialSession(original_session):
        def __init__(self, model, selected, mode, direction, http=None):
            self.initial_pending = selected.st_wait_chunks == initial_wait_chunks and direction == 'en-zh'
            self.initial_text = ''
            self.align_pending = False
            if self.initial_pending:
                selected = dataclasses.replace(selected, chunk_ms=800)
            if selected.st_wait_chunks == initial_wait_chunks and not self.initial_pending:
                selected = dataclasses.replace(selected, st_wait_chunks=4)
            super().__init__(model, selected, mode, direction, http)

        async def step(self, samples, valid, *, final=False):
            event = await super().step(samples, valid, final=final)
            if self.align_pending:
                self.settings = dataclasses.replace(self.settings, chunk_ms=1600)
                self.api.settings = self.settings
                self.align_pending = False
            elif self.initial_pending:
                if event.get('action') == 'EMIT':
                    self.initial_text += event.get('text', '')
                units = len(re.findall(r'[\u3400-\u9fffA-Za-z0-9]', self.initial_text))
                if units >= 4 or self.cursor >= 128000 or final:
                    remaining = (-self.cursor) % 25600
                    chunk_ms = remaining // 16 if remaining and not final else 1600
                    self.settings = dataclasses.replace(self.settings, st_wait_chunks=4,
                                                        first_chunk_ms=1600, chunk_ms=chunk_ms)
                    self.api.settings = self.settings
                    self.initial_pending = False
                    self.align_pending = chunk_ms != 1600
            return event

    app.session_settings, app.VLLMSession = request_settings, InitialSession


async def serve(options):
    from simulinfer.config import load
    from simulinfer import app, translation
    from tencent_revised_rpc import NativeAPI, NativePool

    settings = load(options.config)
    # The native GGUF program has no HTTP /models endpoint. Preserve the
    import httpx
    from simulinfer.model_discovery import discover
    async def model_metadata(request):
        if not request.url.path.endswith('/models'):
            raise RuntimeError('Unexpected metadata request: ' + str(request.url))
        return httpx.Response(200, json={'data': [{
            'id': 'official-Q4_K_M',
            'root': str(ROOT / 'models/Hy-SimulMT-30B-A3B'),
        }]})
    if settings.model_endpoints:
        async with httpx.AsyncClient(transport=httpx.MockTransport(model_metadata)) as http:
            settings = await discover(settings, http=http)

    if settings.max_sessions != 1:
        raise ValueError('One shared quantized backend requires one native session at a time')
    if not settings.no_chinese_target or not settings.model_logits_processors:
        raise ValueError('Validated official target-language policy must be explicitly enabled')
    root = ROOT / 'sources/quantized-003-snapshot'
    binary = ROOT / 'results/conformant-tencent-native-20261125-r4/llama-mtmd-native-rpc'
    pool = NativePool(root, options.output / 'resident-backend', binary, settings.no_chinese_target)
    try:
        await pool.start()
        if options.activation_controls:
            from small_controls import check_tencent_mask
            await check_tencent_mask(pool, options.output/'activation-controls.json')
    except BaseException:
        await pool.close()
        raise
    counter = 0

    class QuantizedAPI(NativeAPI):
        def __init__(self, model, selected, mode, direction, http=None):
            nonlocal counter
            if mode != 'target_only' or selected.st_context:
                raise ValueError('Only this frozen translation-only workflow is validated')
            counter += 1
            directory = options.output / ('session-%05d' % counter)
            directory.mkdir()
            super().__init__(pool, selected, directory, direction)
            self.initialized = False

        async def generate(self, *args, **kwargs):
            if not self.initialized:
                await pool.reset()
                self.initialized = True
            return await super().generate(*args, **kwargs)

    translation.ChatAPI = QuantizedAPI
    source = Path(translation.__file__)
    specials = {}
    for piece in ['<｜hy_EOT｜>', '<｜hy_end▁of▁sentence｜>',
                  '<｜hy_place▁holder▁no▁790｜>', '<｜hy_place▁holder▁no▁791｜>']:
        result = await pool.request({'operation': 'tokenize', 'text': piece})
        if len(result['tokens']) != 1:
            raise RuntimeError('Quantized tokenizer lacks an original special token')
        specials[piece] = result['tokens'][0]
    try:
        await prime_native(translation, settings, pool, options.output)
    except BaseException:
        await pool.close()
        raise
    install_initial_policy(app, settings)
    receipt = {
        'model_transport': 'Native GGUF calls; not the unsupported upstream llama-server',
        'original_translation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'original_app_sha256': hashlib.sha256(Path(app.__file__).read_bytes()).hexdigest(),
        'settings': dataclasses.asdict(settings), 'special_tokens': specials,
        'unchanged': ['VAD configuration/CPU placement',
                      'source samples and later 1600ms boundaries', 'HTTP and Chinese policy', 'EOF', 'prompt render and history',
                      'native greedy and no-repeat3 policy', 'external frozen MING'],
        'initial_ws_en_zh': 'Official first1600ms, then800ms/fallback1 until four units or8s; align to1600ms grid and restore4',
        'compatibility': ['Replace ChatAPI model transport only',
                          'Original model discovery uses local metadata transport because native GGUF has no HTTP /models',
                          'Reuse native GGUF text/audio encoder and weights',
                          'ST complete-item mel grouping matches BF16 processing.py',
                          'shared model, independent stream/ST KV sequences'],
        'startup_check': 'Original HTTP-vLLM protocol probes do not apply to a pipe; native special-token checks above, all model errors fail closed',
        'native_http_preflight_executed': False,
    }
    (options.output / 'transport-receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    server = uvicorn.Server(uvicorn.Config(app.build_app(settings, preflight_result=receipt),
                            host='127.0.0.1', port=settings.port, ws_ping_interval=None))
    try:
        await server.serve()
    finally:
        await pool.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--activation-controls', action='store_true')
    options = parser.parse_args()
    if not options.output.resolve().is_relative_to((ROOT / 'runs').resolve()):
        raise ValueError('Output outside owned experiment root')
    options.output.mkdir(exist_ok=False)
    asyncio.run(serve(options))


if __name__ == '__main__':
    main()
