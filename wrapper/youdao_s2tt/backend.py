"""Drive the pinned R2T2/T3PO services with the text-only public contract."""
import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from wrapper.tencent_s2tt.backend import alias, ROOT
from wrapper.tencent_s2tt.resources import Resources
from .worker_health import WorkerHealth
from .recovery import monitor_asr

PACKAGE = Path('/opt/audio-locked')

class Backend:
    def __init__(self, options):
        self.options = options
        self.lock = asyncio.Lock()
        self.resources = Resources()
        self.ready = False
        self.stack = AsyncExitStack()
        self.services = None
        self.worker_health = None
        self.health_error = None
        self.recovery_attempts = 0
        self.monitor = None

    async def start(self):
        from wrapper.contract import EngineArgs
        args = EngineArgs()
        cache = Path(self.options.cache)
        for name in ('runs', 'cache'):
            (cache/name).mkdir(parents=True, exist_ok=True)
            alias(ROOT/name, cache/name)
        bundle = PACKAGE/'youdao'
        sys.path[:0] = [str(bundle), str(PACKAGE/'common'), str(ROOT/'sources/Confucius4-T3PO')]
        for name in ('Hy-SimulMT', 'Confucius4-T3PO', 'Confucius4-R2T2'):
            alias(ROOT/'sources'/name, PACKAGE/'official'/name)
        mapping = {
            'envs/tencent-model': '/opt/venvs/frontend',
            'envs/youdao-asr': '/opt/venvs/youdao-asr',
            'models/r2t2-bf16': args.text('--recognition-model', str(cache/'assets/Youdao_R2T2')),
            'models/t3po-bf16': args.text('--translation-metadata', str(cache/'assets/Youdao_T3PO_meta')),
            'models/FireRedVAD/Stream-VAD': args.text('--vad-model', str(cache/'assets/Youdao_VAD/Stream-VAD')),
            'models/quantized/Confucius4-T3PO-Q5_K_M.gguf': args.text('--translation-model', str(cache/'assets/Youdao_GGUF/Confucius4-T3PO-Q5_K_M.gguf')),
            'results/revised-youdao-native-20261125': '/opt/youdao-native',
            'sources/quantized-003-snapshot/youdao/sources/llama.cpp/build/bin': '/opt/youdao-native',
            'preflight/official-runtime-source-files-20261125.json': str(PACKAGE/'official-runtime-source-files-20261125.json'),
        }
        for name,target in mapping.items():
            alias(ROOT/name,target)
        from upstream_services import upstream_services
        self.directory = cache/'runs'/('youdao-text-'+str(time.time_ns()))
        self.directory.mkdir()
        state = {}
        def save():
            (self.directory/'state.json').write_text(json.dumps(state))
        options = SimpleNamespace(asr_allocation='bounded',t3po_context=8192,kv='f16')
        self.services = await self.stack.enter_async_context(upstream_services(options,self.directory,state,save,dict(os.environ)))
        self.resources.native_pid = self.services['processes']['mt'].pid
        self.resources.native_log = self.directory/'mt.log'
        self.worker_health = WorkerHealth.capture(self.services['processes']['asr'].pid)
        self.resources.worker_pids = tuple(int(pid) for pid in self.worker_health.identities)
        self.ready = True
        self.monitor = asyncio.create_task(monitor_asr(self))

    def is_ready(self):
        return bool(self.ready and self.services and self.worker_health and self.worker_health.alive()
                    and all(p.poll() is None for p in self.services['processes'].values()))

    async def translate(self, chunks, direction, emit, context=None, transport='ws'):
        import websockets
        from inference.translation import join_translation_segments
        started = time.monotonic()
        owned = False
        source_samples = 0
        parts = []
        text = ''
        first_text = None
        active = 0.
        tasks = []
        from early_mt_wake import prepare_native_translation
        wake = asyncio.create_task(prepare_native_translation(self.directory/'gpu-stage-fifo',self.directory/('prepare-'+str(time.time_ns())+'.json')))
        try:
            iterator = chunks.__aiter__()
            try:
                first = await anext(iterator)
            except StopAsyncIteration:
                raise ValueError('No source audio was received')
            if self.lock.locked():
                raise RuntimeError('Translator is busy')
            await self.lock.acquire()
            owned = True
            async with websockets.connect('ws://127.0.0.1:25322/ws/simul-demo',max_size=16*1024**2,open_timeout=30) as socket:
                init=json.loads(Path(__file__).with_name('profile.json').read_text())['private_init']
                await socket.send(json.dumps(dict(init,direction=direction)))
                while True:
                    value = json.loads(await asyncio.wait_for(socket.recv(),180))
                    if value.get('type')=='error': raise RuntimeError(str(value))
                    if value.get('type')=='init_ok': break
                async def frames():
                    yield first
                    async for pcm in iterator: yield pcm
                async def send():
                    nonlocal source_samples
                    pending = bytearray()
                    async for pcm in frames():
                        if not pcm or len(pcm)%2: raise ValueError('Expected nonempty PCM16')
                        if context: context.checkpoint()
                        source_samples += len(pcm)//2
                        pending.extend(pcm)
                        while len(pending)>=2560:
                            await socket.send(bytes(pending[:2560]))
                            del pending[:2560]
                    if pending: await socket.send(bytes(pending))
                    await socket.send('{"type":"end"}')
                async def receive():
                    nonlocal text,first_text,active
                    while True:
                        value = json.loads(await asyncio.wait_for(socket.recv(),900))
                        kind = value.get('type')
                        if kind=='error': raise RuntimeError(str(value))
                        if kind=='translation':
                            parts.append(value['text'])
                            joined = join_translation_segments(parts,direction)
                            if not joined.startswith(text): raise RuntimeError('Committed translation revised')
                            delta,text = joined[len(text):],joined
                            if delta:
                                first_text = first_text if first_text is not None else time.monotonic()-started
                                await emit({'type':'translation_delta','text':delta})
                        if kind=='asr': await emit({'type':'progress','stage':'asr','source_text':value.get('text','')})
                        if kind=='ended': return
                tasks = [asyncio.create_task(send()),asyncio.create_task(receive())]
                await asyncio.gather(*tasks)
            duration=source_samples/16000
            if context: context.meter(input_seconds=duration)
            return {'execution_completed':True,'translation':text,'source_samples':source_samples,
                'source_seconds':duration,'request_seconds':time.monotonic()-started,'first_text_seconds':first_text,
                'processing_rtf':None,'output_type':'text','gpu':await asyncio.to_thread(self.resources.sample)}
        finally:
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            if owned: self.lock.release()
            await asyncio.shield(wake)

    async def close(self):
        self.ready = False
        if self.monitor:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        await self.stack.aclose()
