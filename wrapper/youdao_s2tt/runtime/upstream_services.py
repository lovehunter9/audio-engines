"Run the unchanged R2T2/T3PO services without speech synthesis."

from contextlib import asynccontextmanager
import asyncio
import json
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request

ROOT = Path("/opt/youdao-runtime")


@asynccontextmanager
async def upstream_services(options, out, state, save, common_env):
    from runtime_cuda_libraries import library_directories

    python = ROOT / "envs/tencent-model/bin/python"
    asr_python = ROOT / "envs/youdao-asr/bin/python"
    env = dict(
        common_env,
        HF_HOME=str(ROOT / "cache/hf"),
        XDG_CACHE_HOME=str(ROOT / "cache/xdg"),
        PYTHONUNBUFFERED="1",
    )
    for name in [
        "CUDA_HOME",
        "CUDA_PATH",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
    ]:
        env.pop(name, None)
    env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    native = Path("/opt/youdao-native")
    libraries = [*library_directories(), str(native)]
    mt_env = dict(env, LD_LIBRARY_PATH=":".join(libraries))
    for name in list(mt_env):
        if name.startswith("LLAMA_ARG_"):
            mt_env.pop(name)
    asr_env = dict(
        env,
        PYTHONPATH=str(Path(__file__).parent),
        PATH=str(asr_python.parent) + ":" + env["PATH"],
        S2ST_R2T2_GPU_MEMORY_UTILIZATION="0.25",
        VLLM_CACHE_ROOT=str(ROOT / "cache/youdao-official-asr-v014"),
    )
    asr_env["S2ST_GPU_QUEUE"] = str(out / "gpu-stage-fifo")
    config = (ROOT / "sources/Confucius4-T3PO/inference/config.py").read_text()
    controlled = set(re.findall('_(?:env|int|float|bool)\\("([A-Z0-9_]+)"', config))
    app_env = {key: value for key, value in env.items() if key not in controlled}
    app_env.update(
        PYTHONPATH=str(Path(__file__).parent)
        + ":"
        + str(ROOT / "sources/Confucius4-T3PO"),
        PATH=str(python.parent) + ":" + env["PATH"],
        VLLM_BASE_URL="http://127.0.0.1:25324/v1",
        VLLM_MODEL="Confucius4-T3PO",
        TRANSLATION_BACKEND="auto",
        LATENCY_MODE="native",
        ASR_RECV_TIMEOUT_SECONDS="900.0",
        ASR_WS_URL="ws://127.0.0.1:25321/asr_stream_api_v1",
        ASR_SECRET_KEY="s2tt-local-asr",
        HOST="127.0.0.1",
        PORT="25322",
        MAX_ACTIVE_SESSIONS="1",
        HISTORY_WINDOW="128",
    )
    generation = json.loads(
        (ROOT / "models/t3po-bf16/generation_config.json").read_text()
    )
    commands = {
        "mt": [
            str(native / "llama-server"),
            "-m",
            str(ROOT / "models/quantized/Confucius4-T3PO-Q5_K_M.gguf"),
            "--alias",
            "Confucius4-T3PO",
            "--host",
            "127.0.0.1",
            "--port",
            "25320",
            "-c",
            str(options.t3po_context),
            "-ngl",
            "999",
            "-np",
            "1",
            "-t",
            "12",
            "-fa",
            "on",
            "--no-context-shift",
            "--repeat-penalty",
            str(generation["repetition_penalty"]),
            "--repeat-last-n",
            "32768",
            "--temp",
            str(generation["temperature"]),
            "--top-k",
            str(generation["top_k"]),
            "--top-p",
            str(generation["top_p"]),
            "--min-p",
            "0",
            "--override-tensor",
            "token_embd.weight=CUDA0",
        ],
        "asr": [
            str(asr_python),
            str(Path(__file__).parent / "r2t2_ws_capacity.py"),
            "--asr_model_path",
            str(ROOT / "models/r2t2-bf16"),
            "--vad_model_path",
            str(ROOT / "models/FireRedVAD/Stream-VAD"),
            "--ip",
            "127.0.0.1",
            "--port",
            "25321",
        ],
        "admission": [
            str(python),
            str(Path(__file__).parent / "stage_proxy.py"),
            "--role",
            "t3po",
            "--port",
            "25324",
            "--upstream",
            "http://127.0.0.1:25320",
            "--queue",
            str(out / "gpu-stage-fifo"),
        ],
        "app": ["/bin/bash", str(Path(__file__).parent / "start_bridge.sh")],
    }
    commands["mt"] += ["--sleep-idle-seconds", "10"]
    asr_env.update(
        S2ST_ASR_CONTEXT_CAPACITY="8192",
        S2ST_ASR_CAPACITY_RECORD=str(out / "actual-ASR-capacity.json"),
    )
    asr_kv_budget = getattr(options, "asr_kv_cache_bytes", None)
    if asr_kv_budget is not None:
        commands["asr"] += ["--kv-cache-memory-bytes", str(asr_kv_budget)]
    from youdao_gpu_client import frontend_environment

    mt_env = frontend_environment(mt_env)
    from wrapper.tencent_s2tt.allocator_metrics import observed_environment

    mt_env = observed_environment(mt_env)
    asr_env = frontend_environment(asr_env)
    (out / "youdao-configuration.json").write_text(
        json.dumps(
            {
                "commands": commands,
                "native_KV_precision": "f16",
                "native_context_tokens": options.t3po_context,
                "ASR_KV_cache_memory_bytes": asr_kv_budget,
                "ASR_allocation_changes": {
                    "max_num_seqs": 1,
                    "max_num_batched_tokens": 512,
                    "max_model_len": 8192,
                },
                "ASR_session_idle_sleep_level": 1,
                "MT_idle_sleep_seconds": 10,
            },
            indent=2,
        )
        + "\n"
    )
    processes = {}
    logs = {}
    model_cache = None

    async def ready(name, port, path, log_offset=0):
        deadline = time.monotonic() + 600
        while True:
            exited = [
                key for key, process in processes.items() if process.poll() is not None
            ]
            if exited:
                raise RuntimeError("Service exited during startup: " + ",".join(exited))
            if name == "asr":
                with (out / "asr.log").open("rb") as stream:
                    stream.seek(log_offset)
                    text = stream.read().decode(errors="replace")
                if (
                    "ASR model warmup complete" not in text
                    or "model initialization complete." not in text
                ):
                    if time.monotonic() > deadline:
                        raise TimeoutError("ASR startup/warmup timeout")
                    await asyncio.sleep(1)
                    continue
            try:
                if path:
                    with urllib.request.urlopen(
                        "http://127.0.0.1:" + str(port) + path, timeout=2
                    ) as response:
                        if response.status == 200:
                            return
                else:
                    with socket.create_connection(("127.0.0.1", port), timeout=2):
                        return
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Service startup timeout: " + name)
            await asyncio.sleep(1)

    try:
        from model_ram_cache import ModelRAMCache

        model_cache = ModelRAMCache(commands["mt"][2])
        commands["mt"][2] = model_cache.path
        configuration = json.loads((out / "youdao-configuration.json").read_text())
        configuration.update(commands=commands, MT_RAM_cache=model_cache.receipt)
        (out / "youdao-configuration.json").write_text(
            json.dumps(configuration, indent=2) + "\n"
        )
        for name, environment, port, path in [
            ("mt", mt_env, 25320, "/health"),
            ("admission", env, 25324, "/health"),
            ("asr", asr_env, 25321, None),
            ("app", app_env, 25322, "/api/v1/health"),
        ]:
            state.update(state="starting_youdao_" + name)
            save()
            logs[name] = (out / (name + ".log")).open("w")
            processes[name] = subprocess.Popen(
                commands[name],
                env=environment,
                cwd=out,
                stdout=logs[name],
                stderr=subprocess.STDOUT,
                start_new_session=(name == "asr"),
            )
            await ready(name, port, path)
        state.update(state="Youdao_ready")
        save()

        async def restart_asr():
            from wrapper.youdao_s2tt.recovery import stop_asr_group

            state.update(state="recovering_youdao_ASR")
            save()
            await asyncio.to_thread(stop_asr_group, processes["asr"])
            logs["asr"].flush()
            offset = (out / "asr.log").stat().st_size
            processes["asr"] = subprocess.Popen(
                commands["asr"],
                env=asr_env,
                cwd=out,
                stdout=logs["asr"],
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            await ready("asr", 25321, None, offset)
            state.update(state="Youdao_ready_ASR_recovered")
            save()

        yield dict(
            state=state,
            commands=commands,
            processes=processes,
            app_env=app_env,
            restart_asr=restart_asr,
        )
    finally:
        if "asr" in processes:
            from wrapper.youdao_s2tt.recovery import stop_asr_group

            await asyncio.to_thread(stop_asr_group, processes.pop("asr"))
        for process in reversed(list(processes.values())):
            if process.poll() is None:
                process.terminate()
        for process in reversed(list(processes.values())):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for log in logs.values():
            log.close()
        if model_cache is not None:
            model_cache.close()
