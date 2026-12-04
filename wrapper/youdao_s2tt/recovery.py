"Restart only the owned ASR service after a dead compute worker."

import asyncio
import logging
import os
import signal
import subprocess

from .worker_health import WorkerHealth


def stop_asr_group(process):
    try:
        if os.getpgid(process.pid) != process.pid:
            raise RuntimeError(
                "Refusing to stop an ASR process without its own session"
            )
    except ProcessLookupError:
        pass
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


async def monitor_asr(backend, capture=WorkerHealth.capture, pause=asyncio.sleep):
    logger = logging.getLogger(__name__)
    while True:
        await pause(1)
        if (
            backend.worker_health.alive()
            and backend.services["processes"]["asr"].poll() is None
        ):
            continue
        backend.ready = False
        attempt = 0
        while not backend.ready:
            attempt += 1
            backend.recovery_attempts += 1
            backend.health_error = (
                f"ASR recovering after compute-worker failure (attempt {attempt})"
            )
            logger.error(backend.health_error)
            try:
                await backend.services["restart_asr"]()
                backend.worker_health = capture(
                    backend.services["processes"]["asr"].pid
                )
                if not backend.worker_health.alive():
                    raise RuntimeError(
                        "New ASR EngineCore exited before recovery completed"
                    )
                if hasattr(backend, "resources"):
                    backend.resources.worker_pids = tuple(
                        int(pid) for pid in backend.worker_health.identities
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("ASR recovery failed; retrying with backoff")
                await pause((5, 15, 30, 60)[min(attempt - 1, 3)])
                continue
            backend.health_error = None
            backend.ready = True
            logger.info("ASR recovered after warmup; accepting new sessions")
