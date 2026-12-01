"""Overlap the existing native model wake with valid live input accumulation."""
import json
import time


async def prepare_native_translation(queue, receipt):
    import httpx
    from r6_gpu_queue import async_stage

    started = time.monotonic()
    result = {'state': 'started', 'started_monotonic': started}
    receipt.write_text(json.dumps(result) + '\n')
    try:
        async with async_stage('t3po', queue, shared=True) as waited:
            result['guard_wait_seconds'] = waited
            async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
                response = await client.get('http://127.0.0.1:25320/slots')
                response.raise_for_status()
        result['state'] = 'ready'
    except Exception as error:
        result.update(state='failed', error=type(error).__name__)
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        receipt.write_text(json.dumps(result) + '\n')
    return result
