"""Serve Tencent translation on the existing S2S capability."""
import os

import uvicorn

from wrapper.tencent_s2tt.api import build_app


def run(supports):
    uvicorn.run(build_app(), host='0.0.0.0', port=int(os.environ.get('ENGINE_PORT', '8000')),
                ws_ping_interval=None)
