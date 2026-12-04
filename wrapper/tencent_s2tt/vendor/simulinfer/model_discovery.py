"Discover served model IDs and their declared source/translation format."

import json
from pathlib import Path


MAX_MANIFEST_BYTES = 2 * 1024 * 1024
SOURCE_TOKEN = "<｜hy_place▁holder▁no▁790｜>"
TARGET_TOKEN = "<｜hy_place▁holder▁no▁791｜>"


def declared_format(manifest):
    fmt = manifest.get("source_target_format") if isinstance(manifest, dict) else None
    if not isinstance(fmt, dict) or type(fmt.get("enabled")) is not bool:
        raise ValueError("export_manifest.json缺少有效的source_target_format.enabled")
    if not fmt["enabled"]:
        return "target_only"
    for field, expected in [
        ("source_token", SOURCE_TOKEN),
        ("target_token", TARGET_TOKEN),
    ]:
        if fmt.get(field) != expected:
            raise ValueError("模型SRC/TGT标记与当前协议不一致")
    return "source_target"


def read_local_manifest(path):
    file = Path(path) / "export_manifest.json"
    if not file.is_file():
        return None
    if file.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("模型元数据文件超过大小限制")
    return declared_format(json.loads(file.read_text()))
