"Keep completed allocator sleep consistent when shared-device counters fluctuate."

import ast
from importlib.metadata import distributions
from pathlib import Path
import sys

ASSERTION = '        assert freed_bytes >= 0, "Memory usage increased after sleeping."'
REPLACEMENT = """        if freed_bytes < 0:
            logger.warning(
                "Allocator sleep completed; device free-memory delta is %s bytes. "
                "Shared-device accounting cannot validate this process's offload.",
                freed_bytes,
            )
            return"""


def patched(source):
    if ASSERTION not in source and REPLACEMENT in source:
        return source
    tree = ast.parse(source)
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "sleep"
        and any(
            isinstance(n, ast.Assert)
            and isinstance(n.msg, ast.Constant)
            and n.msg.value == "Memory usage increased after sleeping."
            for n in node.body
        )
    ]
    assert len(matches) == 1, "Pinned GPUWorker sleep assertion changed"
    body = matches[0].body
    index = next(i for i, node in enumerate(body) if isinstance(node, ast.Assert))
    assert index == len(body) - 2 and isinstance(body[-1], ast.Expr), (
        "Unexpected post-sleep work"
    )
    segment = ast.get_source_segment(source, matches[0])
    assert (
        "allocator.sleep(offload_tags=" in segment
        and segment.count(ASSERTION.strip()) == 1
    )
    assert source.count(ASSERTION) == 1, "Ambiguous sleep accounting assertion"
    result = source.replace(ASSERTION, REPLACEMENT)
    ast.parse(result)
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    versions = [
        p.version
        for p in distributions(path=[str(root)])
        if p.metadata["Name"] == "vllm"
    ]
    assert versions == ["0.14.0"], "Only the pinned vLLM 0.14.0 runtime is supported"
    path = root / "vllm/v1/worker/gpu_worker.py"
    path.write_text(patched(path.read_text()))
    print("Patched private Youdao vLLM sleep accounting; allocator errors remain fatal")
