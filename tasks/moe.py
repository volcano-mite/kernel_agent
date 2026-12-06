"""Prepare the pinned MoE routing tensors on the trusted host."""
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from . import flashinfer_bench as fib
from .trace_catalog import CACHE, DATASET, HUB


def prepare_assets(assets):
    pinned = fib.moe_assets()
    for name, digest in assets.items():
        if pinned.get(name) != digest:
            raise ValueError("Unknown MoE routing tensor")
        path = CACHE / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HUB}/datasets/{DATASET}/resolve/{fib.TRACE_REVISION}/{name}"
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, stream)
                stream.flush()
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"MoE routing tensor checksum mismatch: {path.name}")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


def initialize(path, definition, public):
    path.mkdir(parents=True, exist_ok=True)
    starter = Path(__file__).with_name("moe_starter.cu")
    shutil.copyfile(starter, path / "moe.cu")
    lengths = ", ".join(str(c["seq_len"]) for c in public)
    (path / "TASK.md").write_text(
        f"# {fib.MOE}\n\nImplement moe.cu with native CUDA on PyTorch's current stream. "
        "Write the entire BF16 output. Preserve all inputs. The harness supplies the binding. "
        f"Public sequence lengths: {lengths}. Follow this mathematical reference:\n\n"
        f"```python\n{definition['reference']}\n```\n", encoding="utf-8")
