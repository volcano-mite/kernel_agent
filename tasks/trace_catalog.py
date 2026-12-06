"""Sync the pinned upstream operator catalog without downloading tensor blobs."""

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen
from uuid import UUID

from harness.results import write_json

from .flashinfer_bench import TRACE_REVISION


DATASET = "flashinfer-ai/flashinfer-trace"
HUB = "https://huggingface.co"
CACHE = Path(__file__).resolve().parents[1] / ".data" / "flashinfer-trace" / TRACE_REVISION
DEFINITION = re.compile(r"definitions/([\w-]+)/([\w-]+)\.json", re.ASCII)
WORKLOAD = re.compile(r"workloads/([\w-]+)/([\w-]+)\.jsonl", re.ASCII)
BASELINE = re.compile(r"solutions/baseline/([\w-]+)/([\w-]+)/([\w.-]+)\.json", re.ASCII)


def _get(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def _cache_metadata(root, name):
    target = root / name
    if target.is_file():
        return
    content = _get(f"{HUB}/datasets/{DATASET}/resolve/{TRACE_REVISION}/{quote(name)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def _workload_count(path, task):
    uuids = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            workload = row["workload"]
            uid = UUID(workload["uuid"])
            if row["definition"] != task or uid in uuids:
                raise ValueError(f"Unexpected definition or duplicate workload in {path.name}:{number}")
            uuids.add(uid)
    return len(uuids)


def sync(root=CACHE):
    """Download JSON and JSONL metadata and publish its index after validation."""
    catalog = root / "upstream.json"
    if catalog.is_file():
        metadata = json.loads(catalog.read_text(encoding="utf-8"))
    else:
        metadata = json.loads(_get(f"{HUB}/api/datasets/{DATASET}/revision/{TRACE_REVISION}"))
    if metadata["sha"] != TRACE_REVISION:
        raise ValueError("FlashInfer-Trace returned an unexpected revision")
    if not catalog.is_file():
        root.mkdir(parents=True, exist_ok=True)
        write_json(catalog, {key: metadata[key] for key in ("sha", "siblings")})
    definitions, workloads = {}, {}
    baselines = defaultdict(list)
    for entry in metadata["siblings"]:
        name = entry["rfilename"]
        if match := DEFINITION.fullmatch(name):
            definitions[match.groups()] = name
        elif match := WORKLOAD.fullmatch(name):
            workloads[match.groups()] = name
        elif match := BASELINE.fullmatch(name):
            baselines[match.groups()[:2]].append(name)
    with ThreadPoolExecutor(max_workers=8) as pool:
        names = [*definitions.values(), *workloads.values()]
        for _ in pool.map(lambda name: _cache_metadata(root, name), names):
            pass

    entries = []
    for (family, task), name in sorted(definitions.items()):
        definition = json.loads((root / name).read_text(encoding="utf-8"))
        if definition["name"] != task or not {"inputs", "outputs", "axes"} <= definition.keys():
            raise ValueError(f"Invalid definition {name}")
        workload = workloads.get((family, task))
        entries.append({"task": task, "family": family, "op_type": definition["op_type"],
                        "definition": name, "workloads": workload,
                        "workload_count": _workload_count(root / workload, task) if workload else 0,
                        "has_reference": bool(definition.get("reference")),
                        "baselines": sorted(baselines[family, task])})
    index = {"dataset": DATASET, "revision": TRACE_REVISION, "tasks": entries}
    write_json(root / "index.json", index)
    return index


def load(root=CACHE):
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    if index["revision"] != TRACE_REVISION:
        raise ValueError("Run the catalog sync to load the pinned FlashInfer-Trace revision")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sync", "list"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", action="store_true", help="Print the machine-readable catalog")
    args = parser.parse_args()
    try:
        index = sync(args.cache) if args.command == "sync" else load(args.cache)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"FlashInfer-Trace: {error}\n")
    if args.json:
        print(json.dumps(index, indent=2))
        return
    entries = index["tasks"]
    print(f"{len(entries)} definitions in {len(Counter(row['family'] for row in entries))} families")
    print(f"{sum(row['workload_count'] for row in entries)} workloads in {index['revision'][:12]}")
    if args.command == "list":
        print("FAMILY\tDEFINITION\tWORKLOADS\tBASELINES\tREFERENCE")
        for row in entries:
            reference = "yes" if row["has_reference"] else "missing"
            print(row["family"], row["task"], row["workload_count"], len(row["baselines"]), reference, sep="\t")


if __name__ == "__main__":
    main()
