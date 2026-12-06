"""Freeze paired defects and batch-dependent numerical regressions on the pilot kernel."""
import hashlib
import itertools
import json
from pathlib import Path
import random

from .protocol import candidate

HERE = Path(__file__).resolve().parent
SEED = 20261204


def build():
    raw = (HERE / "pilot_tasks.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "4a29fa6f90ccb26242224813fb886aa3e3a841c477208abd119af00ebaaae2b2"
    tasks = [json.loads(line) for line in raw.splitlines()]
    golden = candidate(tasks[0], tasks[0]["expected"])
    assert hashlib.sha256(golden.encode()).hexdigest() == "322ac516046bb5c978fd77d24640a44a0097160c560a94fc5119c78277c42702"
    rng = random.Random(SEED)
    lines = golden.splitlines()
    sites = {}
    for task in tasks[:48]:
        f = task["fixture"]
        n = f["line"]
        sites.setdefault(n, set()).add(f["source"].splitlines()[n - 1])
        assert candidate(task, task["expected"]) == golden
    # Each pair has distinct source locations. Include arithmetic, launch, indexing and API defects.
    pairs = list(itertools.combinations(sorted(sites), 2))
    rng.shuffle(pairs)
    edge_fields = {
        "float squared_sum = 0.0f;": ("0.0f", "1024.0f"),
        "squared_sum += value * value;": ("value * value", "fabsf(value)"),
        "sums[lane] = squared_sum;": ("squared_sum", "0.25f * squared_sum"),
        "sums[lane] += sums[lane + stride];": ("sums[lane + stride]", "0.0f"),
        "const float factor = static_cast<float>(weight[col]);": ("weight[col]", "weight[0]"),
    }
    edges = [(n, *edge_fields[line.strip()], batch)
             for n, line in enumerate(lines, 1) if line.strip() in edge_fields
             for batch in (7, 15, 16, 34, 63, 64, 79, 170, 10827, 14509)]
    assert len(edges) == 50
    rng.shuffle(edges)
    for i in range(150):
        starter = lines.copy()
        if i < 100:
            indices = pairs[i]
            category, batch = "two_site_repair", None
            question = "Repair both marked lines so the complete kernel satisfies the RMSNorm contract."
            for n in indices:
                starter[n - 1] = rng.choice(sorted(sites[n]))
        else:
            n, original, broken, batch = edges[i - 100]
            indices = [n]
            category = "batch_edge"
            question = (f"Repair the marked line for all rows and inputs. A regression was reported "
                        f"at batch_size={batch}. The public check uses batch_size=1.")
            condition = f"(gridDim.x == {batch} ? {broken} : {original})"
            starter[n - 1] = lines[n - 1].replace(original, condition)
        good = [lines[n - 1] for n in indices]
        if i < 100:
            alternatives = []
            for j,n in enumerate(indices):
                option = good.copy()
                option[j] = rng.choice(sorted(sites[n] - {starter[n - 1]}) or sorted(sites[n]))
                alternatives.append(option)
        else:
            # All three options apply a meaningful edit, including two incorrect repairs.
            alternatives = [[lines[n - 1].replace(original, broken)],
                            [lines[n - 1].replace(original, f"(blockIdx.x == 0 ? {original} : {broken})")]]
        options = [good, *alternatives]
        rng.shuffle(options)
        choices = dict(zip("ABC", options))
        task = {"id": f"rmsnorm-{51+i:03}", "type": "exact", "category": category,
                "question": question, "fixture": {"source": "\n".join(starter)+"\n",
                "lines": list(indices), "patches": "Each option replaces the marked lines in order.",
                "choices": choices}, "expected": next(k for k,v in choices.items() if v==good),
                "target_batch": batch}
        assert candidate(task, task["expected"]) == golden
        assert len({candidate(task, k) for k in choices}) == 3
        tasks.append(task)
    assert len({t["fixture"]["source"] for t in tasks[50:]}) == 150
    return tasks


if __name__ == "__main__":
    (HERE / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in build()))
