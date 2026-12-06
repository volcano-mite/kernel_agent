"""Summarize all completed matched attempts and disagreements by task family."""
from collections import Counter
import json
import statistics

from harness.results import write_json
from .run import HERE, OUT, read_rows, load


def summarize():
    tasks=read_rows(HERE/"tasks.jsonl")
    rows=load(tasks)
    if len(rows)!=6*len(tasks):
        raise ValueError("Analysis requires all six attempts for every task")
    by_id = {t["id"]: t for t in tasks}
    def workload_pass(r):
        if by_id[r["id"]]["type"] == "unanswerable":
            return r["passed"]
        grading = r.get("grading") or {}
        return bool(grading.get("ok") and len(grading["checks"]) == 14
                    and all(c["ok"] for c in grading["checks"]))

    differences = []
    for (task_id, method, repeat), r in rows.items():
        if workload_pass(r) != r["passed"]:
            differences.append({"id":task_id, "method":method, "repeat":repeat,
                                "frozen":r["passed"], "functional":workload_pass(r),
                                "selected":r["steps"][-1]["answer"].get("answer"),
                                "designated":by_id[task_id].get("expected")})
    write_json(OUT/"scoring-disagreements.json", differences)
    groups={}
    for category in ["all", *sorted({t["category"] for t in tasks})]:
        ids=[t["id"] for t in tasks if category=="all" or t["category"]==category]
        result={"tasks":len(ids)}
        for method in ["baseline","agent"]:
            records=[rows[i,method,k] for i in ids for k in (1,2,3)]
            result[method]={
                "correct_attempts":sum(r["passed"] for r in records),
                "attempts":len(records),
                "pass_cubed":sum(all(rows[i,method,k]["passed"] for k in (1,2,3)) for i in ids),
                "functional_first_repeat":sum(workload_pass(rows[i,method,1]) for i in ids),
                "functional_correct_attempts":sum(workload_pass(r) for r in records),
                "functional_pass_cubed":sum(all(workload_pass(rows[i,method,k]) for k in (1,2,3)) for i in ids),
                "with_public_check":sum(any("feedback" in s for s in r["steps"]) for r in records),
                "average_calls_all_repeats":statistics.mean(r["turns"] for r in records),
                "average_tokens_all_repeats":statistics.mean(r["tokens"] for r in records),
            }
        result["first_repeat_pairs"]=dict(Counter(
            ("baseline_pass" if rows[i,"baseline",1]["passed"] else "baseline_fail")+"/"+
            ("agent_pass" if rows[i,"agent",1]["passed"] else "agent_fail") for i in ids))
        groups[category]=result
    write_json(OUT/"matched-analysis.json",groups)
    print(json.dumps(groups["all"],indent=2))


if __name__=="__main__":
    summarize()
