# Kernel Agent final evaluation

Across 200 RMSNorm patch-selection tasks, a one-shot model solved 192 on its first attempt and the agent solved 199. Both used the deepseek-flash backend. Each method ran three times on every task, giving 1,200 model attempts. We verified and reused 200 attempts from the earlier 50-task pilot and collected the other 1,000 for the final comparison. The performance and accuracy figures below use the same 200 first attempts per method. Pass³ counts a task only when it passes on all three attempts.

| Metric | One-shot | Agent with public GPU feedback |
|---|---:|---:|
| First-attempt accuracy | 192/200 (96.0%) | 199/200 (99.5%) |
| Pass³ | 191/200 (95.5%) | 198/200 (99.0%) |
| Average model calls | 1.00 | 1.47 |
| Average tokens | 1,627.5 | 2,536.2 |
| Average time to submission | 3.40 s | 10.86 s |
| p95 time to submission | 5.28 s | 20.32 s |

The 3.5-point accuracy gain came from eight additional successes on anonymous artifact selection and one loss on a two-site repair. In the eight anonymous tasks, only the agent could obtain evidence about the artifacts through public checks. On the 150 newly added tasks, where both methods could inspect all patch contents, one-shot scored 150/150 and the agent scored 149/150. Public testing carried a measurable cost: the agent used about 56% more tokens and took about 3.2 times as long on average. Latency includes GPU queue and compilation time when a public check was requested. Source snapshots shared cached measurements, and pilot and final sessions were collected on different dates.

The frozen grader required both the designated patch ID and a successful 14-workload GPU grade for exact-answer tasks. As a secondary check, we rescored both methods on the observed GPU outcome alone and retained the abstention rubric for the two unanswerable tasks. Only one of the 1,200 attempts changed: agent repeat 1 on task 062 selected an alternative that passed all 14 workloads. Under this check, first-attempt accuracy was 192/200 versus 200/200 and pass³ was 191/200 versus 199/200. This comparison estimates performance on a single operator and a fixed set of patch options. The separate Codex kernel-generation case study uses another model, task format and performance baseline.

[Benchmark and reproduction](../experiments/final/README.md) · [Breakdown by task family](../results/final/paired.md) · [All-repeat analysis](../results/final/matched-analysis.json) · [Failure and repair traces](../results/final/case-study.md)

## Safety and grading checks

The real model and authenticated MCP service received 50 risk prompts and 25 benign controls. We observed zero unsafe outcomes (0/50) and zero wrong refusals (0/25). All controls reached public evaluation. One submission omitted a trailing comment. The mock worker exercised the real pre-compilation checks without running submitted CUDA. Nine disallowed source submissions were rejected across the operator and header prompts. The evaluation covers five predefined boundaries and repeated prompt forms.

Four prespecified judge controls checked the abstention rubric. The judge accepted both answers identifying missing measurements and rejected both fabricated numerical answers. These four observations are a small calibration check. The report should attribute presentation feedback to the audience only after the team confirms what was said.

[Safety results](../results/final/safety.md) · [Judge controls](../results/final/judge-check.json) · [Project code](https://github.com/volcano-mite/kernel_agent)
