# Paired CUDA patch-selection evaluation

Frozen tasks: 200. Recorded attempts: 1200 / 1200. Accuracy and efficiency use repeat 1 on the common completed task set. Consistency uses tasks with three runs of both methods.

| Method | Accuracy | pass³ | Mean model calls | Mean tokens | Mean latency (s) | p95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 192/200 | 191/200 | 1.00 | 1627.5 | 3.40 | 5.28 |
| agent | 199/200 | 198/200 | 1.47 | 2536.2 | 10.86 | 20.32 |

| Category (repeat 1, matched) | Baseline | Agent |
|---|---:|---:|
| batch_edge | 50/50 | 50/50 |
| edge | 3/3 | 3/3 |
| repair | 37/37 | 37/37 |
| triage | 0/8 | 8/8 |
| two_site_repair | 100/100 | 99/100 |
| unanswerable | 2/2 | 2/2 |

Attempt counts by method and repeat

- agent repeat 1: 200
- agent repeat 2: 200
- agent repeat 3: 200
- baseline repeat 1: 200
- baseline repeat 2: 200
- baseline repeat 3: 200

200 archived attempts were collected in the earlier pilot. All other attempts were collected for this evaluation. Model backend: deepseek-flash. Latency is measured through final submission, excluding hidden grading and judge calls. Public-check latency includes cache and GPU queue effects.
