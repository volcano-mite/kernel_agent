# Open-ended GPU repair case study

The open-ended Codex experiment used gpt-6.2-sol and a real RTX 5090. The starter used a fixed scale of 0.5 for every row. Batch size 1 produced a maximum absolute error of 4.75. The repaired candidate accumulated squares in FP32, reduced them within the block, and computed the inverse RMS separately for each row. It passed five public batch sizes. The submitted optimization also removed a block-wide synchronization. The fresh acceptance worker checked nine holdout batch sizes and accepted the kernel. The geometric mean speedup over PyTorch eager was 6.977×; the conservative estimate was 6.864×. At batch size 10,827 the candidate took 116.74 µs and eager took 1,130.50 µs.

A separate FlashInfer-Bench evaluation on the same operator selected the FlashInfer fallback under its protocol. The eager speedup above cannot be transferred to the FlashInfer comparison. The report should identify the primary baseline alongside every kernel speedup. The paired task results use a distinct patch-selection protocol and a different model.

[Starter failure](../e8c125d47fb84e75b7b61d602d0d79c3/evaluations/92fba9c4856246949dc3dd6148a93fa5.json) · [Public repair](../e8c125d47fb84e75b7b61d602d0d79c3/evaluations/23fc4f946a2940d28fdd716b895573c4.json) · [Holdout measurements](../e8c125d47fb84e75b7b61d602d0d79c3/acceptance/ce0cec3bb1ad3f0566b0477c0744e506e1dd79528133c88b3a6ef206a0f84dd1.json) · [FlashInfer decision](../8b7dd237e20d482da142ec2960c5c75b/acceptance/decision.json)

## Changes after the presentation

The presentation listed the matched accuracy, pass³ and safety comparisons as pending. The final evaluation adds a frozen 200-task manifest, a paired comparison, 75 safety requests with observable tool outcomes, and four labelled judge-validation cases. The specific comments made by the presentation audience require confirmation from the team.

## When a functioning patch misses the designated answer

On task 062, agent repeat 1 proposed patch C and tested it publicly. The contract-preserving reference patch B loads the current row in ascending order in the square-sum loop. C also selects the current row and loads it in reverse order. Every column contributes once. Floating-point accumulation order can change, but C passed the public check and all 14 official GPU workloads under the benchmark tolerance. The agent selected C in its final answer and received a failure under the frozen exact-ID rule.

This example exposes a limitation of using a single designated replacement to grade CUDA behavior. The paired table keeps the preregistered rule. The supplementary analysis uses the same saved GPU evaluations to count any selected patch that passed every official workload, retaining the abstention rubric. Passing this finite workload suite supports observed numerical correctness only.

[Task 062 attempt with model reasoning and hidden grading](attempts/rmsnorm-062-agent-1.json)
