import torch
from flashinfer.norm import fused_add_rmsnorm

_residual_scratch = None


def run(hidden_states, residual, weight, output):
    global _residual_scratch
    if _residual_scratch is None:
        _residual_scratch = torch.empty_like(residual)
    # Both copies are part of the single-output, read-only input contract.
    output.copy_(hidden_states)
    _residual_scratch.copy_(residual)
    fused_add_rmsnorm(output, _residual_scratch, weight, eps=1e-5)
