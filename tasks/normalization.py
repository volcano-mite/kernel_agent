"""Task contracts matching pinned FlashInfer Trace definitions and the native fused API."""

from typing import NamedTuple

from . import rmsnorm_workload as rms


class Normalization(NamedTuple):
    width: int
    eps: float
    fused: bool = False
    in_place: bool = False

    @property
    def api(self):
        return "fused_add_rmsnorm" if self.fused else "rmsnorm"


NATIVE_FUSED = "add_rmsnorm_inplace_h4096"
NORMALIZATION = {
    **{f"rmsnorm_h{width}": Normalization(width, 1e-6)
       for width in (128, 512, 1536, 2048, 7168)},
    rms.TASK_ID: Normalization(rms.HIDDEN_SIZE, rms.EPS),
    **{f"fused_add_rmsnorm_h{width}": Normalization(width, rms.EPS if width == 4096 else 1e-6, True)
       for width in (2048, 4096, 7168)},
    NATIVE_FUSED: Normalization(rms.HIDDEN_SIZE, rms.EPS, True, True),
}


def inputs(task, case, device):
    import torch

    spec = NORMALIZATION[task]
    x, weight = rms.generate_inputs(case, device, spec.width)
    if not spec.fused:
        return x, weight
    generator = torch.Generator(device=device).manual_seed(case["seed"] + 1)
    residual = torch.randn(x.shape, dtype=x.dtype, device=device, generator=generator)
    return x, residual, weight


class EagerNormalization:
    """FP32 arithmetic with preallocated buffers and the selected output contract."""

    def __init__(self, spec, args, output):
        import torch

        self.spec = spec
        self.torch = torch
        self.x, self.weight = args[0], args[-1]
        self.residual = args[1] if spec.fused else None
        self.output = output
        self.fp32 = torch.empty_like(self.x, dtype=torch.float32)
        self.squared = torch.empty_like(self.fp32)
        self.inverse = torch.empty((self.x.shape[0], 1), dtype=torch.float32, device=self.x.device)
        self.weight_fp32 = torch.empty_like(self.weight, dtype=torch.float32)

    def __call__(self):
        self.fp32.copy_(self.x)
        self.weight_fp32.copy_(self.weight)
        if self.residual is not None:
            self.fp32.add_(self.residual)
        if self.spec.in_place:
            self.residual.copy_(self.fp32)
        self.torch.pow(self.fp32, 2, out=self.squared)
        self.torch.mean(self.squared, dim=-1, keepdim=True, out=self.inverse)
        self.inverse.add_(self.spec.eps).rsqrt_()
        self.fp32.mul_(self.inverse).mul_(self.weight_fp32)
        self.output.copy_(self.fp32)


def flashinfer_call(spec, args, output):
    import torch
    from flashinfer import norm

    if not spec.fused:
        x, weight = args
        return lambda: norm.rmsnorm(x, weight, eps=spec.eps, out=output)

    x, residual, weight = args
    if spec.in_place:
        return lambda: norm.fused_add_rmsnorm(x, residual, weight, eps=spec.eps)

    # The trace returns one output and preserves its inputs. Include both copies
    # in the timed adapter, since the native API overwrites both of its buffers.
    residual_scratch = torch.empty_like(residual)

    def call():
        output.copy_(x)
        residual_scratch.copy_(residual)
        norm.fused_add_rmsnorm(output, residual_scratch, weight, eps=spec.eps)

    return call


def reference(spec, args):
    import torch

    x, weight = args[0], args[-1]
    fp32 = x.float()
    if spec.fused:
        fp32.add_(args[1])
    residual_output = fp32.to(x.dtype) if spec.in_place else None
    inverse = torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + spec.eps)
    return ((fp32 * inverse) * weight.float()).to(x.dtype), residual_output
