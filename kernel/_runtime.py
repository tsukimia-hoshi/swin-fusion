"""PyTorch-side helpers shared by the attention and FFN executors."""
import torch
from torch import nn


def torch_compile_disable(fn):
    compiler = getattr(torch, "compiler", None)
    disable = getattr(compiler, "disable", None) if compiler is not None else None
    if disable is None:
        return fn
    return disable(fn)


def mark_cuda_graph_step() -> None:
    compiler = getattr(torch, "compiler", None)
    mark = getattr(compiler, "cudagraph_mark_step_begin", None) if compiler is not None else None
    if mark is not None:
        mark()


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


def dtype_to_tilelang(dtype: torch.dtype) -> str:
    if dtype is torch.float16:
        return "float16"
    if dtype is torch.bfloat16:
        return "bfloat16"
    if dtype is torch.float32:
        return "float32"
    raise TypeError(f"TileLang path only supports fp16/bf16/fp32 tensors, got {dtype}.")


def dense_output(x, out):
    """TileLang writes packed strides; use a temporary for a strided destination."""
    if out is not None:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out must match the input shape, dtype and device.")
        if out.is_contiguous():
            return out
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def finish_output(dst, out):
    return dst if out is None or dst is out else out.copy_(dst)


def cache_tensor(module, name, value, dtype):
    """Refresh in place so warmed CUDA graphs retain their buffer addresses."""
    buf = getattr(module, name)
    if buf is None or buf.shape != value.shape or buf.device != value.device or buf.dtype != dtype:
        buf = torch.empty(value.shape, device=value.device, dtype=dtype)
        setattr(module, name, buf)
    buf.copy_(value)
    return buf
