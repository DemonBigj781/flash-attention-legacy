"""Small flash-attn API compatibility layer for ComfyUI.

ComfyUI imports ``flash_attn_func`` from the top-level ``flash_attn`` package
and passes tensors in ``[batch, sequence, heads, head_dim]`` order. The legacy
kernel uses ``[batch, heads, sequence, head_dim]`` instead, so this module
adapts the layout without changing ComfyUI's normal backend interface.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from flash_attn_legacy import __version__, flash_attention


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """Run Xavier legacy attention through the common flash-attn interface."""
    del deterministic

    if window_size != (-1, -1):
        raise NotImplementedError("flash-attn-legacy does not support windowed attention")
    if alibi_slopes is not None:
        raise NotImplementedError("flash-attn-legacy does not support ALiBi")
    if return_attn_probs:
        raise NotImplementedError("flash-attn-legacy does not return attention probabilities")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must use [batch, sequence, heads, head_dim]")
    q_bhnd = q.transpose(1, 2)
    k_bhnd = k.transpose(1, 2)
    v_bhnd = v.transpose(1, 2)

    use_legacy_kernel = (
        dropout_p == 0.0
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and v.dtype == torch.float16
        and q.shape[1] == k.shape[1] == v.shape[1]
        and q.shape[-1] in (32, 64, 96, 128, 256)
    )
    if use_legacy_kernel:
        output = flash_attention(
            q_bhnd,
            k_bhnd,
            v_bhnd,
            softmax_scale=softmax_scale,
            is_causal=causal,
        )
    else:
        if q_bhnd.shape[1] != k_bhnd.shape[1]:
            if q_bhnd.shape[1] % k_bhnd.shape[1] != 0:
                raise ValueError("query heads must be divisible by key/value heads")
            repeats = q_bhnd.shape[1] // k_bhnd.shape[1]
            k_bhnd = k_bhnd.repeat_interleave(repeats, dim=1)
            v_bhnd = v_bhnd.repeat_interleave(repeats, dim=1)
        output = F.scaled_dot_product_attention(
            q_bhnd,
            k_bhnd,
            v_bhnd,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
        )
    return output.transpose(1, 2).contiguous()


__all__ = ["flash_attn_func"]
