import math

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_xavier_sdxl_length_forward_is_correct_and_synchronous():
    if torch.cuda.get_device_capability() != (7, 2):
        pytest.skip("Jetson Xavier SM 7.2 required")

    from flash_attn_legacy import flash_attention

    batch, heads, sequence, head_dim = 1, 1, 4096, 64
    scale = 1.0 / math.sqrt(head_dim)

    with torch.inference_mode():
        q = torch.randn(batch, heads, sequence, head_dim, device="cuda", dtype=torch.float16) * 0.2
        k = torch.randn_like(q) * 0.2
        v = torch.randn_like(q) * 0.2

        actual = flash_attention(q, k, v, softmax_scale=scale)
        torch.cuda.synchronize()

        expected = F.scaled_dot_product_attention(q, k, v, scale=scale)
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=1e-2)

        for _ in range(15):
            repeated = flash_attention(q, k, v, softmax_scale=scale)
            torch.cuda.synchronize()
            torch.testing.assert_close(repeated, actual, rtol=0.0, atol=0.0)
