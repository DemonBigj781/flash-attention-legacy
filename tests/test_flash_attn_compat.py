import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 2),
    reason="Jetson AGX Xavier SM 7.2 is required",
)


def test_equal_lengths_use_native_kernel(monkeypatch) -> None:
    import flash_attn

    calls = 0
    native_flash_attention = flash_attn.flash_attention

    def counted_flash_attention(*args, **kwargs):
        nonlocal calls
        calls += 1
        return native_flash_attention(*args, **kwargs)

    monkeypatch.setattr(flash_attn, "flash_attention", counted_flash_attention)

    q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.float16)
    output = flash_attn.flash_attn_func(q, q, q)

    assert calls == 1
    assert output.shape == q.shape
    assert output.is_contiguous()


def test_unequal_lengths_use_sdpa_fallback(monkeypatch) -> None:
    import flash_attn

    def unexpected_native_call(*args, **kwargs):
        raise AssertionError("native equal-length kernel must not handle cross-attention")

    monkeypatch.setattr(flash_attn, "flash_attention", unexpected_native_call)

    q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 23, 4, 64, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)

    output = flash_attn.flash_attn_func(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
    ).transpose(1, 2).contiguous()

    torch.testing.assert_close(output, expected)
    assert output.is_contiguous()
