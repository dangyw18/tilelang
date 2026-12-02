"""pytest test for example_mha.py — MHA Mix kernel (SimdVF softmax)."""

import pytest
import torch
import tilelang

from example_mha import mha, ref_program


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_mha(dynamic):
    D = 128
    shapes = ((4096, 128), (4097, 128), (4097, 256), (128, 128), (1024, 1024), (4096, 4096)) if dynamic else ((4096, 4096),)

    kernel = tilelang.compile(
        mha(D, None if dynamic else 4096),
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    for q_len, kv_len in shapes:
        Q = torch.randn(q_len, D, dtype=torch.bfloat16, device=device)
        K = torch.randn(kv_len, D, dtype=torch.bfloat16, device=device)
        V = torch.randn(kv_len, D, dtype=torch.bfloat16, device=device)

        O = kernel(Q, K, V)
        torch.npu.synchronize()

        expected = ref_program(Q, K, V).cpu()
        max_diff = (O.cpu() - expected).abs().max().item()
        rel = max_diff / expected.abs().max().item()
        assert rel < 0.05, f"q_len={q_len}, kv_len={kv_len}, rel={rel:.4f}"


@pytest.mark.parametrize(
    "q_len,kv_len",
    [(128, 128), (4096, 4096), (7168, 7168), (4097, 4096)],
    ids=["small", "balanced", "persistent", "q-tail"],
)
def test_mha_optimized(q_len, kv_len, tmp_path):
    """Exercise the opt-in FP32 path, persistent Q tiles and a nonaligned Q tail."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from core import build

    kernel = build(q_len, kv_len, tmp_path / f"q{q_len}-kv{kv_len}")
    with torch.no_grad():
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            Q = torch.randn(q_len, 128, dtype=torch.bfloat16, device="npu")
            K = torch.randn(kv_len, 128, dtype=torch.bfloat16, device="npu")
            V = torch.randn(kv_len, 128, dtype=torch.bfloat16, device="npu")
            output = kernel(Q, K, V)
            torch.npu.synchronize()
            expected = ref_program(Q, K, V)
            assert output.shape == expected.shape
            assert output.dtype == torch.float32
            assert torch.isfinite(output).all()
            torch.testing.assert_close(output, expected, atol=0.05, rtol=0.05)
            relative_max = (output - expected).abs().max().item() / max(expected.abs().max().item(), 1e-30)
            assert relative_max < 0.05


def test_mha_dynamic_balanced(tmp_path, monkeypatch):
    """Reuse three compiled kernels over independently changing lengths."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    from core import build

    kernel = build(None, None, tmp_path / "dynamic")

    def no_recompile(*args, **kwargs):
        raise AssertionError("Dynamic invocation must not compile another kernel")

    monkeypatch.setattr(tilelang, "compile", no_recompile)
    with torch.no_grad():
        for qn, kn in ((1, 128), (65, 256), (257, 512), (4096, 128), (4097, 256), (4096, 4096), (7168, 7168), (1024, 1024), (4097, 4096)):
            for seed in (42, 43, 44):
                torch.manual_seed(seed)
                q = torch.randn(qn, 128, dtype=torch.bfloat16, device="npu")
                k = torch.randn(kn, 128, dtype=torch.bfloat16, device="npu")
                v = torch.randn_like(k)
                output = kernel(q, k, v)
                torch.npu.synchronize()
                expected = ref_program(q, k, v)
                assert output.shape == expected.shape and output.dtype == torch.float32
                assert torch.isfinite(output).all()
                torch.testing.assert_close(output, expected, atol=0.05, rtol=0.05)
                relative = (output - expected).abs().max().item() / max(expected.abs().max().item(), 1e-30)
                assert relative < 0.05
                print(f"[dynamic-reuse] q={qn} kv={kn} seed={seed} relative_max={relative:.6f} passed=True", flush=True)


if __name__ == "__main__":
    test_mha(dynamic=False)
    test_mha(dynamic=True)
    print("PASS: test_mha")
