"""Correctness tests of the model and the Softmax swap (run: python test_model.py)."""
import torch

from model import TinyTransformer, c_layernorm, c_softmax, exact_softmax


def test_c_layernorm_matches_module_when_converged():
    torch.manual_seed(0)
    norm = torch.nn.LayerNorm(64)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.3)
        norm.bias.normal_(0.0, 0.3)
    x = torch.randn(3, 50, 64) * 2.0
    y = c_layernorm(nr_iters=30)(x, norm)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.max(torch.abs(y - norm(x))) < 1e-5


def test_layernorm_is_actually_used():
    torch.manual_seed(0)
    model = TinyTransformer().eval()
    x = torch.randn(5, 1, 28, 28)
    with torch.no_grad():
        exact = model(x)
        converged = model(x, layernorm_fn=c_layernorm(30))
        coarse = model(x, layernorm_fn=c_layernorm(1, recip_lut_size=4))
    assert (converged - exact).abs().max() < 1e-4
    assert (coarse - exact).abs().max() > 1e-2


def test_c_softmax_acts_on_last_axis():
    x = torch.randn(3, 4, 50, 50, dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    y = c_softmax(0.25)(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.allclose(y.sum(-1), torch.ones(3, 4, 50), atol=1e-5)
    assert torch.max(torch.abs(y - exact_softmax(x))) < 0.01


def test_model_output_shape():
    torch.manual_seed(0)
    logits = TinyTransformer()(torch.randn(5, 1, 28, 28))
    assert logits.shape == (5, 10)


def test_softmax_is_actually_used_in_attention():
    torch.manual_seed(0)
    model = TinyTransformer().eval()
    x = torch.randn(5, 1, 28, 28)
    with torch.no_grad():
        exact = model(x)
        fine = model(x, c_softmax(0.25))
        coarse = model(x, c_softmax(8.0))
    assert not torch.equal(exact, coarse)
    assert (fine - exact).abs().max() < (coarse - exact).abs().max()


def test_gradients_reach_all_parameters():
    torch.manual_seed(0)
    model = TinyTransformer()
    model(torch.randn(2, 1, 28, 28)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"{len(tests)} tests passed.")
