"""PyTorch and JAX must share one GPU in one process.

mjollnir-backed environments step JAX kernels while the torch agent holds its
parameters on the same device. Without the preallocation guard in
aispg/__init__.py, JAX claims most of the card and torch allocations fail.
"""

import pytest

import aispg  # noqa: F401  -- imported for its XLA_PYTHON_CLIENT_PREALLOCATE guard

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("jax has no GPU backend")


def test_both_frameworks_allocate_on_gpu(require_cuda):
    import jax.numpy as jnp

    j = jnp.ones((2048, 2048))
    t = torch.ones((2048, 2048), device="cuda")

    assert float(j.sum()) == pytest.approx(2048 * 2048)
    assert t.sum().item() == pytest.approx(2048 * 2048)


def test_torch_can_still_allocate_after_jax_warmup(require_cuda):
    """The failure mode this guards: JAX preallocating and starving torch.

    2 GB is far below the 24 GB card but far above what is left if JAX has
    claimed its default 75%.
    """
    import jax.numpy as jnp

    _ = (jnp.ones((4096, 4096)) @ jnp.ones((4096, 4096))).block_until_ready()

    n_elems = 2 * 1024**3 // 4  # 2 GB of float32
    t = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    assert t.numel() == n_elems


def test_mjollnir_market_step_runs_on_gpu(require_cuda):
    """The actual phase 4 dependency, exercised end to end."""
    import jax.numpy as jnp
    from mjollnir.jax import MarketState, almgren_chriss_step, make_market_step

    def impact(spot, net_flow):
        exec_price, new_spot = almgren_chriss_step(
            spot, net_flow, adv=1e6, sigma=0.2, eta=1.0, gamma=0.1
        )
        del exec_price
        return new_spot

    step = make_market_step(
        dt=1 / 252, mu=0.0, kappa=2.0, theta=0.04,
        sigma_v=0.3, rho=-0.7, impact=impact,
    )
    state = MarketState.create(spot=100.0, variance=0.04, key=jax.random.key(0))
    out = step(state, jnp.asarray(1000.0))

    assert jnp.isfinite(out.spot)
    assert out.variance >= 0.0
    assert int(out.t) == 1
