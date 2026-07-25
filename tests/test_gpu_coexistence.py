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
    # jax.devices() raises, rather than returning an empty list, when the CUDA
    # backend cannot initialize - for instance a driver/library version
    # mismatch after an unrebooted driver update, or a host with no GPU at all.
    # Treat that as a skip, not a hard error: these are hardware-dependent
    # tests, and a raw JaxRuntimeError traceback hides the real cause.
    try:
        gpu_devices = [d for d in jax.devices() if d.platform == "gpu"]
    except Exception as exc:
        pytest.skip(f"jax could not initialize a GPU backend: {exc}")
    if not gpu_devices:
        pytest.skip("jax has no GPU backend")


def test_both_frameworks_allocate_on_gpu(require_cuda):
    import jax.numpy as jnp

    j = jnp.ones((2048, 2048))
    t = torch.ones((2048, 2048), device="cuda")

    assert float(j.sum()) == pytest.approx(2048 * 2048)
    assert t.sum().item() == pytest.approx(2048 * 2048)


def test_jax_warmup_leaves_most_of_device_free(require_cuda):
    """The guard's direct effect: a real JAX computation must not hog the card.

    Measured on a 24 GB Quadro RTX 6000: with the guard active, JAX's warmup
    matmul uses about 1.2 GB, leaving about 95% of the device free. With the
    guard disabled (XLA_PYTHON_CLIENT_PREALLOCATE=true set before this
    process starts), JAX preallocates about 18.2 GB, leaving only about 25%
    free. A 50% threshold sits well between those two measured outcomes, so
    it genuinely discriminates guard-active from guard-disabled instead of
    passing either way.
    """
    import jax.numpy as jnp

    _ = (jnp.ones((4096, 4096)) @ jnp.ones((4096, 4096))).block_until_ready()

    free, total = torch.cuda.mem_get_info()
    assert free / total > 0.5


def test_torch_can_claim_bulk_of_device_after_jax_warmup(require_cuda):
    """Torch must be able to claim most of the card after JAX has warmed up.

    The request is 40% of TOTAL device memory, computed at runtime from
    torch.cuda.mem_get_info() rather than a fixed byte count, so the test
    stays meaningful on hardware other than the one it was measured on.
    Measured on a 24 GB Quadro RTX 6000, 40% is about 9.6 GB: with the guard
    active (about 22 GB free after JAX's ~1.2 GB warmup) the allocation
    succeeds; with the guard disabled (about 5.6 GB free after JAX's ~18.2 GB
    preallocation) it OOMs, since 9.6 GB does not fit in 5.6 GB free.
    """
    import jax.numpy as jnp

    _ = (jnp.ones((4096, 4096)) @ jnp.ones((4096, 4096))).block_until_ready()

    _, total = torch.cuda.mem_get_info()
    n_bytes = int(total * 0.4)
    n_elems = n_bytes // 4  # float32

    t = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    try:
        assert t.numel() == n_elems
    finally:
        del t
        torch.cuda.empty_cache()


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
