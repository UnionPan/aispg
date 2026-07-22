# aispg Phase 1: Reorganization and Toolchain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the RLC2026 multi-agent repository into the `aispg` single-agent research repository, with a working uv environment in which PyTorch and JAX share one GPU.

**Architecture:** This phase moves and deletes files; it writes no research code. Everything the paper does not need goes to `legacy/` (frozen, unmaintained) or is deleted. A new `src/aispg/` package is created as an importable skeleton whose `__init__.py` disables JAX memory preallocation before any jax import. The directory and GitHub rename happen last, after the environment is verified working.

**Tech Stack:** Python 3.12, uv, pytest, PyTorch, JAX (cuda12), mjollnir (editable path dependency).

Observed resolution: torch 2.13.0+cu130 alongside jax 0.9.2 on CUDA 12. The two ship separately-named runtime packages (`nvidia-*-cu13` and `nvidia-*-cu12`) and co-install without conflict; both report the Quadro RTX 6000 in a single process.

`jax[cuda12]` is a plain dependency rather than an optional extra, deliberately. `uv run` re-syncs from `pyproject.toml` and installs only default dependencies, so an extra is stripped on every invocation and JAX degrades to CPU with only a warning. Developer tools live in a PEP 735 `[dependency-groups]` table, which uv does install by default.

## Global Constraints

- Python floor is `>=3.11`, set by mjollnir's jax 0.9 and flax dependencies. This repository targets 3.12.
- mjollnir is consumed as an editable path dependency from `/home/union/quant/mjollnir`. Never vendored, never copied.
- JAX appears only behind the environment boundary adapter. No `import jax` anywhere in `ais/`, `pg/`, `training/`, or `diagnostics/`.
- All moves use `git mv` so history is preserved.
- `legacy/` is frozen and explicitly unmaintained. Its imports will break when `src/` is restructured. Do not fix them. Do not run its tests.
- Commits require SR&ED trailers: a `SRED-Type:` line and `SRED-Claim: AISPG`.
  Enforcement is a Claude Code plugin hook (`itp-hooks`), not a git hook, so it
  only intercepts commits made through Claude Code's Bash tool. Commits made
  directly in a terminal are not checked and must carry the trailers anyway.
- Markdown files must not contain box-drawing characters; a hook rejects them. Use plain indented lists for trees.
- Never use em dashes in prose. Use a plain dash.

## File Structure

Created in this phase:

- `pyproject.toml` - project metadata, dependencies, pytest and ruff config.
- `src/aispg/__init__.py` - sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, exposes `__version__`.
- `src/aispg/envs/__init__.py`, `ais/__init__.py`, `pg/__init__.py`, `training/__init__.py`, `diagnostics/__init__.py` - empty package markers with a one-line docstring stating each module's responsibility. Populated in phases 2 to 4.
- `tests/test_package_layout.py` - asserts the package imports and the subpackages exist.
- `tests/test_gpu_coexistence.py` - asserts torch and jax can both allocate on the GPU in one process.
- `README.md` - rewritten to describe the paper.

Relocated in this phase: everything listed in the spec's disposition table.

Deliberately not touched: `src/info_states/`, `src/pg_agents/reinforce.py`, `src/training/trainer.py`. These are rewritten in phase 2. Moving them now would break `legacy/` imports for no benefit, and phase 2 rewrites them against new interfaces anyway.

---

### Task 1: Safety tag and cleanup of untracked artifacts

Creates a recoverable point before any destructive change, then removes generated artifacts and the mistaken nested clone.

**Files:**
- Delete: `mjollnir/` (nested clone), `checkpoints/`, `ac_autoencoder_runs/`
- Modify: `.gitignore`

- [ ] **Step 1: Confirm the working tree state and record it**

```bash
cd /home/union/quant/RLC2026
git status --porcelain
```

Expected: the deletion of `pomarl.tex`, modifications to `.gitignore`, `notebooks/mcts.ipynb`, `src/info_states/__init__.py`, `src/training/__init__.py`, and untracked files including `.vscode/`, `scripts/train_ac_reinforce.py`, `src/info_states/ac_ae_lstm.py`, `src/info_states/ac_autoencoder/`, `src/training/ac_reinforce_trainer.py`.

- [ ] **Step 1b: Ignore editor state and artifact directories before anything is staged**

This must happen before the `git add -A` in the next step, or these get committed. `.lint-relative-paths-results.txt` and `.lychee-results.json` are output written by this repository's Claude Code hooks, and `.codex` is an empty marker file; none belong in git.

Append to `.gitignore`:

```
# aispg experiment artifacts
ac_autoencoder_runs/
checkpoints/
runs/

# editor and tooling state
.vscode/
.codex
.lint-relative-paths-results.txt
.lychee-results.json
```

- [ ] **Step 2: Commit the pending work so nothing is lost in the reorganization**

The untracked `ac_*` files are in-progress single-agent REINFORCE work that phase 2 uses as reference. They must be in git before files start moving.

```bash
git add -A
git commit -m "chore: check in pending AC REINFORCE work before reorganization

Snapshots the in-progress single-agent REINFORCE trainer and AC
autoencoder so the phase 1 reorganization has a clean starting tree.

SRED-Type: support-work
SRED-Claim: AISPG"
```

- [ ] **Step 3: Tag the pre-reorganization state**

```bash
git tag pre-aispg-reorg
git tag --list pre-aispg-reorg
```

Expected: `pre-aispg-reorg`

- [ ] **Step 4: Verify the nested clone is a separate repository with no unique work**

```bash
cd /home/union/quant/RLC2026/mjollnir && git status --porcelain && git log --oneline -1
cd /home/union/quant/mjollnir && git log --oneline -1
```

Expected: the nested clone's tree is clean and its HEAD matches the canonical clone at `/home/union/quant/mjollnir`. If the trees differ, STOP and report rather than deleting.

- [ ] **Step 5: Delete the nested clone and regenerable artifacts**

```bash
cd /home/union/quant/RLC2026
rm -rf mjollnir checkpoints ac_autoencoder_runs
ls -d mjollnir checkpoints ac_autoencoder_runs 2>&1
```

Expected: three "No such file or directory" errors.

- [ ] **Step 6: Confirm .vscode/ was not committed in Step 2**

```bash
git ls-files .vscode/ | head
```

Expected: no output. If it is tracked, `git rm -r --cached .vscode` and include that in the Step 7 commit.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "chore: remove nested mjollnir clone and generated artifacts

The nested clone duplicated /home/union/quant/mjollnir, which is the
canonical source for the editable dependency. Checkpoints and
autoencoder runs are regenerable and now gitignored.

SRED-Type: support-work
SRED-Claim: AISPG"
```

---

### Task 2: Move multi-agent code to legacy/

Freezes the RLC26 multi-agent work in one clearly-labelled place.

**Files:**
- Create: `legacy/README.md`
- Move: `lib/grid/`, `src/planning/`, `src/pg_agents/{mappo,qmix,a2c,ppo}.py`, `src/training/{ac_mappo_trainer,parallel_trainer}.py`, `demos/`, `notebooks/`, multi-agent tests, `notes/{pomarl,draft,RLC26}.tex`

- [ ] **Step 1: Create the legacy directory and its README**

Create `legacy/README.md`:

```markdown
# Legacy: RLC 2026 multi-agent work

This directory holds the multi-agent partially observable RL code written for
an RLC 2026 submission that was not pursued.
It is frozen and unmaintained.

Its imports reference the pre-reorganization `src/` layout and are expected to
be broken.
Do not fix them and do not run these tests.
The code is kept for reference only; the working version is at tag
`pre-aispg-reorg`.

The current paper is single-agent and lives in `paper/new_main.tex`.
```

- [ ] **Step 2: Move the multi-agent source**

```bash
cd /home/union/quant/RLC2026
mkdir -p legacy/lib legacy/src legacy/tests legacy/paper
git mv lib/grid legacy/lib/grid
git mv src/planning legacy/src/planning
git mv src/pg_agents/mappo.py src/pg_agents/qmix.py src/pg_agents/a2c.py src/pg_agents/ppo.py legacy/src/
git mv src/training/ac_mappo_trainer.py src/training/parallel_trainer.py legacy/src/
git mv demos legacy/demos
git mv notebooks legacy/notebooks
```

- [ ] **Step 3: Move the multi-agent tests**

All six multi-agent tests move, and so does `test_ac_training.py`: it imports `lib.fin.simulations` and `lib.fin.agents`, which Task 3 deletes. Leaving it behind would break the full test run in Task 7.

```bash
git mv tests/test_ac_ticker_calibration.py tests/test_almgren_chriss_env.py \
       tests/test_baseline_policies.py tests/test_grid_pursuit_evasion.py \
       tests/test_multi_agent_ac_env.py tests/test_nash_equilibrium.py \
       tests/test_ac_training.py \
       legacy/tests/
ls tests/
```

Expected: `tests/` is now empty. Task 4 adds the first tests of the new suite.

- [ ] **Step 3b: Confirm no test outside legacy imports deleted modules**

```bash
grep -rln "lib\.fin\|lib\.grid\|src\.planning" tests/ 2>/dev/null
```

Expected: no output.

- [ ] **Step 4: Move the superseded papers**

```bash
git mv notes/pomarl.tex notes/draft.tex notes/RLC26.tex legacy/paper/
```

- [ ] **Step 5: Verify nothing outside legacy imports the moved modules**

```bash
grep -rn "from lib.grid\|import lib.grid\|from src.planning\|pg_agents.mappo\|pg_agents.qmix" \
  --include="*.py" src/ tests/ scripts/ 2>/dev/null
```

Expected: no output. If there are hits outside `legacy/`, those files also belong in `legacy/`; move them and re-run.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: freeze RLC26 multi-agent work in legacy/

The current paper is single-agent, so MAPPO, QMIX, the competitive and
cooperative gridworlds, the planning baselines, and the multi-agent
demos and tests move to legacy/ where they are explicitly unmaintained.

SRED-Type: support-work
SRED-Claim: AISPG"
```

---

### Task 3: Delete lib/fin and relocate the reference and paper directories

Removes the mjollnir ancestor and puts the paper and third-party reference code in their final homes.

**Files:**
- Delete: `lib/`
- Move: `ais/` to `reference/ais-original/`, `notes/` to `paper/`

- [ ] **Step 1: Confirm nothing outside legacy imports lib.fin**

```bash
cd /home/union/quant/RLC2026
grep -rn "lib.fin\|from lib import\|import lib\b" --include="*.py" src/ tests/ scripts/ 2>/dev/null
```

Expected: no output. Hits mean the importing file belongs in `legacy/`; move it there first.

- [ ] **Step 2: Delete lib/**

`lib/fin` is superseded by mjollnir and `lib/grid` already moved in Task 2, so the whole directory goes. It remains recoverable at tag `pre-aispg-reorg`.

```bash
git rm -r --quiet lib
ls -d lib 2>&1
```

Expected: "No such file or directory"

- [ ] **Step 3: Move the vendored AIS reference code**

```bash
mkdir -p reference
git mv ais reference/ais-original
```

- [ ] **Step 4: Document that the reference code is not runnable**

Create `reference/README.md`:

```markdown
# Reference implementations

## ais-original

The vendored implementation from Subramanian, Sinha, Seraj and Mahajan,
"Approximate Information State for Approximate Planning and Reinforcement
Learning in Partially Observable Environments" (arXiv:2010.08843).

Kept for source reference and for citing the baseline numbers reported in that
paper.
It targets an old gym API and is not runnable on Python 3.12.
Porting it is out of scope; baseline comparison is against published numbers.
```

- [ ] **Step 5: Move the paper**

```bash
git mv notes paper
ls paper/
```

Expected: `config.sty`, `neurips_2025.sty`, `new_main.tex`, `ref.bib`, `rlj.bst`, `rlj.sty`, `supp/`

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: delete lib/fin, relocate paper/ and reference/

lib/fin is an outdated ancestor of mjollnir, which supersedes it on
every module and adds JAX kernels, calibration and packaging. The
vendored AIS code becomes read-only reference; notes/ becomes paper/.

SRED-Type: support-work
SRED-Claim: AISPG"
```

---

### Task 4: Package skeleton, JAX preallocation guard, and the uv environment

The one piece of real logic in this phase: JAX must not preallocate the GPU, or it starves PyTorch on the 24 GB card.

The package skeleton and the environment are one task because the skeleton's tests cannot pass until the package is installed. Splitting them would end Task 4 on a knowingly-red suite, which is not an independently verifiable deliverable.

**Files:**
- Create: `src/aispg/__init__.py`, `src/aispg/{envs,ais,pg,training,diagnostics}/__init__.py`, `pyproject.toml`, `experiments/README.md`
- Delete: `scripts/`, `src/main.py`, `src/config.py`, `src/testing/`
- Test: `tests/test_package_layout.py`

**Interfaces:**
- Produces: `aispg.__version__` (str). Subpackages `aispg.envs`, `aispg.ais`, `aispg.pg`, `aispg.training`, `aispg.diagnostics`, all importable and empty. Phase 2 populates `ais`, `pg`, `training`, `diagnostics`; phase 4 populates `envs.execution`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_package_layout.py`:

```python
"""The package skeleton exists and the JAX memory guard is set on import."""

import importlib
import subprocess
import sys

import pytest

SUBPACKAGES = ["envs", "ais", "pg", "training", "diagnostics"]


def test_package_imports():
    import aispg

    assert isinstance(aispg.__version__, str)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"aispg.{name}")


def test_preallocation_disabled_on_import():
    """Run in a subprocess so a leaked env var cannot make this pass falsely."""
    code = (
        "import os; assert 'XLA_PYTHON_CLIENT_PREALLOCATE' not in os.environ; "
        "import aispg; "
        "print(os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "false"


def test_preallocation_respects_explicit_user_setting():
    """A user who deliberately sets the variable keeps their value."""
    code = (
        "import os; os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'true'; "
        "import aispg; "
        "print(os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "true"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_package_layout.py -v`
Expected: FAIL, collection error `ModuleNotFoundError: No module named 'aispg'`

- [ ] **Step 3: Create the package root**

Create `src/aispg/__init__.py`:

```python
"""Policy gradient with approximate information states in POMDPs.

Reference implementation for "Policy Gradient with Approximate Information in
Partially Observable Markov Decision Processes" (see paper/new_main.tex).
"""

import os

# JAX preallocates 75% of device memory by default, which starves PyTorch when
# both share one GPU. mjollnir-backed environments run JAX in the same process
# as the torch agent, so this must be set before jax is first imported.
# setdefault, not assignment: a user who set this deliberately keeps their value.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

__version__ = "0.1.0"

__all__ = ["__version__"]
```

- [ ] **Step 4: Create the subpackages**

```bash
cd /home/union/quant/RLC2026
mkdir -p src/aispg/{envs,ais,pg,training,diagnostics}
```

Create `src/aispg/envs/__init__.py`:

```python
"""Single-agent POMDP environments behind one gymnasium API.

Classic low-dimensional POMDPs, MiniGrid, and the Almgren-Chriss execution
environment. This is the only layer permitted to import jax.
"""
```

Create `src/aispg/ais/__init__.py`:

```python
"""Approximate information state encoders and their self-prediction losses.

The fast timescale: maps history to a latent z, trained on reward prediction
and next-observation prediction.
"""
```

Create `src/aispg/pg/__init__.py`:

```python
"""REINFORCE-type policy gradient estimator over the information state space.

The slow timescale: maps the latent z to an action distribution.
"""
```

Create `src/aispg/training/__init__.py`:

```python
"""The two-timescale trainer.

One implementation for every environment. Imports envs, ais and pg through
their interfaces only, and nothing environment-specific.
"""
```

Create `src/aispg/diagnostics/__init__.py`:

```python
"""Empirical measurement of the approximation errors epsilon_t and delta_t.

Compares the learned AIS against the exact belief where one is computable,
and against the bound in the paper's approximate gradient dominance lemma.
"""
```

- [ ] **Step 5: Write pyproject.toml**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=77.0"]
build-backend = "setuptools.build_meta"

[project]
name = "aispg"
version = "0.1.0"
description = "Policy gradient with approximate information states in POMDPs"
readme = "README.md"
requires-python = ">=3.11"
license = "MIT"
authors = [{name = "Yunian Pan", email = "yp1170@nyu.edu"}]

dependencies = [
    "numpy>=1.24.0",
    "scipy>=1.10.0",
    "torch>=2.4.0",
    "jax[cuda12]>=0.9.0,<0.10",
    "gymnasium>=0.29.0",
    "minigrid>=2.3.0",
    "matplotlib>=3.7.0",
    "tqdm>=4.66.0",
    "mjollnir",
]

[dependency-groups]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "ruff>=0.1.0",
]

[tool.uv.sources]
mjollnir = { path = "/home/union/quant/mjollnir", editable = true }

[tool.setuptools.packages.find]
where = ["src"]
include = ["aispg*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "gpu: requires a CUDA device (deselect with '-m \"not gpu\"')",
]

[tool.ruff]
target-version = "py312"
line-length = 100
src = ["src", "tests", "experiments"]
exclude = ["legacy", "reference"]

[tool.ruff.lint]
select = ["E", "F", "W", "B", "UP", "RUF"]
ignore = ["E501"]
```

The `legacy` and `reference` exclusions matter: both contain code that is deliberately not maintained, and linting them would produce noise no one should act on.

- [ ] **Step 6: Remove the superseded entry points and create experiments/**

`scripts/` and `src/main.py` drive the multi-agent trainers and are replaced by `experiments/`. `src/config.py` is replaced by `src/aispg/config.py` in phase 2. `src/testing/` contains nothing but an empty `__init__.py`, so it is a straight delete with nothing to preserve.

`src/main.py` is not listed here: Task 2 moved it to `legacy/src/main.py` because it drove the multi-agent trainers.

```bash
cd /home/union/quant/RLC2026
git rm -r --quiet scripts src/config.py src/testing
mkdir -p experiments
```

Create `experiments/README.md` so the directory the README advertises is not empty:

```markdown
# Experiments

One entry point per paper figure.
Populated in phases 2 to 4: classic POMDPs and the diagnostics first, then
MiniGrid, then optimal execution.
```

- [ ] **Step 7: Create the environment and install**

```bash
cd /home/union/quant/RLC2026
uv venv --python 3.12
uv pip install -e ".[cuda,dev]"
```

Expected: resolves and installs torch, jax, and mjollnir as an editable path dependency. If jax and mjollnir's pin conflict, report the resolver output rather than loosening the pin, since mjollnir's `<0.10` bound is deliberate.

- [ ] **Step 8: Run the tests written in Step 1 and verify they now pass**

Run: `uv run pytest tests/test_package_layout.py -v`
Expected: all 7 tests PASS (1 package import, 5 subpackage imports, 2 preallocation tests).

- [ ] **Step 9: Verify mjollnir resolves to the canonical clone**

```bash
uv run python -c "import mjollnir; print(mjollnir.__file__)"
```

Expected: a path under `/home/union/quant/mjollnir/src/mjollnir/`. Any other path means the editable source is wrong; fix `[tool.uv.sources]` before continuing.

- [ ] **Step 10: Commit**

```bash
git add -A
git commit -m "feat: add aispg package skeleton and uv environment

Setting XLA_PYTHON_CLIENT_PREALLOCATE=false at package import keeps JAX
from claiming 75% of the GPU and starving PyTorch, since mjollnir-backed
environments run JAX in the same process as the torch agent.

Installs mjollnir editable from the canonical clone rather than
vendoring it. Lint excludes legacy/ and reference/, which are
deliberately unmaintained.

SRED-Type: experimental-development
SRED-Claim: AISPG"
```

---

### Task 5: Verify PyTorch and JAX coexist on the GPU

The central technical risk of the whole design. Phase 4 is built on both frameworks sharing one process; if that fails, the design needs revisiting before more code is written on top of it.

**Files:**
- Test: `tests/test_gpu_coexistence.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_gpu_coexistence.py`:

```python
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
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/test_gpu_coexistence.py -v`
Expected: 3 tests PASS.

If `test_torch_can_still_allocate_after_jax_warmup` fails with a CUDA OOM, the preallocation guard is not taking effect. Diagnose in this order before changing the design: confirm `aispg` is imported before `jax` anywhere in the chain; confirm the env var is visible with `uv run python -c "import aispg, os; print(os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'])"`; if both hold, fall back to `XLA_PYTHON_CLIENT_MEM_FRACTION=0.4` and report the finding, since it means the design's single-process assumption needs the spec's two-env fallback.

- [ ] **Step 3: Record the observed device split**

```bash
uv run python -c "
import aispg, torch, jax
print('torch:', torch.cuda.get_device_name(0))
print('jax  :', jax.devices())
"
```

Expected: `Quadro RTX 6000` and a JAX device list containing a `cuda` device. Paste this output into the commit body so the working configuration is on record.

- [ ] **Step 4: Commit**

```bash
git add tests/test_gpu_coexistence.py
git commit -m "test: verify torch and jax share the GPU in one process

Covers the central technical risk of the design: phase 4 steps mjollnir
JAX kernels while the torch agent holds parameters on the same device.
Includes an end-to-end almgren_chriss_step through make_market_step.

SRED-Type: experimental-development
SRED-Claim: AISPG"
```

---

### Task 6: Rewrite the README

The repository's front door still says "RLC 2026".

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Write the README**

Replace `README.md` entirely:

```markdown
# aispg

Reference implementation for "Policy Gradient with Approximate Information in
Partially Observable Markov Decision Processes".

The paper studies policy gradient dynamics in POMDPs where the agent acts on a
learned approximate information state (AIS) rather than the full history.
It analyses a two-timescale scheme: a fast update that learns the AIS by
self-prediction, and a slow policy gradient update computed in that latent
space, biased by the AIS approximation error.

This repository contains every experiment in the paper.

## Layout

- `src/aispg/envs/` - single-agent POMDPs behind one gymnasium API
- `src/aispg/ais/` - AIS encoders and self-prediction losses (fast timescale)
- `src/aispg/pg/` - REINFORCE estimator over the information state (slow timescale)
- `src/aispg/training/` - the two-timescale trainer, one implementation for all environments
- `src/aispg/diagnostics/` - empirical measurement of the approximation errors
- `experiments/` - one entry point per paper figure
- `paper/` - the manuscript
- `reference/` - third-party code, read-only
- `legacy/` - frozen earlier multi-agent work, unmaintained

## Experiments

Classic low-dimensional POMDPs (Tiger, Voicemail, CheeseMaze) admit an exact
belief state, so the approximation errors the theory is stated in terms of can
be measured directly rather than only inferred from learning curves.
MiniGrid provides the high-dimensional case.

The financial experiment is optimal execution under Almgren-Chriss impact with
Heston dynamics, built on the market kernel in
[mjollnir](https://github.com/unionpan/mjollnir).
Partial observability there is structural: the agent sees execution prices,
fills, remaining inventory and time, but never the latent variance driving
them, so the AIS has a genuine inference problem.

## Install

Requires Python >= 3.11 and an NVIDIA GPU.
mjollnir is consumed as an editable dependency; clone it alongside this
repository and adjust the path in `[tool.uv.sources]` if yours differs.

```bash
uv sync
uv run pytest
```

CUDA JAX is a plain dependency rather than an optional extra, deliberately.
`uv run` re-syncs from `pyproject.toml` and installs only default dependencies,
so an extra would be stripped on every invocation and JAX would fall back to
CPU with only a warning.

PyTorch and JAX share one GPU in a single process.
`aispg/__init__.py` disables JAX memory preallocation so JAX cannot starve
torch; import `aispg` before `jax` for that guard to apply.

## License

MIT
```

- [ ] **Step 2: Verify no box-drawing characters slipped in**

The commit hook rejects them.

```bash
grep -nP '[\x{2500}-\x{257F}]' README.md
```

Expected: no output.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: rewrite README for the single-agent AIS-PG paper

SRED-Type: support-work
SRED-Claim: AISPG"
```

---

### Task 7: Rename the directory and the GitHub remote

Done last, because renaming the working directory invalidates open shells, editor sessions and any absolute path baked into tooling.

**STOP: this task changes a GitHub repository name, which is outward-facing and affects anyone holding the old URL. Confirm with the user before running Step 3.**

**Files:**
- Modify: `pyproject.toml` (mjollnir path is unaffected, but verify), git remote URL

- [ ] **Step 1: Verify the tree is clean and everything passes before renaming**

```bash
cd /home/union/quant/RLC2026
git status --porcelain
uv run pytest -v
```

Expected: empty status, all tests pass. Do not rename on a dirty tree.

- [ ] **Step 2: Find absolute paths that will break**

```bash
grep -rn "RLC2026" --include="*.py" --include="*.toml" --include="*.md" \
  --include="*.sh" src/ tests/ paper/ pyproject.toml README.md 2>/dev/null
```

Expected: no output. Any hit must be fixed before renaming, or it becomes a dangling path.

- [ ] **Step 3: Rename the GitHub repository**

Requires user confirmation. This breaks the old clone URL for anyone else holding it; GitHub redirects, but the redirect is not permanent-safe.

```bash
gh repo rename aispg --repo UnionPan/RLC2026
```

- [ ] **Step 4: Rename the local directory and update the remote**

```bash
cd /home/union/quant
mv RLC2026 aispg
cd /home/union/quant/aispg
git remote set-url origin git@github.com:UnionPan/aispg.git
git remote -v
```

Expected: both fetch and push show `git@github.com:UnionPan/aispg.git`

- [ ] **Step 5: Rebuild the environment**

The venv hardcodes absolute paths, so it does not survive a directory move.

```bash
cd /home/union/quant/aispg
rm -rf .venv
uv venv --python 3.12
uv pip install -e ".[cuda,dev]"
uv run pytest -v
```

Expected: all tests pass from the new location.

- [ ] **Step 6: Push**

```bash
git push origin main
git push origin pre-aispg-reorg
```

Pushing the tag matters: it is the recovery point for everything this phase deleted.

- [ ] **Step 7: Commit any residual changes**

```bash
git status --porcelain
```

Expected: empty. If the remote URL change or venv rebuild left artifacts, commit them with the standard trailers.

---

## Phase 1 completion criteria

- `uv run pytest` passes from `/home/union/quant/aispg`.
- `uv run python -c "import aispg, mjollnir"` succeeds, with mjollnir resolving to `/home/union/quant/mjollnir/src/mjollnir/`.
- Torch and JAX both report GPU devices in one process, and the 2 GB torch allocation after JAX warmup succeeds.
- No `lib/` directory; no nested `mjollnir/`; `legacy/`, `reference/` and `paper/` populated as in the spec's disposition table.
- Tag `pre-aispg-reorg` exists on the remote.

Phase 2 begins from here and rewrites `src/info_states/`, `src/pg_agents/reinforce.py` and `src/training/trainer.py` into `src/aispg/{ais,pg,training}/` against the classic POMDP environments.
