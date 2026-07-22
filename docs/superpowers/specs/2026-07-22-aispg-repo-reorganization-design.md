# aispg: Repository Reorganization Design

Date: 2026-07-22
Status: Approved

## Context

This repository was built for an RLC 2026 submission on multi-agent partially observable RL, with `pomarl.tex` as the paper.
That submission target has been dropped.
The current paper is `notes/new_main.tex`, "Policy Gradient with Approximate Information in Partially Observable Markov Decision Processes", which is single-agent and theoretical.
Its `\section{Experiment}` (line 612) and appendix `\section{Experiment Setup}` (line 915) are both empty stubs.

The goal of this reorganization is a repository that contains every experiment for that paper, grid-world and financial, and nothing that does not serve it.

Two external facts shape the design.

First, `lib/fin/` is an outdated ancestor of the `mjollnir` package at `/home/union/quant/mjollnir`.
They share subdirectory names (`processes`, `pricer`, `derivatives`, `calibration`, `simulations`), and mjollnir is a strict superset on the modeling side, adding Bates, 3/2, 4/2, short-rate and stochastic-local-vol processes, JAX kernels, a calibration pipeline, packaging, CI and docs.

Second, mjollnir already ships the Almgren-Chriss engine.
`mjollnir.jax.almgren_chriss_step(spot, net_flow, adv, sigma, eta, gamma)` returns `(exec_price, new_spot)`, implementing the temporary and permanent impact decomposition as a pure, jit/vmap/grad-safe function.
`mjollnir.jax.make_market_step` composes an impact function with Heston QE dynamics into a jittable `(MarketState, net_flow) -> MarketState`.
`MarketState` deliberately excludes agent state; its docstring states that inventories, cash and beliefs belong to the caller's carry.
mjollnir is therefore designed to be wrapped the way this paper needs, and the division of labor is already drawn by its own API.

## Decisions

| Decision | Choice |
|---|---|
| Multi-agent code | Move to `legacy/`, frozen |
| JAX/PyTorch bridge | mjollnir as env only; PyTorch agent; conversion at the env boundary |
| `lib/fin` | Delete entirely; write our own Almgren-Chriss env on mjollnir's kernel |
| Grid experiments | Classic low-dim POMDPs plus MiniGrid |
| Toolchain | `uv` with `pyproject.toml`, single virtual environment |
| Renaming | Full rename of package, directory and git remote to `aispg` |

## Architecture

### Guiding principle

The paper argues that AIS-PG is one algorithm.
The repository should demonstrate that rather than contain three variants of it.
So `training/` implements the two-timescale loop exactly once and never imports anything environment-specific.
Every environment presents the same single-agent gymnasium API, whether it is a five-state POMDP or a Heston market.

### Layout

Target tree, rooted at `/home/union/quant/aispg/`:

- `pyproject.toml` - uv-managed, mjollnir as editable path dep
- `README.md`
- `src/aispg/`
  - `__init__.py` - sets `XLA_PYTHON_CLIENT_PREALLOCATE` before any jax import
  - `envs/`
    - `classic/` - Tiger, Voicemail, CheeseMaze, plus exact belief filter
    - `minigrid/` - single-agent MiniGrid wrappers
    - `execution/` - Almgren-Chriss POMDP over `mjollnir.jax`
  - `ais/` - encoders and self-prediction losses (fast timescale)
  - `pg/` - REINFORCE estimator and policy networks (slow timescale)
  - `training/` - the two-timescale trainer
  - `diagnostics/` - empirical epsilon_t and delta_t measurement
  - `config.py`
- `experiments/` - one entry point per paper figure
- `tests/`
- `paper/` - new_main.tex, ref.bib, supp/, figures/
- `reference/ais-original/` - vendored Subramanian et al., read-only baseline
- `legacy/` - frozen RLC26 multi-agent code

`lib/` disappears.
`lib/fin` is deleted as superseded by mjollnir.
`lib/grid` is entirely multi-agent (competitive, cooperative, pursuit-evasion) and moves to `legacy/`.

### Components

**`envs/`** exposes gymnasium-API single-agent POMDPs.
The execution environment holds inventory and cash in its own carry and calls `make_market_step(impact=almgren_chriss_step, dynamics=qe_heston_step)`.
One adapter at the environment boundary converts `jax.Array` to `torch.Tensor`, so JAX appears nowhere else in the codebase.
The classic environments additionally expose an exact Bayesian belief filter, used only by `diagnostics/` and never by the agent.

**`ais/`** provides `encode(history) -> z` plus the self-prediction losses: reward prediction and next-observation prediction under KL or MMD.
This regroups the existing `src/info_states/ae_lstm.py`, `ae_transformer.py`, `lstm.py`, `mlp.py` and `grid_autoencoder/`.

**`pg/`** provides the REINFORCE-type gradient estimator taking `z` as input, per the paper's direct policy gradient on the information state space, plus the policy networks.

**`training/`** implements the two-timescale loop: a fast AIS update and a slow policy-gradient update.
It consumes `envs`, `ais` and `pg` through their interfaces only.

**`diagnostics/`** measures the realized approximation errors epsilon_t and delta_t against the exact belief where one is computable, and compares them to the bound in the paper's approximate gradient dominance lemma.
This is what makes the repository a theory paper's artifact rather than a collection of learning curves.

### Data flow

Per environment step: the environment emits an observation, `ais.encode` maps the history to a latent `z`, `pg.policy` maps `z` to an action distribution, and the sampled action returns to the environment.
Two updates run concurrently on that trajectory data.
The fast update adjusts the AIS encoder on the self-prediction loss.
The slow update adjusts the policy on the REINFORCE gradient computed in the latent space.
The bias the paper analyzes is exactly the coupling between these two: the slow update consumes representations the fast update has not yet converged.

### The financial experiment as a POMDP

Underlying state is `(spot, variance, inventory, cash, t)`.
The agent observes execution prices, fills, remaining inventory and elapsed time.
It never observes `variance`.
Reward is implementation shortfall.

Partial observability here is structural, arising from latent stochastic volatility, so the AIS has a real inference job to do.
This is a materially stronger experimental setup than injecting artificial observation noise into an otherwise fully observable problem.

### Grid experiments

Tiger, Voicemail and CheeseMaze are rewritten against the modern gymnasium API.
In these environments the exact belief state is computable, which is what enables the epsilon/delta measurement above.
MiniGrid provides the high-dimensional case and reuses the existing grid autoencoder.

Together these match the benchmark suite of Subramanian et al., giving direct baseline comparability, and give the paper both a theory-validation result and a scaling result.

## Environment and GPU

A single `uv`-managed `.venv` on Python 3.12, which satisfies mjollnir's `>=3.11` floor.
Dependencies: `torch` (cu12), `jax[cuda12]`, and `mjollnir` installed editable from `/home/union/quant/mjollnir`.

JAX preallocates 75 percent of device memory by default, which would starve torch on the 24 GB Quadro RTX 6000.
`src/aispg/__init__.py` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` before any jax import, so this is handled once rather than remembered per script.

The nested clone at `RLC2026/mjollnir` is deleted; the canonical clone at `/home/union/quant/mjollnir` is the editable dependency source.

## Testing

- Environment API conformance tests for every environment.
- Determinism under fixed seed, for both the torch and the JAX-backed environments.
- Gradient and shape smoke tests for the two-timescale trainer.
- A convergence test that AIS-PG recovers the known-optimal Tiger policy. Tiger's optimum is analytically known, making this a genuine correctness check rather than a regression snapshot.
- Diagnostics tests asserting that measured epsilon_t and delta_t go to zero as the AIS encoder is trained toward the exact belief.

## Disposition of every existing path

| Current path | Disposition |
|---|---|
| `lib/fin/` | Delete. Superseded by mjollnir. |
| `lib/grid/` | `legacy/grid/`. Entirely multi-agent. |
| `src/info_states/` | Becomes `src/aispg/ais/`. |
| `src/pg_agents/reinforce.py`, `networks.py`, `base.py` | Becomes `src/aispg/pg/`. |
| `src/pg_agents/mappo.py`, `qmix.py`, `a2c.py`, `ppo.py` | `legacy/`. Multi-agent or not used by the paper. |
| `src/training/trainer.py`, `buffer.py`, `utils.py` | Basis for `src/aispg/training/`. |
| `src/training/ac_mappo_trainer.py`, `parallel_trainer.py` | `legacy/`. |
| `src/training/ac_reinforce_trainer.py` | Reference for the new two-timescale trainer, then removed. |
| `src/planning/` | `legacy/`. The paper's baselines are AIS-based RL methods, not planners. |
| `src/testing/`, `src/main.py`, `src/config.py` | Fold into the new package or delete; audited during the move. |
| `demos/` | `legacy/`. All multi-agent. |
| `tests/` | Multi-agent tests to `legacy/`; the rest rewritten against the new envs. |
| `scripts/` | Superseded by `experiments/`; audited then deleted. |
| `notebooks/mcts.ipynb` | `legacy/`. |
| `notes/new_main.tex`, `ref.bib`, `supp/`, `*.sty`, `*.bst` | `paper/`. |
| `notes/pomarl.tex`, `draft.tex`, `RLC26.tex`, root `pomarl.tex` | `legacy/`. |
| `ais/` | `reference/ais-original/`. |
| `checkpoints/`, `ac_autoencoder_runs/` | Delete. Multi-agent or regenerable; already gitignored. |
| `mjollnir/` (nested clone) | Delete. |

## Migration notes

The full rename covers the Python package, the directory `/home/union/quant/RLC2026` to `/home/union/quant/aispg`, and the GitHub remote.
Absolute paths in existing configs need auditing as part of that step.

`reference/ais-original/` retains the vendored Subramanian et al. code for source reference and for citing their reported baseline numbers.
It is not made runnable on Python 3.12; it targets an old gym API and porting it is out of scope.
Baseline comparison is against published numbers, not re-execution.

## Phasing

The work decomposes into four phases, each independently verifiable.
Phase 1 is a prerequisite for the rest; phases 3 and 4 are independent of each other.

1. **Reorganization and toolchain.** Rename, move `legacy/` and `reference/`, delete `lib/fin` and the nested clone, create `pyproject.toml` and the uv environment, verify torch and jax coexist on the GPU. No new research code.
2. **Core algorithm on classic POMDPs.** Tiger, Voicemail, CheeseMaze with exact belief filters; `ais/`, `pg/`, `training/`, `diagnostics/`; the Tiger convergence test. This is where the paper's central claim gets validated.
3. **MiniGrid.** The high-dimensional case, reusing the grid autoencoder.
4. **Financial.** The Almgren-Chriss POMDP over mjollnir, plus the JAX-to-torch boundary adapter.

Each phase gets its own implementation plan.
This spec covers phase 1 in full detail and fixes the interfaces the later phases build against.

## Out of scope

- Multi-agent AIS-PG. The code is preserved in `legacy/` but is not maintained or tested.
- Porting the AIS or policy implementations to JAX.
- Contributing the Almgren-Chriss environment upstream to mjollnir. The environment stays here so the paper's timeline does not depend on mjollnir releases.
