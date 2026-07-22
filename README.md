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
