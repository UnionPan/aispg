# Phase 2 source

The pre-reorganization `src/info_states/`, `src/pg_agents/` and `src/training/`.
Phase 2 rewrites these into `src/aispg/ais/`, `src/aispg/pg/` and
`src/aispg/training/` as single-agent code.

They live here rather than under `src/` for one concrete reason: the editable
install puts `src/` on `sys.path`, so while these directories sat there they
were importable as bare top-level names (`import training`, and so on).
Phase 2 creates `aispg.training`, `aispg.ais` and `aispg.pg` by porting exactly
this code, and a stray `from training import Trainer` would then silently bind
the old multi-agent module instead of failing.
Moving them off `sys.path` makes that mistake fail loudly.

This is porting reference, not maintained code.
Much of it is multi-agent and its imports reference the old layout, so it is not
expected to run.
It is also outside the ruff lint scope on purpose.
The working version at the time of the move is recoverable at tag
`pre-aispg-reorg`.
