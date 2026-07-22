"""The package skeleton exists and the JAX memory guard is set on import."""

import importlib
import os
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
    """Run in a subprocess so a leaked env var cannot make this pass falsely.

    The subprocess is given an explicit environment with the variable
    stripped: an earlier in-process test (test_package_imports) may already
    have imported aispg and set it via os.environ.setdefault, and
    subprocess.run inherits the parent's environment by default. Without
    stripping it here, that in-process leak would make the subprocess's own
    "not in os.environ" sanity check fail regardless of test order.
    """
    code = (
        "import os; assert 'XLA_PYTHON_CLIENT_PREALLOCATE' not in os.environ; "
        "import aispg; "
        "print(os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'])"
    )
    clean_env = {
        k: v for k, v in os.environ.items() if k != "XLA_PYTHON_CLIENT_PREALLOCATE"
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=clean_env,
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
