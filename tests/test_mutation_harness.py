"""The mutation harness must not leave a mutant running after removing it.

Python reuses a cached .pyc when the source file's modification time (in whole
seconds) and size match what the .pyc recorded. A mutant with the same length
as the original, written within the same second as its backup, satisfies both:
after the source is restored, the cached mutant bytecode is still used.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mutation_test", ROOT / "scripts" / "mutation_test.py")
mt = importlib.util.module_from_spec(spec)
sys.modules["mutation_test"] = mt
spec.loader.exec_module(mt)


def _value(pkg: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    return subprocess.run([sys.executable, "-c", "import mod; print(mod.X)"], cwd=pkg,
                          capture_output=True, text=True, env=env).stdout.strip()


def _same_second_same_length_mutation(tmp_path: Path):
    """Reproduce the harness sequence with identical mtime (seconds) and size."""
    src, bak = tmp_path / "mod.py", tmp_path / "mod.bak"
    src.write_text("X = 1\n")
    t = 1_700_000_000
    os.utime(src, (t, t))
    assert _value(tmp_path) == "1"                    # compiles and caches the original
    bak.write_bytes(src.read_bytes()); os.utime(bak, (t + 50, t + 50))
    src.write_text("X = 2\n"); os.utime(src, (t + 50, t + 50))   # the mutant, same length
    assert _value(tmp_path) == "2"                    # caches the MUTANT bytecode
    return src, bak


def test_python_keeps_running_a_removed_mutant_without_the_fix(tmp_path):
    """Documents the mechanism: a plain move leaves the mutant alive."""
    src, bak = _same_second_same_length_mutation(tmp_path)
    os.replace(bak, src)                              # what the harness used to do
    assert src.read_text() == "X = 1\n"
    assert _value(tmp_path) == "2", "the stale-bytecode mechanism no longer exists"


def test_restore_file_removes_the_mutant_for_real(tmp_path):
    src, bak = _same_second_same_length_mutation(tmp_path)
    mt.restore_file(bak, src)
    assert src.read_text() == "X = 1\n" and not bak.exists()
    assert _value(tmp_path) == "1"


def test_suite_runs_write_no_bytecode_and_every_restore_goes_through_restore_file():
    import inspect
    assert '"PYTHONDONTWRITEBYTECODE": "1"' in inspect.getsource(mt.run_suite)
    body = inspect.getsource(mt.main) + inspect.getsource(mt.restore_stray_backups)
    assert body.count("restore_file(") == 2 and "shutil.move(" not in body
