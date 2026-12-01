"""Runs the zk/ Noir helper programs so off-circuit values use exactly the circuit's Poseidon2 / Grumpkin code."""
import os
import re
import subprocess
from pathlib import Path

ZK = Path(__file__).resolve().parents[1] / "zk"
ENV = dict(os.environ, PATH=f"{Path.home()}/.nargo/bin:{Path.home()}/.bb:{os.environ['PATH']}")


def toml_value(v):
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(f'"{hex(x)}"' for x in v) + "]"
    return f'"{hex(v)}"'


def run(pkg: str, inputs: dict, expect_fail: str | None = None):
    (ZK / pkg / "Prover.toml").write_text("".join(f"{k} = {toml_value(v)}\n" for k, v in inputs.items()))
    r = subprocess.run(["nargo", "execute", "--package", pkg], cwd=ZK, env=ENV, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if expect_fail is not None:
        assert r.returncode != 0 and expect_fail in out, f"{pkg} should fail with {expect_fail!r}:\n{out[-800:]}"
        return None
    assert r.returncode == 0, out[-1500:]
    m = re.search(r"Circuit output: (.*)", out)
    if not m:
        return []
    return [int(t, 16) if t.startswith("0x") else int(t) for t in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]


def compile_workspace():
    subprocess.run(["nargo", "compile", "--workspace"], cwd=ZK, env=ENV, check=True, capture_output=True)
