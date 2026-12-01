#!/usr/bin/env python3
"""Re-measure every implementation number the paper cites and write results/implementation_metrics.json.

Runs the real tools (no hardcoded numbers): pytest, nargo test, bb gates, forge test (counts + gas benchmarks),
forge build --sizes, warm bb prove timing, and a gate-scaling sweep over MAX_OVERRIDES (temporarily edits
zk/fee_lib/src/lib.nr and always restores it).

Run from the repo root: .venv/bin/python paper/collect_impl_metrics.py
Needs: nargo 1.0.0 + bb 6.0.0 (~/.nargo/bin, ~/.bb), forge, and zk/gen_fixtures.py run at least once (for the
witness and vk used by the timing step; without them timing is recorded as null).
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZK, CONTRACTS = ROOT / "zk", ROOT / "contracts"
ENV = dict(os.environ, PATH=f"{Path.home()}/.nargo/bin:{Path.home()}/.bb:{os.environ['PATH']}")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def sh(cmd, cwd, check=True):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, shell=isinstance(cmd, str))
    out = ANSI.sub("", r.stdout + r.stderr)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd} failed:\n{out[-2000:]}")
    return out


def gates():
    sh(["nargo", "compile", "--workspace"], ZK)
    out = sh(["bb", "gates", "-b", "target/batch_fee.json"], ZK)
    acir = int(re.search(r'"acir_opcodes":\s*(\d+)', out).group(1))
    size = int(re.search(r'"circuit_size":\s*(\d+)', out).group(1))
    return acir, size


def gate_scaling():
    lib = ZK / "fee_lib" / "src" / "lib.nr"
    backup = lib.read_text()
    out = {}
    try:
        for n in (1, 2, 4, 8, 16):
            lib.write_text(re.sub(r"pub global MAX_OVERRIDES: u32 = \d+;", f"pub global MAX_OVERRIDES: u32 = {n};", backup))
            out[n] = gates()[1]
    finally:
        lib.write_text(backup)
        sh(["nargo", "compile", "--workspace"], ZK)
    return out


def warm_prove_ms(runs=5):
    w, vk = ZK / "target" / "batch_fee.gz", ZK / "out" / "honest_override" / "vk"
    if not (w.exists() and vk.exists()):
        return None
    (ZK / "out" / "timing").mkdir(parents=True, exist_ok=True)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        sh(["bb", "prove", "-b", "target/batch_fee.json", "-w", "target/batch_fee.gz", "-k", str(vk), "-o", "out/timing",
            "-t", "evm"], ZK)
        ts.append((time.perf_counter() - t) * 1000)
    return dict(min=min(ts), max=max(ts), median=statistics.median(ts), runs=runs)


def forge_logs():
    out = sh(["forge", "test", "--match-test", "test_gas", "-vv"], CONTRACTS)
    def grab(pattern, cast=int):
        return [cast(m) for m in re.findall(pattern, out)]
    settle_real = dict(zip((1, 8, 32, 64), grab(r"settleBatch gas, real proof, 4 overrides, swaps = \d+ (\d+)")))
    settle_mock = dict(zip((1, 8, 32, 64), grab(r"settleBatch gas \(distinct traders\), swaps = \d+ (\d+)")))
    return dict(
        verify_batch=grab(r"verifyBatch gas \(\d+ public inputs\) (\d+)")[0],
        settle_real=settle_real,
        settle_mock=settle_mock,
        submit_override=grab(r"submitEncryptedOverride gas \(9 fields, on-curve check, 1 hash slot(?:, bond)?\) (\d+)")[0],
        submit_swap=grab(r"submitSwap gas \(warm batch\) (\d+)")[0],
    )


def forge_counts():
    out = sh(["forge", "test"], CONTRACTS)
    suites = {}
    for m in re.finditer(r"Ran (\d+) tests? for test/[^:]+:(\w+)", out):
        suites[m.group(2)] = int(m.group(1))
    total = re.search(r"(\d+) tests passed, (\d+) failed", out)
    inv = re.findall(r"invariant_\w+\(\) \(runs: (\d+), calls: (\d+), reverts: (\d+)\)", out)
    fuzz_runs = sorted({int(r) for r in re.findall(r"testFuzz_\w+\([^)]*\) \(runs: (\d+)", out)})
    return dict(passed=int(total.group(1)), failed=int(total.group(2)), suites=suites,
                invariant_runs=int(inv[0][0]), invariant_calls=int(inv[0][1]),
                invariant_reverts=sum(int(x[2]) for x in inv), fuzz_runs=fuzz_runs)


def sizes():
    out = sh(["forge", "build", "--sizes"], CONTRACTS)
    res = {}
    for name in ("HonkVerifier", "EntropyAMM", "ZKBatchVerifier"):
        m = re.search(rf"\|\s*{name}\s*\|\s*([\d,]+)", out)
        res[name] = int(m.group(1).replace(",", ""))
    return res


def main():
    noir_out = sh(["nargo", "test", "--workspace"], ZK)
    noir = sum(int(x) for x in re.findall(r"(\d+) tests? passed", noir_out))
    py_out = sh([str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", "sim/tests", "-q"], ROOT)
    py = int(re.search(r"(\d+) passed", py_out).group(1))
    acir, size = gates()
    proof = (CONTRACTS / "test" / "fixtures" / "honest_override" / "proof").read_bytes()
    leak_n = int(re.search(r"uint256 N = (\d+);", (CONTRACTS / "test" / "EntropyAMM.t.sol").read_text()).group(1))
    m = dict(
        tests=dict(python=py, noir=noir, foundry=forge_counts()),
        circuit=dict(acir_opcodes=acir, gates=size, proof_bytes=len(proof),
                     public_inputs=int(re.search(r"NUM_PUBLIC_INPUTS = (\d+)", (CONTRACTS / "src" / "ZKBatchVerifier.sol").read_text()).group(1)),
                     max_overrides=4, gate_scaling=gate_scaling(), warm_prove_ms=warm_prove_ms()),
        gas=forge_logs(),
        runtime_bytes=sizes(),
        proof_calldata_gas=sum(4 if b == 0 else 16 for b in proof),
        public_vrf_leak_trials=leak_n,
        tool_versions=dict(nargo=sh(["nargo", "--version"], ZK).splitlines()[0],
                           bb=sh(["bb", "--version"], ZK).strip().splitlines()[-1],
                           forge=sh(["forge", "--version"], CONTRACTS).splitlines()[0]),
    )
    (ROOT / "results" / "implementation_metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
