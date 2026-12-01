#!/usr/bin/env python3
"""Base L2 cost estimate for EntropyAMM v2 (MATH_SPEC section 13.4). Writes results/l2_costs.json.

Measured inputs (nothing typed by hand):
  * L2 execution gas: Foundry benchmarks (v2 fixtures, real UltraHonk proof, distinct traders).
  * L1 data fee: Base mainnet GasPriceOracle (OP Stack predeploy 0x42..0F) getL1Fee on the real calldata of each
    transaction, built with `cast calldata` from the v2 fixtures; an envelope allowance is added (see ENVELOPE).
  * Base mainnet L2 gas price (eth_gasPrice) and ETH/USD from the Chainlink feed on Base mainnet (description()
    checked to read "ETH / USD").
Scenarios: the measured gas price, and the 0.01 / 0.1 gwei band requested.
Not measured: the real VRF coordinator's request cost (the benchmark uses a mock coordinator) and VRF premium on Base
mainnet; the VRF line uses the Base Sepolia documented overhead (128,500 gas, native) and premium (60%) as a proxy.

Run from contracts/: python3 script/l2_costs.py
"""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
RPC = "https://mainnet.base.org"
ORACLE = "0x420000000000000000000000000000000000000F"
ETH_USD = "0x71041dddad3595F9CEd3DcCFBe3D1F4b0a16Bb70"
ENVELOPE = 110  # bytes of RLP envelope + signature added to calldata for the L1 fee (EIP-1559 tx, approximate)
VRF_OVERHEAD, VRF_PREMIUM = 128_500, 0.60  # Base Sepolia docs (proxy for mainnet)


def sh(cmd, cwd=HERE):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (cmd, r.stderr[-800:])
    return re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


def forge_gas():
    out = sh(["forge", "test", "--match-test", "test_gas", "-vv"])
    g = lambda pat: int(re.search(pat, out).group(1))
    settle = dict(zip((1, 8, 32, 64), map(int, re.findall(r"settleBatch gas, real proof, 4 overrides, swaps = \d+ (\d+)", out))))
    rep = sh(["forge", "test", "--gas-report", "--match-path", "test/EntropyAMM.t.sol"])
    claim = int(re.search(r"\|\s*claim\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)", rep).group(1))  # median
    vrf_cb = sh(["forge", "test", "--match-test", "test_fulfilmentReachesPool", "-vv"])
    return dict(settle=settle,
                submit_swap=g(r"submitSwap gas \(warm batch\) (\d+)"),
                submit_override=g(r"submitEncryptedOverride gas \(9 fields, on-curve check, 1 hash slot, bond\) (\d+)"),
                commit_noise=g(r"commitNoiseShare gas \(first member\) (\d+)"),
                close_batch=g(r"closeBatch gas incl\. adapter request \(mock coordinator\) (\d+)"),
                claim=claim,
                vrf_callback=int(re.search(r"VRF callback gas \(adapter \+ pool\.fulfillRandomness\) (\d+)", vrf_cb).group(1)))


def calldata():
    m = json.loads((HERE / "test/fixtures/cover_traffic/meta.json").read_text())
    proof = "0x" + (HERE / "test/fixtures/cover_traffic/proof").read_bytes().hex()
    ov = "[" + ",".join(str(int(x, 16)) for x in m["overrides"]) + "]"
    settle = sh(["cast", "calldata", "settleBatch(uint256,uint16,bytes32,uint256[36],bytes)", str(m["batch_id"]),
                 str(m["effective_fee"]), m["state_out"], ov, proof]).strip()
    ct = "[" + ",".join(str(int(x, 16)) for x in m["overrides"][:9]) + "]"
    return dict(
        settle=settle,
        submit_swap=sh(["cast", "calldata", "submitSwap(bool,uint256,uint256)", "true", "1000000000000000000", "0"]).strip(),
        submit_override=sh(["cast", "calldata", "submitEncryptedOverride(uint256[9])", ct]).strip(),
        commit_noise=sh(["cast", "calldata", "commitNoiseShare(uint256,uint256,bytes32)", "1", "1",
                         m["noise_commit_a"]]).strip(),
        close_batch=sh(["cast", "calldata", "closeBatch(uint256)", "1"]).strip(),
        claim=sh(["cast", "calldata", "claim()"]).strip(),
    )


def l1_fee_wei(data_hex):
    padded = data_hex + "ff" * ENVELOPE  # non-zero envelope bytes: conservative
    out = sh(["cast", "call", ORACLE, "getL1Fee(bytes)(uint256)", padded, "--rpc-url", RPC])
    return int(out.split()[0])


def main():
    gas = forge_gas()
    cds = calldata()
    l1 = {k: l1_fee_wei(v) for k, v in cds.items()}
    assert sh(["cast", "call", ETH_USD, "description()(string)", "--rpc-url", RPC]).strip() == '"ETH / USD"'
    rd = sh(["cast", "call", ETH_USD, "latestRoundData()(uint80,int256,uint256,uint256,uint80)", "--rpc-url", RPC])
    eth_usd = int(rd.strip().splitlines()[1].split()[0]) / 1e8  # one value per line: answer is line 2 (8 decimals)
    gp_now = int(sh(["cast", "gas-price", "--rpc-url", RPC]).strip())
    chain = int(sh(["cast", "chain-id", "--rpc-url", RPC]).strip())
    assert chain == 8453

    def usd(l2_gas, l1_wei, gwei):
        return (l2_gas * gwei * 1e9 + l1_wei) / 1e18 * eth_usd

    vrf_gas = (gas["vrf_callback"] + VRF_OVERHEAD) * (1 + VRF_PREMIUM)
    scen = {"measured": gp_now / 1e9, "0.01 gwei": 0.01, "0.1 gwei": 0.1}
    table = {}
    for name, gwei in scen.items():
        row = {}
        for n in (1, 8, 32, 64):
            batch_l2 = gas["settle"][n] + gas["close_batch"] + 2 * gas["commit_noise"] + vrf_gas
            batch_l1 = l1["settle"] + l1["close_batch"] + 2 * l1["commit_noise"]
            batch = usd(batch_l2, batch_l1, gwei)
            per_swap_own = usd(gas["submit_swap"] + gas["claim"], l1["submit_swap"] + l1["claim"], gwei)
            row[n] = dict(batch_usd=batch, per_swap_usd=batch / n + per_swap_own)
        row["override_usd"] = usd(gas["submit_override"], l1["submit_override"], gwei)
        table[name] = dict(gwei=gwei, **{str(k): v for k, v in row.items()})
    res = dict(gas=gas, calldata_bytes={k: (len(v) - 2) // 2 for k, v in cds.items()}, l1_fee_wei=l1,
               eth_usd=eth_usd, base_gas_price_gwei_measured=gp_now / 1e9, vrf_gas_proxy=vrf_gas,
               envelope_bytes=ENVELOPE, scenarios=table)
    (ROOT / "results" / "l2_costs.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"ETH/USD {eth_usd:,.2f} (Chainlink, Base mainnet); Base gas price now {gp_now / 1e9:.4f} gwei")
    print(f"settle calldata {res['calldata_bytes']['settle']} B, L1 fee {l1['settle'] / 1e9:,.1f} gwei-units "
          f"(= {l1['settle'] / 1e18 * eth_usd:.5f} USD)")
    for name, r in table.items():
        print(f"[{name}: {r['gwei']:.4f} gwei] " + "  ".join(
            f"batch{n}: ${r[str(n)]['batch_usd']:.4f} (${r[str(n)]['per_swap_usd']:.5f}/swap)" for n in (1, 8, 32, 64))
            + f"  override ${r['override_usd']:.5f}")


if __name__ == "__main__":
    main()
