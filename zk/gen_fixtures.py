#!/usr/bin/env python3
"""Regenerate EntropyAMM Phase 5 ZK fixtures (docs/MATH_SPEC.md section 12) and the Solidity verifier.

Requires nargo 1.0.0 and bb 6.0.0 on PATH (~/.nargo/bin, ~/.bb). All curve and hash work runs in the Noir
helper programs (key_helper, msg_helper, fee_helper), so fixtures use exactly the circuit's Poseidon2/Grumpkin.
Python only computes the Schnorr scalar s = k - e*sk mod the Grumpkin group order.

TEST-ONLY keys are derived from public labels (sha256, first 248 bits): they protect nothing.
Proofs are zero-knowledge (blinded): bytes differ per run; any run yields valid fixtures.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE.parent / "contracts" / "test" / "fixtures"
ENV = dict(os.environ, PATH=f"{Path.home()}/.nargo/bin:{Path.home()}/.bb:{os.environ['PATH']}")
FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617  # BN254 r = Grumpkin base field
ORDER = 21888242871839275222246405745257275088696311157297823662689037894645226208583  # Grumpkin group order
MIN_FEE, MAX_FEE, SIGMA = 1, 200, 14
FEE_OVERRIDE, KEY_ROTATE = 1, 2
MAX_OVERRIDES, CT_LEN = 4, 9


def h32(x: int) -> str:
    return f"0x{x:064x}"


def derive(label: str) -> int:
    return int(hashlib.sha256(label.encode()).hexdigest()[:62], 16)


def toml_value(v):
    if isinstance(v, list):
        return "[" + ", ".join(f'"{hex(x)}"' for x in v) + "]"
    return f'"{hex(v)}"'


def run(pkg: str, inputs: dict, expect_fail: str | None = None):
    (HERE / pkg / "Prover.toml").write_text("".join(f"{k} = {toml_value(v)}\n" for k, v in inputs.items()))
    r = subprocess.run(["nargo", "execute", "--package", pkg], cwd=HERE, env=ENV, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if expect_fail is not None:
        assert r.returncode != 0 and expect_fail in out, f"{pkg} should have failed with {expect_fail!r}:\n{out[-800:]}"
        return None
    assert r.returncode == 0, out[-1500:]
    m = re.search(r"Circuit output: (.*)", out)
    return [int(t, 16) if t.startswith("0x") else int(t) for t in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))] if m else []


def pubkey(sk, salt=0):
    x, y, ks = run("key_helper", dict(sk=sk, salt=salt))
    return (x, y), ks


def make_msg(signer_sk, coord_pk, msg_type, fee, new_pk, batch_id, label):
    eph_sk = derive(label + " ephemeral")
    for ctr in range(64):
        k = derive(f"{label} nonce {ctr}")
        o = run("msg_helper", dict(k=k, eph_sk=eph_sk, coord_pk_x=coord_pk[0], coord_pk_y=coord_pk[1], msg_type=msg_type,
                                   new_fee=fee, new_pk_x=new_pk[0], new_pk_y=new_pk[1], msg_batch_id=batch_id))
        e, eph_x, eph_y, ks = o[0], o[1], o[2], o[3:10]
        s = (k - e * signer_sk) % ORDER
        if s < FIELD:  # s must be a field element to travel in a ciphertext slot (fails w.p. ~2^-127)
            break
    m = [msg_type, fee, new_pk[0], new_pk[1], batch_id, e, s]
    return [eph_x, eph_y] + [(m[j] + ks[j]) % FIELD for j in range(7)]


def cover_traffic(label):
    (ex, ey), _ = pubkey(derive(label + " ephemeral"))  # valid curve point, random payload
    return [ex, ey] + [derive(f"{label} c{j}") % FIELD for j in range(7)]


def pad(cts):
    flat = [x for ct in cts for x in ct]
    return flat + [0] * (MAX_OVERRIDES * CT_LEN - len(flat))


def prove(name, coord_sk, coord_pk, pk_in, salt_in, ks_in, quote, cts, vrf, batch_id, expect_base, lies=()):
    ov = pad(cts)
    ks_out, eff, base, ax, ay, salt_out = run("fee_helper", dict(
        coord_sk=coord_sk, pk_in_x=pk_in[0], pk_in_y=pk_in[1], public_quote=quote, overrides=ov, vrf_word=vrf,
        batch_id=batch_id, min_fee=MIN_FEE, max_fee=MAX_FEE, sigma_max=SIGMA))
    assert base == expect_base, f"{name}: base {base} != expected {expect_base}"
    inputs = dict(coord_sk=coord_sk, pk_in_x=pk_in[0], pk_in_y=pk_in[1], salt_in=salt_in, coord_pk_x=coord_pk[0],
                  coord_pk_y=coord_pk[1], key_state_in=ks_in, key_state_out=ks_out, public_quote=quote, overrides=ov,
                  vrf_word=vrf, batch_id=batch_id, effective_fee=eff, min_fee=MIN_FEE, max_fee=MAX_FEE,
                  sigma_max=SIGMA)
    # dishonest coordinator attempts must be UNSATISFIABLE (no witness, so no proof)
    for changes, err in lies:
        run("batch_fee", dict(inputs, **changes), expect_fail=err)
    run("batch_fee", inputs)
    out = HERE / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    subprocess.run(["bb", "prove", "-b", "target/batch_fee.json", "-w", "target/batch_fee.gz", "-o", str(out),
                    "--write_vk", "-t", "evm"], cwd=HERE, env=ENV, check=True, capture_output=True)
    cold_ms = (time.perf_counter() - t) * 1000
    subprocess.run(["bb", "verify", "-k", str(out / "vk"), "-p", str(out / "proof"), "-i", str(out / "public_inputs"),
                    "-t", "evm"], cwd=HERE, env=ENV, check=True, capture_output=True)
    dst = FIX / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "proof", dst / "proof")
    shutil.copy(out / "public_inputs", dst / "public_inputs")
    meta = dict(coord_pk_x=h32(coord_pk[0]), coord_pk_y=h32(coord_pk[1]), state_in=h32(ks_in), state_out=h32(ks_out),
                public_quote=quote, overrides=[h32(x) for x in ov], n_overrides=len(cts), vrf_word=h32(vrf),
                batch_id=batch_id, effective_fee=eff, expected_base_fee=base)
    (dst / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{name}: base {base} -> effective {eff}; proof {(out / 'proof').stat().st_size} B, "
          f"first prove {cold_ms:.0f} ms, verified natively; {len(lies)} dishonest variant(s) unsatisfiable")
    return dict(ks_out=ks_out, salt_out=salt_out, active=(ax, ay))


def main():
    subprocess.run(["nargo", "compile", "--workspace"], cwd=HERE, env=ENV, check=True, capture_output=True)
    coord_sk = derive("entropy-amm fixture: coordinator")
    coord_pk, _ = pubkey(coord_sk)
    sk1, sk2, rival = (derive(f"entropy-amm fixture: {w}") for w in ("fee setter key 1", "fee setter key 2", "rival"))
    pk1, ks_reg = pubkey(sk1, 0)  # registration commitment: poseidon2(pk1, salt 0)
    pk2, _ = pubkey(sk2)
    vrf1, vrf2 = derive("entropy-amm fixture: vrf batch 1"), derive("entropy-amm fixture: vrf batch 2")
    common = dict(coord_sk=coord_sk, coord_pk=coord_pk, pk_in=pk1, salt_in=0, ks_in=ks_reg, quote=50, vrf=vrf1,
                  batch_id=1)
    z = (0, 0)

    # 1. honest override: quote 50, valid override to 15 -> base 15; a coordinator claiming base 50 cannot prove
    honest = [make_msg(sk1, coord_pk, FEE_OVERRIDE, 15, z, 1, "honest fee 15")]
    eff50 = run("fee_helper", dict(coord_sk=coord_sk, pk_in_x=pk1[0], pk_in_y=pk1[1], public_quote=50, overrides=pad([]),
                                   vrf_word=vrf1, batch_id=1, min_fee=MIN_FEE, max_fee=MAX_FEE, sigma_max=SIGMA))[1]
    prove("honest_override", cts=honest, expect_base=15, lies=[(dict(effective_fee=eff50), "effective fee")], **common)

    # 2. cover traffic: rival garbage, valid override, override signed by a rival key, stale-batch override -> 15
    cover = [cover_traffic("rival garbage"), make_msg(sk1, coord_pk, FEE_OVERRIDE, 15, z, 1, "cover fee 15"),
             make_msg(rival, coord_pk, FEE_OVERRIDE, 99, z, 1, "rival forged 99"),
             make_msg(sk1, coord_pk, FEE_OVERRIDE, 120, z, 2, "stale batch 120")]
    prove("cover_traffic", cts=cover, expect_base=15, **common)

    # 3. MACI rotation: rotate pk1 -> pk2, override 15 with pk2, then an old-key override to 90 is ignored -> 15
    rot = [make_msg(sk1, coord_pk, KEY_ROTATE, 0, pk2, 1, "rotate to key 2"),
           make_msg(sk2, coord_pk, FEE_OVERRIDE, 15, z, 1, "new key fee 15"),
           make_msg(sk1, coord_pk, FEE_OVERRIDE, 90, z, 1, "old key fee 90")]
    r = prove("key_rotation", cts=rot, expect_base=15, **common)
    assert r["active"] == pk2

    # 4. rotation persists into batch 2: new-key override 25, then old-key override 70 (ignored) -> 25.
    #    A coordinator pretending the old key is still active cannot open the key-state commitment.
    nxt = [make_msg(sk2, coord_pk, FEE_OVERRIDE, 25, z, 2, "batch 2 new key fee 25"),
           make_msg(sk1, coord_pk, FEE_OVERRIDE, 70, z, 2, "batch 2 old key fee 70")]
    prove("key_rotation_next_batch", coord_sk=coord_sk, coord_pk=coord_pk, pk_in=pk2, salt_in=r["salt_out"],
          ks_in=r["ks_out"], quote=50, cts=nxt, vrf=vrf2, batch_id=2, expect_base=25,
          lies=[(dict(pk_in_x=pk1[0], pk_in_y=pk1[1]), "key state in")])

    vk = [(HERE / "out" / n / "vk").read_bytes() for n in ("honest_override", "cover_traffic", "key_rotation")]
    assert vk[0] == vk[1] == vk[2], "vk must be circuit-only"
    subprocess.run(["bb", "write_solidity_verifier", "-k", "out/honest_override/vk", "-o",
                    "../contracts/src/verifiers/HonkVerifier.sol", "-t", "evm"], cwd=HERE, env=ENV, check=True,
                   capture_output=True)
    (FIX / "registration.json").write_text(json.dumps(dict(
        coord_pk_x=h32(coord_pk[0]), coord_pk_y=h32(coord_pk[1]), fee_setter_pk_x=h32(pk1[0]),
        fee_setter_pk_y=h32(pk1[1]), state_registered=h32(ks_reg)), indent=1) + "\n")
    for old in ("valid", "wrong_secret"):
        shutil.rmtree(FIX / old, ignore_errors=True)
    print("vk identical across scenarios; HonkVerifier.sol regenerated; fixtures in", FIX)


if __name__ == "__main__":
    sys.exit(main())
