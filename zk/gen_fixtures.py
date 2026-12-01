#!/usr/bin/env python3
"""Regenerate EntropyAMM v2 ZK fixtures (2-of-3 threshold coordinator, MATH_SPEC section 13) and the verifier.

Requires nargo 1.0.0 and bb 6.0.0. Committee keys come from the joint-Feldman DKG in mpc/dkg.py; partial decryptions
and DLEQ proofs from mpc/threshold.py; all hashing and curve work runs in the Noir helpers. Python computes only
scalars modulo the Grumpkin order (Schnorr and DLEQ responses).

TEST-ONLY keys and noise shares are derived from public labels: they protect nothing.
Proofs are zero-knowledge (blinded): bytes differ per run; any run yields valid fixtures.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mpc.dkg import run_dkg  # noqa: E402
from mpc.grumpkin import FIELD, ORDER, SUBSETS  # noqa: E402
from mpc.noir import ENV, compile_workspace, run  # noqa: E402
from mpc.threshold import noise_share, share_proofs_for_slot  # noqa: E402

FIX = HERE.parent / "contracts" / "test" / "fixtures"
MIN_FEE, MAX_FEE, SIGMA = 1, 200, 14
FEE_OVERRIDE, KEY_ROTATE = 1, 2
MAX_OVERRIDES, CT_LEN = 4, 9
LABEL = "entropy-amm v2 fixture"


def h32(x: int) -> str:
    return f"0x{x:064x}"


def derive(label: str) -> int:
    return int(hashlib.sha256(label.encode()).hexdigest()[:62], 16)


def pubkey(sk, salt=0):
    x, y, ks = run("key_helper", dict(sk=sk, salt=salt))
    return (x, y), ks


def make_msg(signer_sk, joint_pk, msg_type, fee, new_pk, batch_id, label):
    eph_sk = derive(label + " ephemeral")
    for ctr in range(64):
        k = derive(f"{label} nonce {ctr}")
        o = run("msg_helper", dict(k=k, eph_sk=eph_sk, coord_pk_x=joint_pk[0], coord_pk_y=joint_pk[1],
                                   msg_type=msg_type, new_fee=fee, new_pk_x=new_pk[0], new_pk_y=new_pk[1],
                                   msg_batch_id=batch_id))
        e, eph_x, eph_y, ks = o[0], o[1], o[2], o[3:10]
        s = (k - e * signer_sk) % ORDER
        if s < FIELD:
            break
    m = [msg_type, fee, new_pk[0], new_pk[1], batch_id, e, s]
    return [eph_x, eph_y] + [(m[j] + ks[j]) % FIELD for j in range(7)]


def cover_traffic(label):
    (ex, ey), _ = pubkey(derive(label + " ephemeral"))
    return [ex, ey] + [derive(f"{label} c{j}") % FIELD for j in range(7)]


def pad(cts):
    flat = [x for ct in cts for x in ct]
    return flat + [0] * (MAX_OVERRIDES * CT_LEN - len(flat))


def prove(name, committee, subset, pk_in, salt_in, ks_in, quote, cts, vrf, batch_id, expect_base, lies=()):
    ov = pad(cts)
    a, b = SUBSETS[subset]
    (r_a, c_a), (r_b, c_b) = noise_share(LABEL, a, batch_id), noise_share(LABEL, b, batch_id)
    sp = []
    for i in range(MAX_OVERRIDES):
        ct = ov[i * CT_LEN:(i + 1) * CT_LEN]
        sp += share_proofs_for_slot(committee, subset, (ct[0], ct[1]), f"{LABEL}/{name}/slot{i}")
    shares = [v for j in (1, 2, 3) for v in committee.pk_shares[j]]
    ks_out, eff, base, ax, ay, salt_out = run("fee_helper", dict(
        pk_in_x=pk_in[0], pk_in_y=pk_in[1], pk_shares=shares, subset=subset, r_a=r_a, r_b=r_b, public_quote=quote,
        overrides=ov, share_proofs=sp, vrf_word=vrf, batch_id=batch_id, min_fee=MIN_FEE, max_fee=MAX_FEE,
        sigma_max=SIGMA))
    assert base == expect_base, f"{name}: base {base} != expected {expect_base}"
    inputs = dict(pk_in_x=pk_in[0], pk_in_y=pk_in[1], salt_in=salt_in, r_a=r_a, r_b=r_b, share_proofs=sp,
                  joint_pk_x=committee.joint_pk[0], joint_pk_y=committee.joint_pk[1], pk_shares=shares,
                  subset=subset, noise_commit_a=c_a, noise_commit_b=c_b, key_state_in=ks_in, key_state_out=ks_out,
                  public_quote=quote, overrides=ov, vrf_word=vrf, batch_id=batch_id, effective_fee=eff,
                  min_fee=MIN_FEE, max_fee=MAX_FEE, sigma_max=SIGMA)
    for changes, err in lies:  # dishonest-prover attempts must be UNSATISFIABLE
        bad = dict(inputs)
        for k, v in changes.items():
            bad[k] = v(bad) if callable(v) else v
        run("batch_fee", bad, expect_fail=err)
    run("batch_fee", inputs)
    out = HERE / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    subprocess.run(["bb", "prove", "-b", "target/batch_fee.json", "-w", "target/batch_fee.gz", "-o", str(out),
                    "--write_vk", "-t", "evm"], cwd=HERE, env=ENV, check=True, capture_output=True)
    ms = (time.perf_counter() - t) * 1000
    subprocess.run(["bb", "verify", "-k", str(out / "vk"), "-p", str(out / "proof"), "-i", str(out / "public_inputs"),
                    "-t", "evm"], cwd=HERE, env=ENV, check=True, capture_output=True)
    dst = FIX / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "proof", dst / "proof")
    shutil.copy(out / "public_inputs", dst / "public_inputs")
    meta = dict(state_in=h32(ks_in), state_out=h32(ks_out), public_quote=quote, overrides=[h32(x) for x in ov],
                n_overrides=len(cts), vrf_word=h32(vrf), batch_id=batch_id, effective_fee=eff, expected_base_fee=base,
                subset=subset, noise_commit_a=h32(c_a), noise_commit_b=h32(c_b))
    (dst / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{name}: subset {SUBSETS[subset]}, base {base} -> effective {eff}; proof "
          f"{(out / 'proof').stat().st_size} B, first prove {ms:.0f} ms, verified natively; "
          f"{len(lies)} dishonest-prover variant(s) unsatisfiable")
    return dict(ks_out=ks_out, salt_out=salt_out, active=(ax, ay))


def main():
    compile_workspace()
    committee = run_dkg(LABEL)
    jp = committee.joint_pk
    sk1, sk2, rival = (derive(f"{LABEL}: {w}") for w in ("fee setter key 1", "fee setter key 2", "rival"))
    pk1, ks_reg = pubkey(sk1, 0)
    pk2, _ = pubkey(sk2)
    vrf1, vrf2 = derive(f"{LABEL}: vrf batch 1"), derive(f"{LABEL}: vrf batch 2")
    z = (0, 0)
    common = dict(committee=committee, subset=0, pk_in=pk1, salt_in=0, ks_in=ks_reg, quote=50, vrf=vrf1, batch_id=1)

    honest = [make_msg(sk1, jp, FEE_OVERRIDE, 15, z, 1, "honest fee 15")]
    lie_eff = run("fee_helper", dict(pk_in_x=pk1[0], pk_in_y=pk1[1],
                                     pk_shares=[v for j in (1, 2, 3) for v in committee.pk_shares[j]], subset=0,
                                     r_a=noise_share(LABEL, 1, 1)[0], r_b=noise_share(LABEL, 2, 1)[0], public_quote=50,
                                     overrides=pad([]), share_proofs=[0] * 32, vrf_word=vrf1, batch_id=1,
                                     min_fee=MIN_FEE, max_fee=MAX_FEE, sigma_max=SIGMA))[1]
    prove("honest_override", cts=honest, expect_base=15, lies=[
        # 1. settle at the quote, ignoring the valid override
        (dict(effective_fee=lie_eff), "effective fee"),
        # 2. a prover holding only member 1's noise share guesses member 2's
        (dict(r_b=derive("guessed r_2")), "noise commitment b"),
        # 3. a prover holding only member 1's key share fakes member 2's partial decryption with its own
        (dict(share_proofs=lambda d: d["share_proofs"][:4] + d["share_proofs"][:4] + d["share_proofs"][8:]),
         "partial decryption b"),
    ], **common)

    cover = [cover_traffic("rival garbage"), make_msg(sk1, jp, FEE_OVERRIDE, 15, z, 1, "cover fee 15"),
             make_msg(rival, jp, FEE_OVERRIDE, 99, z, 1, "rival forged 99"),
             make_msg(sk1, jp, FEE_OVERRIDE, 120, z, 2, "stale batch 120")]
    prove("cover_traffic", cts=cover, expect_base=15, **common)

    rot = [make_msg(sk1, jp, KEY_ROTATE, 0, pk2, 1, "rotate to key 2"),
           make_msg(sk2, jp, FEE_OVERRIDE, 15, z, 1, "new key fee 15"),
           make_msg(sk1, jp, FEE_OVERRIDE, 90, z, 1, "old key fee 90")]
    r = prove("key_rotation", cts=rot, expect_base=15, **common)
    assert r["active"] == pk2

    # batch 2 settled by members {2, 3}: member 1 offline. Old-key override ignored; pretending no rotation fails.
    nxt = [make_msg(sk2, jp, FEE_OVERRIDE, 25, z, 2, "batch 2 new key fee 25"),
           make_msg(sk1, jp, FEE_OVERRIDE, 70, z, 2, "batch 2 old key fee 70")]
    prove("key_rotation_next_batch", committee=committee, subset=2, pk_in=pk2, salt_in=r["salt_out"],
          ks_in=r["ks_out"], quote=50, cts=nxt, vrf=vrf2, batch_id=2, expect_base=25,
          lies=[(dict(pk_in_x=pk1[0], pk_in_y=pk1[1]), "key state in")])

    vks = [(HERE / "out" / n / "vk").read_bytes() for n in ("honest_override", "cover_traffic", "key_rotation_next_batch")]
    assert vks[0] == vks[1] == vks[2], "vk must be circuit-only"
    subprocess.run(["bb", "write_solidity_verifier", "-k", "out/honest_override/vk", "-o",
                    "../contracts/src/verifiers/HonkVerifier.sol", "-t", "evm"], cwd=HERE, env=ENV, check=True,
                   capture_output=True)
    (FIX / "registration.json").write_text(json.dumps(dict(
        joint_pk_x=h32(jp[0]), joint_pk_y=h32(jp[1]),
        pk_shares=[h32(v) for j in (1, 2, 3) for v in committee.pk_shares[j]],
        fee_setter_pk_x=h32(pk1[0]), fee_setter_pk_y=h32(pk1[1]), state_registered=h32(ks_reg)), indent=1) + "\n")
    print("vk identical across scenarios; HonkVerifier.sol regenerated; fixtures in", FIX)


if __name__ == "__main__":
    sys.exit(main())
