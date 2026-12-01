"""Threshold committee tests, including the single-compromised-member attacks (MATH_SPEC section 13)."""
import hashlib
import re

import numpy as np
import pytest

from mpc.dkg import ComplaintError, run_dkg
from mpc.grumpkin import FIELD, G, ORDER, SUBSETS, add, lagrange, limbs, mul, on_curve
from mpc.noir import ZK, compile_workspace, run
from mpc.threshold import combine, dleq_nonce, noise_share, partial_decrypt

SIGMA = 14


def h(label: str, bits: int = 248) -> int:
    return int(hashlib.sha256(label.encode()).hexdigest(), 16) >> (256 - bits)


@pytest.fixture(scope="module")
def committee():
    compile_workspace()
    return run_dkg("mpc-test")


# ------------------------------------------------------------------ arithmetic and DKG

def test_grumpkin_matches_noir():
    for sk in (1, 7, h("a"), h("b")):
        x, y, _ = run("key_helper", dict(sk=sk, salt=0))
        assert mul(sk) == (x, y)
    assert on_curve(G) and mul(ORDER) is None


def test_lagrange_constants_match_circuit():
    src = (ZK / "fee_lib" / "src" / "lib.nr").read_text()
    body = src[src.index("pub fn lagrange(subset: u32)"):src.index("pub fn pick_share")]
    found = [(int(lo, 16), int(hi, 16)) for lo, hi in re.findall(r"lo: (0x[0-9a-f]+), hi: (0x[0-9a-f]+)", body)]
    expect = [limbs(v) for s in range(3) for v in lagrange(s)]
    assert found == expect


def test_dkg_shares_reconstruct_joint_key(committee):
    c = committee
    for s, (a, b) in SUBSETS.items():
        la, lb = lagrange(s)
        assert add(mul(la, c.pk_shares[a]), mul(lb, c.pk_shares[b])) == c.joint_pk
        secret = (la * c.shares[a] + lb * c.shares[b]) % ORDER  # only for the test: never done in deployment
        assert mul(secret) == c.joint_pk
    for j, s in c.shares.items():
        assert mul(s) != c.joint_pk, "a single share is not the joint key"


def test_feldman_detects_cheating_dealer():
    with pytest.raises(ComplaintError):
        run_dkg("mpc-test-cheat", tamper_dealer=1)


def test_dleq_partial_decryption_combines_to_joint_ecdh(committee):
    eph_sk = h("eph-dleq")
    eph = mul(eph_sk)
    joint_ecdh = mul(eph_sk, committee.joint_pk)
    for s, (a, b) in SUBSETS.items():
        da, _, _ = partial_decrypt(a, committee.shares[a], eph, f"t{s}")
        db, _, _ = partial_decrypt(b, committee.shares[b], eph, f"t{s}")
        assert combine(s, da, db) == joint_ecdh


def test_dleq_nonce_bound_to_key_and_transcript(committee):
    """Audit item (v2.0.2): nonces depend on sk and the statement, so label reuse across ciphertexts is safe."""
    sk = committee.shares[1]
    e1, e2 = mul(h("eph-n1")), mul(h("eph-n2"))
    k = dleq_nonce(sk, 1, e1, "same label", 0)
    assert k == dleq_nonce(sk, 1, e1, "same label", 0), "deterministic"
    assert k != dleq_nonce(sk, 1, e2, "same label", 0), "same label, different ciphertext -> different nonce"
    assert k != dleq_nonce(committee.shares[2], 1, e1, "same label", 0), "bound to the secret share"
    assert k != dleq_nonce(sk, 2, e1, "same label", 0), "bound to the member index"
    assert 0 < k < min(FIELD, ORDER)


# ------------------------------------------------------------------ attack 1: one member cannot decrypt

def _encrypt(committee, i):
    """Encrypt an arbitrary 7-field plaintext to the joint key (signature fields irrelevant here)."""
    eph_sk = h(f"attack eph {i}")
    m = [1, 15 + i, 0, 0, 1, h(f"e{i}") % FIELD, h(f"s{i}") % FIELD]
    out = run("msg_helper", dict(k=h(f"k{i}"), eph_sk=eph_sk, coord_pk_x=committee.joint_pk[0],
                                 coord_pk_y=committee.joint_pk[1], msg_type=m[0], new_fee=m[1], new_pk_x=0,
                                 new_pk_y=0, msg_batch_id=1))
    eph, ks = (out[1], out[2]), out[3:10]
    return eph, [(m[j] + ks[j]) % FIELD for j in range(7)], m


def _decrypts(shared, payload, plaintext) -> bool:
    if shared is None:
        return False
    return run("ks_helper", dict(shared_x=shared[0], shared_y=shared[1], payload=payload)) == plaintext


def test_single_member_cannot_decrypt(committee):
    """Member 1 alone (sk_1) tries every strategy available to it; two members always succeed (control)."""
    n, single_hits, pair_hits = 12, 0, 0
    sk1 = committee.shares[1]
    for i in range(n):
        eph, payload, m = _encrypt(committee, i)
        candidates = [mul(sk1, eph)] + [mul(lagrange(s)[0] * sk1 % ORDER, eph) for s in (0, 1)]
        single_hits += sum(_decrypts(c, payload, m) for c in candidates)
        d1, d2 = mul(sk1, eph), mul(committee.shares[2], eph)
        pair_hits += _decrypts(combine(0, d1, d2), payload, m)
    print(f"\nsingle member decryptions: {single_hits}/{3 * n}; two-member control: {pair_hits}/{n}")
    assert single_hits == 0
    assert pair_hits == n


# ------------------------------------------------------------------ attack 2: one member cannot recover the base fee

def _etas(vrf, batch, ra, rb):
    out = []
    for k in range(0, len(vrf), 64):
        out += run("eta_batch_helper", dict(vrf=vrf[k:k + 64], batch=batch[k:k + 64], ra=ra[k:k + 64],
                                            rb=rb[k:k + 64], sigma=SIGMA))
    return np.array(out)


def test_single_member_cannot_recover_base_fee():
    """Member 1 knows r_1, the public VRF word, batch id and effective fee; r_2 is secret. Its best guess of the
    base fee succeeds at the chance rate 1/(2 sigma + 1). Knowing both shares (control) recovers 100%."""
    n = 2048
    rng = np.random.default_rng(13)
    vrf = [h(f"vrf{i}") for i in range(n)]
    batch = [1 + i for i in range(n)]
    r1 = [h(f"r1-{i}") for i in range(n)]
    r2 = [h(f"r2-{i}") for i in range(n)]
    r2_guess = [h(f"guess-{i}") for i in range(n)]
    base = rng.integers(30, 151, n)  # interior: no clipping at [1, 200] with sigma 14
    eta_true = _etas(vrf, batch, r1, r2) - SIGMA
    eff = base + eta_true
    eta_guess = _etas(vrf, batch, r1, r2_guess) - SIGMA
    rate = float(np.mean(eff - eta_guess == base))
    se = np.sqrt((1 / 29) * (28 / 29) / n)
    control = float(np.mean(eff - eta_true == base))
    print(f"\nsingle-member base-fee recovery {rate:.4f} (chance {1 / 29:.4f}, 4 SE = {4 * se:.4f}); "
          f"both shares {control:.4f}")
    assert abs(rate - 1 / 29) < 4 * se
    assert control == 1.0


def test_noise_commitments_bind_member_and_batch():
    r, c = noise_share("mpc-test", 1, 5)
    assert run("noise_helper", dict(r=r, member=2, batch_id=5))[0] != c
    assert run("noise_helper", dict(r=r, member=1, batch_id=6))[0] != c
