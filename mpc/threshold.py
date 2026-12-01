"""Threshold ECDH decryption shares with Chaum-Pedersen DLEQ proofs, and per-batch noise shares.

partial_decrypt: member j publishes D_j = sk_j * E and (c, s) with s = k - c * sk_j mod ORDER, where
c = H(PK_j, E, D_j, kG, kE) is computed by the Noir helper (the circuit's exact Poseidon2). The circuit checks
R1 = sG + c PK_j, R2 = sE + c D_j and re-derives c. Combining two members' D_j with Lagrange weights gives
joint_sk * E without any member revealing sk_j.
"""
import hashlib
import hmac

from mpc.grumpkin import FIELD, G, ORDER, add, lagrange, mul, on_curve, SUBSETS
from mpc.noir import run


def dleq_nonce(sk: int, member: int, eph, label: str, ctr: int) -> int:
    """RFC 6979-style deterministic nonce: HMAC-SHA256 keyed by the member's secret share over the full DLEQ
    transcript (member, PK_j, E) plus a domain label and retry counter. The nonce is bound to sk and to the statement
    being proved, so reusing a label for a different ciphertext gives a different nonce (no k reuse, no sk leak).
    Truncated to 248 bits so it is below both the field modulus and the Grumpkin order."""
    pk = mul(sk)
    msg = b"|".join([b"entropy-amm/dleq-nonce/v1", label.encode(), str(member).encode(),
                     *(v.to_bytes(32, "big") for v in (*pk, *eph)), str(ctr).encode()])
    k = int.from_bytes(hmac.new(sk.to_bytes(32, "big"), msg, hashlib.sha256).digest(), "big") >> 8
    return k if k else 1


def partial_decrypt(member: int, sk: int, eph, label: str):
    e = eph if on_curve(eph) else G  # same substitution as the circuit
    for ctr in range(64):
        k = dleq_nonce(sk, member, e, label, ctr)
        dx, dy, c = run("dleq_helper", dict(k=k, sk=sk, e_x=e[0], e_y=e[1]))
        s = (k - c * sk) % ORDER
        if s < FIELD:
            return (dx, dy), c, s
    raise RuntimeError("nonce retries exhausted")


def combine(subset: int, d_a, d_b):
    la, lb = lagrange(subset)
    return add(mul(la, d_a), mul(lb, d_b))


def share_proofs_for_slot(committee, subset: int, eph, label: str) -> list[int]:
    """[Da.x, Da.y, ca, sa, Db.x, Db.y, cb, sb] for one slot; zeros when the slot can never take effect."""
    if not on_curve(eph):
        return [0] * 8
    out = []
    for m in SUBSETS[subset]:
        d, c, s = partial_decrypt(m, committee.shares[m], eph, label)
        out += [d[0], d[1], c, s]
    return out


def noise_share(label: str, member: int, batch_id: int) -> tuple[int, int]:
    """Member's secret per-batch noise share r and its public commitment poseidon2(r, member, batch_id)."""
    r = int(hashlib.sha256(f"{label}/noise/{member}/{batch_id}".encode()).hexdigest()[:62], 16)
    return r, run("noise_helper", dict(r=r, member=member, batch_id=batch_id))[0]
