"""Threshold ECDH decryption shares with Chaum-Pedersen DLEQ proofs, and per-batch noise shares.

partial_decrypt: member j publishes D_j = sk_j * E and (c, s) with s = k - c * sk_j mod ORDER, where
c = H(PK_j, E, D_j, kG, kE) is computed by the Noir helper (the circuit's exact Poseidon2). The circuit checks
R1 = sG + c PK_j, R2 = sE + c D_j and re-derives c. Combining two members' D_j with Lagrange weights gives
joint_sk * E without any member revealing sk_j.
"""
import hashlib

from mpc.grumpkin import FIELD, G, ORDER, add, lagrange, mul, on_curve, SUBSETS
from mpc.noir import run


def _nonce(label: str, ctr: int) -> int:
    return int(hashlib.sha256(f"{label}/{ctr}".encode()).hexdigest()[:62], 16)


def partial_decrypt(member: int, sk: int, eph, label: str):
    e = eph if on_curve(eph) else G  # same substitution as the circuit
    for ctr in range(64):
        k = _nonce(f"{label}/m{member}", ctr)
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
