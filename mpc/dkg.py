"""Joint-Feldman distributed key generation for a t-of-n committee on Grumpkin (t = 2, n = 3).

Every member deals a random degree-(t-1) polynomial, publishes Feldman commitments A_ik = a_ik * G, and sends
s_ij = f_i(j) privately to member j, who verifies s_ij * G == sum_k j^k A_ik. Member j's key share is
sk_j = sum_i s_ij, its public share PK_j = sk_j * G, and the joint key PK = sum_i A_i0. The joint secret
sum_i a_i0 is never assembled by anyone.

Randomness is derived from labels for reproducible TEST fixtures only; a deployment must use a CSPRNG per member.
"""
import hashlib
from dataclasses import dataclass

from mpc.grumpkin import FIELD, G, ORDER, add, mul

T, N = 2, 3


def _rand(label: str) -> int:
    return int(hashlib.sha256(label.encode()).hexdigest(), 16) % ORDER


@dataclass
class Committee:
    shares: dict  # member -> sk_j (secret; each held only by member j)
    pk_shares: dict  # member -> PK_j
    joint_pk: tuple
    commitments: dict  # dealer -> [A_i0, A_i1]


class ComplaintError(Exception):
    pass


def run_dkg(label: str, tamper_dealer: int | None = None) -> Committee:
    for attempt in range(64):
        polys = {i: [_rand(f"{label}/dealer{i}/a{k}/{attempt}") for k in range(T)] for i in range(1, N + 1)}
        commits = {i: [mul(a) for a in polys[i]] for i in polys}
        received = {j: {} for j in range(1, N + 1)}
        for i, coeffs in polys.items():
            for j in range(1, N + 1):
                s = sum(c * pow(j, k, ORDER) for k, c in enumerate(coeffs)) % ORDER
                if tamper_dealer == i and j == N:
                    s = (s + 1) % ORDER  # a cheating dealer sends member N a bad share
                received[j][i] = s
        for j in range(1, N + 1):  # Feldman verification by each recipient
            for i, s in received[j].items():
                expect = None
                for k, A in enumerate(commits[i]):
                    expect = add(expect, mul(pow(j, k, ORDER), A))
                if mul(s) != expect:
                    raise ComplaintError(f"member {j} rejects dealer {i}'s share")
        shares = {j: sum(received[j].values()) % ORDER for j in received}
        if all(s < FIELD for s in shares.values()):  # circuit scalars travel as field elements (fails w.p. ~2^-127)
            joint = None
            for i in commits:
                joint = add(joint, commits[i][0])
            return Committee(shares, {j: mul(s) for j, s in shares.items()}, joint, commits)
    raise RuntimeError("DKG retries exhausted")
