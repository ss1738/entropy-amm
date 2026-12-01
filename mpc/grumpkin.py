"""Grumpkin curve arithmetic (y^2 = x^3 - 17 over the BN254 scalar field), matching Noir's embedded curve.

Points are (x, y) tuples; None is the point at infinity. Scalars are reduced mod ORDER (the Grumpkin group order,
equal to the BN254 base-field modulus). Cross-checked against Noir in tests/test_mpc.py.
"""
FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617
ORDER = 21888242871839275222246405745257275088696311157297823662689037894645226208583
G = (1, 17631683881184975370165255887551781615748388533673675138860)
SUBSETS = {0: (1, 2), 1: (1, 3), 2: (2, 3)}


def on_curve(p) -> bool:
    if p is None:
        return False
    x, y = p
    return x < FIELD and y < FIELD and (y * y - x * x * x + 17) % FIELD == 0


def add(p, q):
    if p is None:
        return q
    if q is None:
        return p
    (x1, y1), (x2, y2) = p, q
    if x1 == x2 and (y1 + y2) % FIELD == 0:
        return None
    if p == q:
        lam = 3 * x1 * x1 * pow(2 * y1, FIELD - 2, FIELD) % FIELD
    else:
        lam = (y2 - y1) * pow(x2 - x1, FIELD - 2, FIELD) % FIELD
    x3 = (lam * lam - x1 - x2) % FIELD
    return x3, (lam * (x1 - x3) - y1) % FIELD


def mul(k: int, p=G):
    k %= ORDER
    acc, base = None, p
    while k:
        if k & 1:
            acc = add(acc, base)
        base = add(base, base)
        k >>= 1
    return acc


def lagrange(subset: int) -> tuple[int, int]:
    """Lagrange coefficients at 0 for the 2-subset (1-based members), mod ORDER."""
    a, b = SUBSETS[subset]
    inv = lambda v: pow(v % ORDER, ORDER - 2, ORDER)
    return b * inv(b - a) % ORDER, a * inv(a - b) % ORDER


def limbs(v: int) -> tuple[int, int]:
    return v & ((1 << 128) - 1), v >> 128
