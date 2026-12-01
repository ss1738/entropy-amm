// Fixture helper: a committee member's partial decryption D = sk * E and the DLEQ challenge for nonce k.
// gen_fixtures computes s = k - c * sk mod the Grumpkin order (Noir arithmetic is mod r).
use std::embedded_curve_ops::{EmbeddedCurveScalar, multi_scalar_mul};
use fee_lib::{dleq_challenge, pubkey, safe_point};

fn main(k: Field, sk: Field, e_x: Field, e_y: Field) -> pub (Field, Field, Field) {
    let (e, _) = safe_point(e_x, e_y);
    let d = multi_scalar_mul([e], [EmbeddedCurveScalar::from_field(sk)]);
    let r2 = multi_scalar_mul([e], [EmbeddedCurveScalar::from_field(k)]);
    let c = dleq_challenge(pubkey(sk), e, d, pubkey(k), r2);
    (d.x, d.y, c)
}
