// Fixture helper: everything a fee setter needs to build an encrypted, signed override EXCEPT the scalar
// s = k - e * sk mod Grumpkin order, which needs arithmetic modulo the Grumpkin group order (not the Noir field);
// gen_fixtures.py computes s and finishes the ciphertext.
// Returns [e, eph_x, eph_y, ks_0 .. ks_6].
use std::embedded_curve_ops::{EmbeddedCurveScalar, multi_scalar_mul};
use fee_lib::{keystream, msg_digest, point, poseidon2, pubkey};

fn main(
    k: Field,
    eph_sk: Field,
    coord_pk_x: Field,
    coord_pk_y: Field,
    msg_type: Field,
    new_fee: Field,
    new_pk_x: Field,
    new_pk_y: Field,
    msg_batch_id: Field,
) -> pub [Field; 10] {
    let r = pubkey(k);
    let e = poseidon2([r.x, r.y, msg_digest(msg_type, new_fee, new_pk_x, new_pk_y, msg_batch_id)]);
    let eph = pubkey(eph_sk);
    let shared = multi_scalar_mul([point(coord_pk_x, coord_pk_y)], [EmbeddedCurveScalar::from_field(eph_sk)]);
    let mut out: [Field; 10] = [0; 10];
    out[0] = e;
    out[1] = eph.x;
    out[2] = eph.y;
    for j in 0..7 {
        out[3 + j] = keystream(shared, j);
    }
    out
}
