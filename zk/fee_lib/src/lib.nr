// EntropyAMM batch-fee library (docs/MATH_SPEC.md sections 11-12).
//
// Primitives: Poseidon2 sponge (stdlib black-box permutation) and the embedded Grumpkin curve.
// Message format (7 plaintext fields): [msg_type, new_fee, new_pk_x, new_pk_y, msg_batch_id, sig_e, sig_s]
// Ciphertext (9 fields): [eph_x, eph_y, c_0 .. c_6], c_j = m_j + poseidon2(shared.x, shared.y, j),
//   shared = eph_sk * coord_pk = coord_sk * eph_pk (Grumpkin ECDH).
// Signature: Schnorr over Grumpkin with a Poseidon2 challenge, (e, s) form:
//   R = k G, e = poseidon2(R.x, R.y, digest), s = k - e * sk (mod Grumpkin order);
//   verify: R' = s G + e PK, accept iff poseidon2(R'.x, R'.y, digest) == e.
use std::embedded_curve_ops::{EmbeddedCurvePoint, EmbeddedCurveScalar, fixed_base_scalar_mul, multi_scalar_mul};

pub global MAX_OVERRIDES: u32 = 4;
pub global CT_LEN: u32 = 9;
pub global MSG_LEN: u32 = 7;
pub global MSG_FEE_OVERRIDE: Field = 1;
pub global MSG_KEY_ROTATE: Field = 2;

// ------------------------------------------------------------------ hashing

// Poseidon2 sponge (rate 3, capacity 1, IV = len * 2^64), single absorption: valid for inputs of length <= 3.
pub fn poseidon2<let N: u32>(input: [Field; N]) -> Field {
    assert(N <= 3, "poseidon2: at most 3 inputs");
    let mut state: [Field; 4] = [0; 4];
    for i in 0..N {
        state[i] = input[i];
    }
    state[3] = (N as Field) * 18446744073709551616;
    std::hash::poseidon2_permutation(state)[0]
}

pub fn key_state(pk: EmbeddedCurvePoint, salt: Field) -> Field {
    poseidon2([pk.x, pk.y, salt])
}

/// Salt for the key-state commitment after `batch_id`; secret to the coordinator, so observers cannot tell
/// whether the committed key changed.
pub fn next_salt(coord_sk: Field, batch_id: Field) -> Field {
    poseidon2([coord_sk, batch_id])
}

pub fn msg_digest(msg_type: Field, new_fee: Field, new_pk_x: Field, new_pk_y: Field, msg_batch_id: Field) -> Field {
    poseidon2([poseidon2([msg_type, new_fee, msg_batch_id]), new_pk_x, new_pk_y])
}

pub fn keystream(shared: EmbeddedCurvePoint, j: u32) -> Field {
    poseidon2([shared.x, shared.y, j as Field])
}

// ------------------------------------------------------------------ curve helpers

pub fn is_on_curve(x: Field, y: Field) -> bool {
    y * y == x * x * x - 17
}

pub fn point(x: Field, y: Field) -> EmbeddedCurvePoint {
    EmbeddedCurvePoint { x, y }
}

pub fn pubkey(sk: Field) -> EmbeddedCurvePoint {
    fixed_base_scalar_mul(EmbeddedCurveScalar::from_field(sk))
}

/// A point safe to feed to the MSM black box: off-curve inputs are replaced by the generator and flagged invalid,
/// so an adversarial ciphertext can never make the circuit unsatisfiable (liveness).
pub fn safe_point(x: Field, y: Field) -> (EmbeddedCurvePoint, bool) {
    let ok = is_on_curve(x, y);
    let p = if ok { point(x, y) } else { EmbeddedCurvePoint::generator() };
    (p, ok)
}

// ------------------------------------------------------------------ decryption and signatures

pub fn decrypt(coord_sk: Field, ct: [Field; CT_LEN]) -> ([Field; MSG_LEN], bool) {
    let (eph, eph_ok) = safe_point(ct[0], ct[1]);
    let shared = multi_scalar_mul([eph], [EmbeddedCurveScalar::from_field(coord_sk)]);
    let mut m: [Field; MSG_LEN] = [0; MSG_LEN];
    for j in 0..MSG_LEN {
        m[j] = ct[2 + j] - keystream(shared, j);
    }
    (m, eph_ok)
}

pub fn verify_sig(pk: EmbeddedCurvePoint, m: [Field; MSG_LEN]) -> bool {
    let digest = msg_digest(m[0], m[1], m[2], m[3], m[4]);
    let r = multi_scalar_mul(
        [EmbeddedCurvePoint::generator(), pk],
        [EmbeddedCurveScalar::from_field(m[6]), EmbeddedCurveScalar::from_field(m[5])],
    );
    poseidon2([r.x, r.y, digest]) == m[5]
}

// ------------------------------------------------------------------ state machine

/// Pure transition (unit-tested without crypto). Invalid, foreign, stale or out-of-range messages are ignored
/// silently: the circuit never fails because of what an arbitrary submitter put on-chain.
pub fn transition(
    active: EmbeddedCurvePoint,
    base_fee: u32,
    m: [Field; MSG_LEN],
    authentic: bool,
    batch_id: Field,
    min_fee: u32,
    max_fee: u32,
) -> (EmbeddedCurvePoint, u32) {
    let valid = authentic & (m[4] == batch_id);
    let fee16 = m[1] as u16; // low 16 bits
    let fee = fee16 as u32;
    let fee_ok = ((fee16 as Field) == m[1]) & (min_fee <= fee) & (fee <= max_fee);
    let take_fee = valid & (m[0] == MSG_FEE_OVERRIDE) & fee_ok;
    let take_key = valid & (m[0] == MSG_KEY_ROTATE) & is_on_curve(m[2], m[3]);
    let new_base = if take_fee { fee } else { base_fee };
    let new_active = if take_key { point(m[2], m[3]) } else { active };
    (new_active, new_base)
}

/// Processes the fixed-capacity override queue in on-chain submission order (last valid message wins).
pub fn process_batch(
    coord_sk: Field,
    active_in: EmbeddedCurvePoint,
    public_quote: u32,
    overrides: [Field; MAX_OVERRIDES * CT_LEN],
    batch_id: Field,
    min_fee: u32,
    max_fee: u32,
) -> (EmbeddedCurvePoint, u32) {
    let mut active = active_in;
    let mut base = public_quote;
    for i in 0..MAX_OVERRIDES {
        let mut ct: [Field; CT_LEN] = [0; CT_LEN];
        for j in 0..CT_LEN {
            ct[j] = overrides[i * CT_LEN + j];
        }
        let (m, eph_ok) = decrypt(coord_sk, ct);
        let authentic = eph_ok & verify_sig(active, m);
        let (a, b) = transition(active, base, m, authentic, batch_id, min_fee, max_fee);
        active = a;
        base = b;
    }
    (active, base)
}

// ------------------------------------------------------------------ perturbation (unchanged from Phase 4)

pub fn eta_index(vrf_word: Field, secret: Field, batch_id: Field, sigma_max: u32) -> u32 {
    let h = poseidon2([vrf_word, secret, batch_id]);
    let low: u64 = h as u64; // low 64 bits of the hash
    let width = 2 * (sigma_max as u64) + 1;
    (low % width) as u32
}

pub fn clamp_fee(base_fee: u32, idx: u32, sigma_max: u32, min_fee: u32, max_fee: u32) -> u32 {
    // base + eta = (base + idx) - sigma_max, computed without negatives
    let shifted = base_fee + idx;
    if shifted < min_fee + sigma_max {
        min_fee
    } else if shifted > max_fee + sigma_max {
        max_fee
    } else {
        shifted - sigma_max
    }
}

// ------------------------------------------------------------------ tests (logic and crypto round trips)

#[test]
fn test_clamp_exact_zero_mean_over_full_period() {
    let sigma: u32 = 14;
    let mut up: u32 = 0;
    let mut down: u32 = 0;
    for i in 0..29 {
        let f = clamp_fee(100, i, sigma, 1, 200);
        if f >= 100 { up += f - 100; } else { down += 100 - f; }
    }
    assert(up == down);
}

#[test]
fn test_clamp_bounds() {
    assert(clamp_fee(1, 0, 14, 1, 200) == 1);
    assert(clamp_fee(200, 28, 14, 1, 200) == 200);
    assert(clamp_fee(50, 14, 14, 1, 200) == 50);
}

#[test]
fn test_eta_index_in_range() {
    for b in 0..50 {
        let i = eta_index(b as Field, 1234, 7, 14);
        assert(i <= 28);
    }
}

#[test]
fn test_transition_rules() {
    let pk = pubkey(11);
    let pk2 = pubkey(13);
    let fee_msg = [MSG_FEE_OVERRIDE, 15, 0, 0, 1, 0, 0];
    // authentic, right batch, in range -> taken
    let (a, b) = transition(pk, 50, fee_msg, true, 1, 1, 200);
    assert((b == 15) & (a == pk));
    // forged / cover traffic -> ignored
    let (_, b) = transition(pk, 50, fee_msg, false, 1, 1, 200);
    assert(b == 50);
    // stale batch -> ignored
    let (_, b) = transition(pk, 50, fee_msg, true, 2, 1, 200);
    assert(b == 50);
    // out of range, and a fee that does not fit 16 bits -> ignored
    let (_, b) = transition(pk, 50, [MSG_FEE_OVERRIDE, 201, 0, 0, 1, 0, 0], true, 1, 1, 200);
    assert(b == 50);
    let (_, b) = transition(pk, 50, [MSG_FEE_OVERRIDE, 65536 + 15, 0, 0, 1, 0, 0], true, 1, 1, 200);
    assert(b == 50);
    // key rotation to an on-curve key -> taken; to an off-curve key -> ignored
    let (a, b) = transition(pk, 50, [MSG_KEY_ROTATE, 0, pk2.x, pk2.y, 1, 0, 0], true, 1, 1, 200);
    assert((a == pk2) & (b == 50));
    let (a, _) = transition(pk, 50, [MSG_KEY_ROTATE, 0, 5, 7, 1, 0, 0], true, 1, 1, 200);
    assert(a == pk);
    // unknown message type -> ignored
    let (a, b) = transition(pk, 50, [3, 15, pk2.x, pk2.y, 1, 0, 0], true, 1, 1, 200);
    assert((a == pk) & (b == 50));
}

#[test]
fn test_ecdh_encrypt_decrypt_round_trip() {
    let coord_sk = 7;
    let eph_sk = 19;
    let coord_pk = pubkey(coord_sk);
    let eph = pubkey(eph_sk);
    let shared = multi_scalar_mul([coord_pk], [EmbeddedCurveScalar::from_field(eph_sk)]);
    let m = [MSG_FEE_OVERRIDE, 15, 3, 4, 1, 5, 6];
    let mut ct: [Field; CT_LEN] = [0; CT_LEN];
    ct[0] = eph.x;
    ct[1] = eph.y;
    for j in 0..MSG_LEN {
        ct[2 + j] = m[j] + keystream(shared, j);
    }
    let (d, ok) = decrypt(coord_sk, ct);
    assert(ok);
    assert(d == m);
    // a different coordinator key decrypts to garbage
    let (d2, _) = decrypt(8, ct);
    assert(d2 != m);
}

#[test]
fn test_off_curve_ephemeral_is_flagged_not_fatal() {
    let mut ct: [Field; CT_LEN] = [0; CT_LEN];
    ct[0] = 5;
    ct[1] = 7;
    let (_, ok) = decrypt(7, ct);
    assert(!ok);
    let (_, ok0) = decrypt(7, [0; CT_LEN]); // empty slot
    assert(!ok0);
}

#[test]
fn test_empty_queue_keeps_quote_and_key() {
    let pk = pubkey(11);
    let (a, b) = process_batch(7, pk, 50, [0; MAX_OVERRIDES * CT_LEN], 1, 1, 200);
    assert((a == pk) & (b == 50));
}
