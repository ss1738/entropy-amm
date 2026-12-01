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

// ====================================================================== v2.0: 2-of-3 threshold committee
//
// The committee holds Shamir shares sk_j of the joint coordinator key (joint PK = sum_j lambda_j PK_j for any
// 2-subset). For each ciphertext, members a < b publish partial decryptions D_j = sk_j * E with a Chaum-Pedersen
// DLEQ proof (c, s) that log_G PK_j == log_E D_j; the circuit verifies both proofs and combines
// shared = lambda_a D_a + lambda_b D_b (= joint_sk * E). The batch noise and key-state salt use the members'
// committed per-batch secrets r_a, r_b, so no single member can predict eta.

pub global N_MEMBERS: u32 = 3;
pub global SHARE_PROOF_LEN: u32 = 8; // per slot: [Da.x, Da.y, ca, sa, Db.x, Db.y, cb, sb]

/// Subset index -> (member a, member b), 1-based: 0 -> (1,2), 1 -> (1,3), 2 -> (2,3).
pub fn subset_members(subset: u32) -> (u32, u32) {
    assert(subset < 3, "subset");
    if subset == 0 { (1, 2) } else if subset == 1 { (1, 3) } else { (2, 3) }
}

/// Lagrange coefficients at 0 for each 2-subset, reduced mod the Grumpkin order q, as (lo, hi) 128-bit limbs.
/// Generated and checked by mpc/grumpkin.py (test_lagrange_constants_match_circuit).
pub fn lagrange(subset: u32) -> (EmbeddedCurveScalar, EmbeddedCurveScalar) {
    if subset == 0 {
        (EmbeddedCurveScalar { lo: 0x2, hi: 0x0 },
         EmbeddedCurveScalar { lo: 0x97816a916871ca8d3c208c16d87cfd46, hi: 0x30644e72e131a029b85045b68181585d })
    } else if subset == 1 {
        (EmbeddedCurveScalar { lo: 0xcbc0b548b438e5469e10460b6c3e7ea5, hi: 0x183227397098d014dc2822db40c0ac2e },
         EmbeddedCurveScalar { lo: 0xcbc0b548b438e5469e10460b6c3e7ea3, hi: 0x183227397098d014dc2822db40c0ac2e })
    } else {
        (EmbeddedCurveScalar { lo: 0x3, hi: 0x0 },
         EmbeddedCurveScalar { lo: 0x97816a916871ca8d3c208c16d87cfd45, hi: 0x30644e72e131a029b85045b68181585d })
    }
}

pub fn pick_share(pk_shares: [Field; 6], member: u32) -> EmbeddedCurvePoint {
    let i = (member - 1) * 2;
    point(pk_shares[i], pk_shares[i + 1])
}

pub fn dleq_challenge(pk: EmbeddedCurvePoint, e: EmbeddedCurvePoint, d: EmbeddedCurvePoint, r1: EmbeddedCurvePoint,
                      r2: EmbeddedCurvePoint) -> Field {
    poseidon2([poseidon2([pk.x, pk.y, e.x]), poseidon2([e.y, d.x, d.y]),
               poseidon2([r1.x, r1.y, poseidon2([r2.x, r2.y])])])
}

/// Chaum-Pedersen in (c, s) form: R1 = s G + c PK, R2 = s E + c D, accept iff c == H(PK, E, D, R1, R2).
pub fn verify_dleq(pk: EmbeddedCurvePoint, e: EmbeddedCurvePoint, d: EmbeddedCurvePoint, c: Field, s: Field) -> bool {
    let sc = EmbeddedCurveScalar::from_field(s);
    let cc = EmbeddedCurveScalar::from_field(c);
    let r1 = multi_scalar_mul([EmbeddedCurvePoint::generator(), pk], [sc, cc]);
    let r2 = multi_scalar_mul([e, d], [sc, cc]);
    dleq_challenge(pk, e, d, r1, r2) == c
}

/// Joint key consistency: the subset's Lagrange combination of the published shares equals the joint key.
pub fn shares_match_joint(pk_shares: [Field; 6], subset: u32, joint: EmbeddedCurvePoint) -> bool {
    let (a, b) = subset_members(subset);
    let (la, lb) = lagrange(subset);
    multi_scalar_mul([pick_share(pk_shares, a), pick_share(pk_shares, b)], [la, lb]) == joint
}

/// Threshold decryption of one slot. Partial decryptions are prover-supplied but each must carry a valid DLEQ
/// proof against the member's public share (else the circuit fails: a dishonest PROVER cannot forge them; an
/// outsider's ciphertext can never cause this, because E is replaced by G when off-curve, exactly as in v1).
pub fn threshold_decrypt(pk_shares: [Field; 6], subset: u32, ct: [Field; CT_LEN], sp: [Field; SHARE_PROOF_LEN])
    -> ([Field; MSG_LEN], bool) {
    let (e, eph_ok) = safe_point(ct[0], ct[1]);
    let (a, b) = subset_members(subset);
    let da = point(sp[0], sp[1]);
    let db = point(sp[4], sp[5]);
    // Proofs are required only for slots that can take effect (on-curve ephemeral key); invalid or empty slots
    // are ignored whatever they decrypt to, so no proof (and no committee work) is needed for them.
    assert((!eph_ok) | verify_dleq(pick_share(pk_shares, a), e, da, sp[2], sp[3]), "partial decryption a");
    assert((!eph_ok) | verify_dleq(pick_share(pk_shares, b), e, db, sp[6], sp[7]), "partial decryption b");
    let (la, lb) = lagrange(subset);
    let shared = multi_scalar_mul([da, db], [la, lb]);
    let mut m: [Field; MSG_LEN] = [0; MSG_LEN];
    for j in 0..MSG_LEN {
        m[j] = ct[2 + j] - keystream(shared, j);
    }
    (m, eph_ok)
}

pub fn noise_commitment(r: Field, member: u32, batch_id: Field) -> Field {
    poseidon2([r, member as Field, batch_id])
}

/// Threshold noise: eta index from poseidon2(vrf_word, batch_id, r_a, r_b), unpredictable without both r's.
pub fn eta_index_threshold(vrf_word: Field, batch_id: Field, r_a: Field, r_b: Field, sigma_max: u32) -> u32 {
    let h = poseidon2([poseidon2([vrf_word, batch_id, r_a]), r_b]);
    let low: u64 = h as u64;
    let width = 2 * (sigma_max as u64) + 1;
    (low % width) as u32
}

pub fn next_salt_threshold(r_a: Field, r_b: Field, batch_id: Field) -> Field {
    poseidon2([r_a, r_b, batch_id])
}

pub fn process_batch_threshold(
    pk_shares: [Field; 6],
    subset: u32,
    active_in: EmbeddedCurvePoint,
    public_quote: u32,
    overrides: [Field; MAX_OVERRIDES * CT_LEN],
    share_proofs: [Field; MAX_OVERRIDES * SHARE_PROOF_LEN],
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
        let mut sp: [Field; SHARE_PROOF_LEN] = [0; SHARE_PROOF_LEN];
        for j in 0..SHARE_PROOF_LEN {
            sp[j] = share_proofs[i * SHARE_PROOF_LEN + j];
        }
        let (m, eph_ok) = threshold_decrypt(pk_shares, subset, ct, sp);
        let authentic = eph_ok & verify_sig(active, m);
        let (a, b) = transition(active, base, m, authentic, batch_id, min_fee, max_fee);
        active = a;
        base = b;
    }
    (active, base)
}

#[test]
fn test_lagrange_reconstructs_joint_key_all_subsets() {
    // shares of sk = 7 on f(x) = 7 + 5x: sk1 = 12, sk2 = 17, sk3 = 22
    let shares = [pubkey(12), pubkey(17), pubkey(22)];
    let flat = [shares[0].x, shares[0].y, shares[1].x, shares[1].y, shares[2].x, shares[2].y];
    for s in 0..3 {
        assert(shares_match_joint(flat, s, pubkey(7)));
    }
    assert(!shares_match_joint(flat, 0, pubkey(8)));
}

#[test]
fn test_threshold_ecdh_equals_joint_ecdh() {
    let e = pubkey(19);
    let d1 = multi_scalar_mul([e], [EmbeddedCurveScalar::from_field(12)]);
    let d3 = multi_scalar_mul([e], [EmbeddedCurveScalar::from_field(22)]);
    let (la, lb) = lagrange(1);
    let combined = multi_scalar_mul([d1, d3], [la, lb]);
    assert(combined == multi_scalar_mul([e], [EmbeddedCurveScalar::from_field(7)]));
    // a single share is NOT the joint ECDH point
    assert(d1 != combined);
}

#[test]
fn test_eta_threshold_depends_on_both_shares() {
    let mut differs = 0;
    for i in 0..20 {
        let a = eta_index_threshold(77, 1, 5, i as Field, 14);
        let b = eta_index_threshold(77, 1, 5, (i + 100) as Field, 14);
        if a != b { differs += 1; }
    }
    assert(differs > 10);
}
