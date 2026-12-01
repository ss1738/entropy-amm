// EntropyAMM v2 batch-fee statement: 2-of-3 threshold coordinator (docs/MATH_SPEC.md section 13).
//
// Private: fee setter's active key at batch start (pk_in) and its salt; the subset members' per-batch noise secrets
//   r_a, r_b; per slot, both members' partial decryptions with DLEQ proofs.
// Public (in this order): joint_pk_x, joint_pk_y, pk_shares[3 x 2], subset, noise_commit_a, noise_commit_b,
//   key_state_in, key_state_out, public_quote, overrides[4 x 9], vrf_word, batch_id, effective_fee, min_fee,
//   max_fee, sigma_max.
// Proves:
//   1. the subset's Lagrange combination of the published key shares equals the joint key
//   2. noise_commit_j == poseidon2(r_j, member_j, batch_id) for the subset's two members
//   3. key_state_in == poseidon2(pk_in, salt_in)
//   4. every effective ciphertext is decrypted with DLEQ-verified partial decryptions of the subset (no single
//      member's key suffices), and the v1 override state machine is applied unchanged
//   5. key_state_out == poseidon2(final key, poseidon2(r_a, r_b, batch_id))
//   6. effective_fee == clamp(base + eta, min, max), eta from poseidon2(vrf_word, batch_id, r_a, r_b)
use fee_lib::{CT_LEN, MAX_OVERRIDES, SHARE_PROOF_LEN, clamp_fee, eta_index_threshold, is_on_curve, key_state,
              next_salt_threshold, noise_commitment, point, process_batch_threshold, shares_match_joint,
              subset_members};

fn main(
    pk_in_x: Field,
    pk_in_y: Field,
    salt_in: Field,
    r_a: Field,
    r_b: Field,
    share_proofs: [Field; MAX_OVERRIDES * SHARE_PROOF_LEN],
    joint_pk_x: pub Field,
    joint_pk_y: pub Field,
    pk_shares: pub [Field; 6],
    subset: pub u32,
    noise_commit_a: pub Field,
    noise_commit_b: pub Field,
    key_state_in: pub Field,
    key_state_out: pub Field,
    public_quote: pub u32,
    overrides: pub [Field; MAX_OVERRIDES * CT_LEN],
    vrf_word: pub Field,
    batch_id: pub Field,
    effective_fee: pub u32,
    min_fee: pub u32,
    max_fee: pub u32,
    sigma_max: pub u32,
) {
    assert(shares_match_joint(pk_shares, subset, point(joint_pk_x, joint_pk_y)), "key shares");
    let (a, b) = subset_members(subset);
    assert(noise_commitment(r_a, a, batch_id) == noise_commit_a, "noise commitment a");
    assert(noise_commitment(r_b, b, batch_id) == noise_commit_b, "noise commitment b");
    assert(is_on_curve(pk_in_x, pk_in_y), "active key on curve");
    let pk_in = point(pk_in_x, pk_in_y);
    assert(key_state(pk_in, salt_in) == key_state_in, "key state in");
    assert(min_fee <= max_fee, "bounds");
    assert(max_fee < 10000, "fee below 100%");
    assert(sigma_max < 5000, "sigma range");
    assert((min_fee <= public_quote) & (public_quote <= max_fee), "quote bounds");

    let (active, base_fee) = process_batch_threshold(pk_shares, subset, pk_in, public_quote, overrides, share_proofs,
                                                     batch_id, min_fee, max_fee);

    assert(key_state(active, next_salt_threshold(r_a, r_b, batch_id)) == key_state_out, "key state out");
    let idx = eta_index_threshold(vrf_word, batch_id, r_a, r_b, sigma_max);
    assert(effective_fee == clamp_fee(base_fee, idx, sigma_max, min_fee, max_fee), "effective fee");
}

// ---------------------------------------------------------------- tests (empty queue: no DLEQ proofs needed)

fn shares7() -> [Field; 6] {
    // Shamir shares of sk = 7 on f(x) = 7 + 5x
    let p1 = fee_lib::pubkey(12);
    let p2 = fee_lib::pubkey(17);
    let p3 = fee_lib::pubkey(22);
    [p1.x, p1.y, p2.x, p2.y, p3.x, p3.y]
}

fn empty_ok(subset: u32, ra: Field, rb: Field) {
    let j = fee_lib::pubkey(7);
    let pk = fee_lib::pubkey(11);
    let (a, b) = subset_members(subset);
    let idx = eta_index_threshold(77, 1, ra, rb, 14);
    main(pk.x, pk.y, 0, ra, rb, [0; MAX_OVERRIDES * SHARE_PROOF_LEN], j.x, j.y, shares7(), subset,
         noise_commitment(ra, a, 1), noise_commitment(rb, b, 1), key_state(pk, 0),
         key_state(pk, next_salt_threshold(ra, rb, 1)), 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1,
         clamp_fee(50, idx, 14, 1, 200), 1, 200, 14);
}

#[test]
fn test_empty_queue_valid_every_subset() {
    empty_ok(0, 5, 6);
    empty_ok(1, 5, 6);
    empty_ok(2, 5, 6);
}

#[test(should_fail_with = "key shares")]
fn test_shares_inconsistent_with_joint_key_rejected() {
    let j = fee_lib::pubkey(8); // wrong joint key
    let pk = fee_lib::pubkey(11);
    main(pk.x, pk.y, 0, 5, 6, [0; MAX_OVERRIDES * SHARE_PROOF_LEN], j.x, j.y, shares7(), 0,
         noise_commitment(5, 1, 1), noise_commitment(6, 2, 1), key_state(pk, 0), 0, 50,
         [0; MAX_OVERRIDES * CT_LEN], 77, 1, 50, 1, 200, 14);
}

#[test(should_fail_with = "noise commitment b")]
fn test_unrevealed_noise_share_rejected() {
    // prover lacks member b's committed r_b and tries another value
    let j = fee_lib::pubkey(7);
    let pk = fee_lib::pubkey(11);
    main(pk.x, pk.y, 0, 5, 999, [0; MAX_OVERRIDES * SHARE_PROOF_LEN], j.x, j.y, shares7(), 0,
         noise_commitment(5, 1, 1), noise_commitment(6, 2, 1), key_state(pk, 0), 0, 50,
         [0; MAX_OVERRIDES * CT_LEN], 77, 1, 50, 1, 200, 14);
}

#[test(should_fail_with = "effective fee")]
fn test_wrong_effective_fee_rejected() {
    let j = fee_lib::pubkey(7);
    let pk = fee_lib::pubkey(11);
    let idx = eta_index_threshold(77, 1, 5, 6, 14);
    main(pk.x, pk.y, 0, 5, 6, [0; MAX_OVERRIDES * SHARE_PROOF_LEN], j.x, j.y, shares7(), 0,
         noise_commitment(5, 1, 1), noise_commitment(6, 2, 1), key_state(pk, 0),
         key_state(pk, next_salt_threshold(5, 6, 1)), 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1,
         clamp_fee(50, idx, 14, 1, 200) + 1, 1, 200, 14);
}

#[test(should_fail_with = "subset")]
fn test_invalid_subset_rejected() {
    empty_ok(3, 5, 6);
}
