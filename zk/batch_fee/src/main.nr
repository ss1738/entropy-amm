// EntropyAMM batch-fee statement with trustless override selection (docs/MATH_SPEC.md section 12).
//
// Private: coord_sk, the fee setter's active key at batch start (pk_in) and its commitment salt (salt_in).
// Public (in this order): coord_pk_x, coord_pk_y, key_state_in, key_state_out, public_quote,
//   overrides[4 x 9] (the exact on-chain ciphertext queue, zero-padded), vrf_word, batch_id, effective_fee,
//   min_fee, max_fee, sigma_max.
// Proves:
//   1. coord_sk * G == coord_pk                      (coordinator key binding)
//   2. key_state_in == poseidon2(pk_in, salt_in)     (fee setter's active key carried from the previous batch)
//   3. starting from (pk_in, public_quote), every queued ciphertext is decrypted with coord_sk and applied in order;
//      only messages Schnorr-signed by the CURRENT active key, for this batch, with an in-range fee, take effect;
//      KEY_ROTATE replaces the active key (MACI-style), FEE_OVERRIDE replaces the base fee
//   4. key_state_out == poseidon2(final active key, poseidon2(coord_sk, batch_id))
//   5. effective_fee == clamp(base_fee + eta, min, max), eta from poseidon2(vrf_word, coord_sk, batch_id)
use fee_lib::{CT_LEN, MAX_OVERRIDES, clamp_fee, eta_index, is_on_curve, key_state, next_salt, point, process_batch, pubkey};

fn main(
    coord_sk: Field,
    pk_in_x: Field,
    pk_in_y: Field,
    salt_in: Field,
    coord_pk_x: pub Field,
    coord_pk_y: pub Field,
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
    assert(pubkey(coord_sk) == point(coord_pk_x, coord_pk_y), "coordinator key");
    assert(is_on_curve(pk_in_x, pk_in_y), "active key on curve");
    let pk_in = point(pk_in_x, pk_in_y);
    assert(key_state(pk_in, salt_in) == key_state_in, "key state in");
    assert(min_fee <= max_fee, "bounds");
    assert(max_fee < 10000, "fee below 100%");
    assert(sigma_max < 5000, "sigma range");
    assert((min_fee <= public_quote) & (public_quote <= max_fee), "quote bounds");

    let (active, base_fee) = process_batch(coord_sk, pk_in, public_quote, overrides, batch_id, min_fee, max_fee);

    assert(key_state(active, next_salt(coord_sk, batch_id)) == key_state_out, "key state out");
    let idx = eta_index(vrf_word, coord_sk, batch_id, sigma_max);
    assert(effective_fee == clamp_fee(base_fee, idx, sigma_max, min_fee, max_fee), "effective fee");
}

#[test(should_fail_with = "coordinator key")]
fn test_wrong_coordinator_key_rejected() {
    let pk = pubkey(11);
    let c = pubkey(7);
    main(8, pk.x, pk.y, 0, c.x, c.y, key_state(pk, 0), 0, 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1, 50, 1, 200, 14);
}

#[test(should_fail_with = "key state in")]
fn test_wrong_key_state_rejected() {
    let pk = pubkey(11);
    let c = pubkey(7);
    main(7, pk.x, pk.y, 0, c.x, c.y, 12345, 0, 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1, 50, 1, 200, 14);
}

#[test(should_fail_with = "effective fee")]
fn test_empty_queue_must_settle_at_quote() {
    // a coordinator claiming any base other than the quote (no valid override exists) cannot satisfy the circuit
    let pk = pubkey(11);
    let c = pubkey(7);
    let ks_out = key_state(pk, next_salt(7, 1));
    let idx = eta_index(77, 7, 1, 14);
    let lie = clamp_fee(15, idx, 14, 1, 200);
    main(7, pk.x, pk.y, 0, c.x, c.y, key_state(pk, 0), ks_out, 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1, lie, 1, 200, 14);
}

#[test(should_fail_with = "key state out")]
fn test_key_state_out_must_match() {
    let pk = pubkey(11);
    let c = pubkey(7);
    let idx = eta_index(77, 7, 1, 14);
    main(7, pk.x, pk.y, 0, c.x, c.y, key_state(pk, 0), 999, 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1, clamp_fee(50, idx, 14, 1, 200), 1, 200, 14);
}

#[test]
fn test_empty_queue_valid_statement() {
    let pk = pubkey(11);
    let c = pubkey(7);
    let idx = eta_index(77, 7, 1, 14);
    let ks_out = key_state(pk, next_salt(7, 1));
    main(7, pk.x, pk.y, 0, c.x, c.y, key_state(pk, 0), ks_out, 50, [0; MAX_OVERRIDES * CT_LEN], 77, 1, clamp_fee(50, idx, 14, 1, 200), 1, 200, 14);
}
