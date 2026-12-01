// EntropyAMM batch-fee statement (docs/MATH_SPEC.md section 11).
//
// Proves, without revealing base_fee or coordinator_secret:
//   1. poseidon2(coordinator_secret) == secret_commitment
//   2. min_fee <= base_fee <= max_fee
//   3. eta = idx - sigma_max, idx = low64(poseidon2(vrf_word, coordinator_secret, batch_id)) mod (2 sigma_max + 1)
//   4. effective_fee == clamp(base_fee + eta, min_fee, max_fee)
// Public inputs, in this order: secret_commitment, vrf_word, batch_id, effective_fee, min_fee, max_fee, sigma_max.
use fee_lib::{clamp_fee, commitment, eta_index};

fn main(
    base_fee: u32,
    coordinator_secret: Field,
    secret_commitment: pub Field,
    vrf_word: pub Field,
    batch_id: pub Field,
    effective_fee: pub u32,
    min_fee: pub u32,
    max_fee: pub u32,
    sigma_max: pub u32,
) {
    assert(commitment(coordinator_secret) == secret_commitment, "secret binding");
    assert(min_fee <= max_fee, "bounds");
    assert(max_fee < 10000, "fee below 100%");
    assert(sigma_max < 5000, "sigma range");
    assert((min_fee <= base_fee) & (base_fee <= max_fee), "base fee bounds");
    let idx = eta_index(vrf_word, coordinator_secret, batch_id, sigma_max);
    assert(effective_fee == clamp_fee(base_fee, idx, sigma_max, min_fee, max_fee), "effective fee");
}


#[test(should_fail_with = "secret binding")]
fn test_wrong_secret_rejected() {
    let c = commitment(1234);
    main(30, 999, c, 77, 1, 30, 1, 200, 14);
}

#[test(should_fail_with = "effective fee")]
fn test_tampered_effective_fee_rejected() {
    let s: Field = 1234;
    let idx = eta_index(77, s, 1, 14);
    let good = clamp_fee(30, idx, 14, 1, 200);
    main(30, s, commitment(s), 77, 1, good + 1, 1, 200, 14);
}

#[test(should_fail_with = "base fee bounds")]
fn test_base_fee_out_of_bounds_rejected() {
    let s: Field = 1234;
    main(300, s, commitment(s), 77, 1, 200, 1, 200, 14);
}

#[test(should_fail_with = "base fee bounds")]
fn test_base_fee_below_min_rejected() {
    let s: Field = 1234;
    main(0, s, commitment(s), 77, 1, 1, 1, 200, 14);
}

#[test]
fn test_valid_statement() {
    let s: Field = 1234;
    let idx = eta_index(77, s, 1, 14);
    main(30, s, commitment(s), 77, 1, clamp_fee(30, idx, 14, 1, 200), 1, 200, 14);
}
