// EntropyAMM batch-fee library (docs/MATH_SPEC.md section 11): hash, eta derivation, clamp.
//
// Proves, without revealing base_fee or coordinator_secret:
//   1. poseidon2(coordinator_secret) == secret_commitment
//   2. min_fee <= base_fee <= max_fee
//   3. eta = idx - sigma_max, idx = low64(poseidon2(vrf_word, coordinator_secret, batch_id)) mod (2 sigma_max + 1)
//   4. effective_fee == clamp(base_fee + eta, min_fee, max_fee)
// Integer arithmetic only (u32 / u64); no signed values: base + idx is compared against bounds shifted by sigma_max.
// Poseidon2 sponge (rate 3, capacity 1, IV = len * 2^64), single absorption: valid for inputs of length <= 3.
// Built on the stdlib black-box permutation; identical to the former std::hash::poseidon2::Poseidon2::hash for
// these lengths.
pub fn poseidon2<let N: u32>(input: [Field; N]) -> Field {
    assert(N <= 3, "poseidon2: at most 3 inputs");
    let mut state: [Field; 4] = [0; 4];
    for i in 0..N {
        state[i] = input[i];
    }
    state[3] = (N as Field) * 18446744073709551616;
    std::hash::poseidon2_permutation(state)[0]
}

pub fn commitment(secret: Field) -> Field {
    poseidon2([secret])
}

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


#[test]
fn test_clamp_exact_zero_mean_over_full_period() {
    // interior base: sum of (fee - base) over every idx in [0, 2 sigma] is exactly 0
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
