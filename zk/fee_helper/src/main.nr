// Fixture helper (not a proving circuit): computes the public values a coordinator would publish.
use fee_lib::{clamp_fee, commitment, eta_index};

fn main(
    base_fee: u32,
    coordinator_secret: Field,
    vrf_word: Field,
    batch_id: Field,
    min_fee: u32,
    max_fee: u32,
    sigma_max: u32,
) -> pub (Field, u32) {
    let idx = eta_index(vrf_word, coordinator_secret, batch_id, sigma_max);
    (commitment(coordinator_secret), clamp_fee(base_fee, idx, sigma_max, min_fee, max_fee))
}
