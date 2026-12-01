// Fixture helper (not a proving circuit): runs the exact circuit state machine and returns the public outputs a
// coordinator would publish, plus the base fee, final key and next salt (fixture plumbing only; never published).
use fee_lib::{CT_LEN, MAX_OVERRIDES, clamp_fee, eta_index, key_state, next_salt, point, process_batch};

fn main(
    coord_sk: Field,
    pk_in_x: Field,
    pk_in_y: Field,
    public_quote: u32,
    overrides: [Field; MAX_OVERRIDES * CT_LEN],
    vrf_word: Field,
    batch_id: Field,
    min_fee: u32,
    max_fee: u32,
    sigma_max: u32,
) -> pub (Field, u32, u32, Field, Field, Field) {
    let (active, base) = process_batch(coord_sk, point(pk_in_x, pk_in_y), public_quote, overrides, batch_id, min_fee, max_fee);
    let eff = clamp_fee(base, eta_index(vrf_word, coord_sk, batch_id, sigma_max), sigma_max, min_fee, max_fee);
    let salt_out = next_salt(coord_sk, batch_id);
    (key_state(active, salt_out), eff, base, active.x, active.y, salt_out)
}
