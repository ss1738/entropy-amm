// Fixture helper (not a proving circuit): runs the v2 threshold state machine and returns what the prover will
// publish, plus the base fee, final key and next salt (fixture plumbing only; never published).
use fee_lib::{CT_LEN, MAX_OVERRIDES, SHARE_PROOF_LEN, clamp_fee, eta_index_threshold, key_state,
              next_salt_threshold, point, process_batch_threshold};

fn main(
    pk_in_x: Field,
    pk_in_y: Field,
    pk_shares: [Field; 6],
    subset: u32,
    r_a: Field,
    r_b: Field,
    public_quote: u32,
    overrides: [Field; MAX_OVERRIDES * CT_LEN],
    share_proofs: [Field; MAX_OVERRIDES * SHARE_PROOF_LEN],
    vrf_word: Field,
    batch_id: Field,
    min_fee: u32,
    max_fee: u32,
    sigma_max: u32,
) -> pub (Field, u32, u32, Field, Field, Field) {
    let (active, base) = process_batch_threshold(pk_shares, subset, point(pk_in_x, pk_in_y), public_quote, overrides,
                                                 share_proofs, batch_id, min_fee, max_fee);
    let eff = clamp_fee(base, eta_index_threshold(vrf_word, batch_id, r_a, r_b, sigma_max), sigma_max, min_fee, max_fee);
    let salt_out = next_salt_threshold(r_a, r_b, batch_id);
    (key_state(active, salt_out), eff, base, active.x, active.y, salt_out)
}
