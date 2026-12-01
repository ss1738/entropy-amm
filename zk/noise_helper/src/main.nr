// Fixture helper: per-batch noise commitment poseidon2(r, member, batch_id).
use fee_lib::noise_commitment;

fn main(r: Field, member: u32, batch_id: Field) -> pub Field {
    noise_commitment(r, member, batch_id)
}
