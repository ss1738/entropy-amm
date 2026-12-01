// Attack-test helper: decrypts a ciphertext's 7 payload fields with an ARBITRARY candidate shared point
// (e.g. what a single compromised member could compute), so mpc/ can measure whether that succeeds.
use fee_lib::{keystream, point};

fn main(shared_x: Field, shared_y: Field, payload: [Field; 7]) -> pub [Field; 7] {
    let shared = point(shared_x, shared_y);
    let mut m: [Field; 7] = [0; 7];
    for j in 0..7 {
        m[j] = payload[j] - keystream(shared, j);
    }
    m
}
