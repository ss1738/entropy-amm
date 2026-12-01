// Fixture helper: public key and key-state commitment for a key and salt.
use fee_lib::{key_state, pubkey};

fn main(sk: Field, salt: Field) -> pub (Field, Field, Field) {
    let pk = pubkey(sk);
    (pk.x, pk.y, key_state(pk, salt))
}
