// Attack-test helper: 64 threshold-eta evaluations per call.
use fee_lib::eta_index_threshold;

fn main(vrf: [Field; 64], batch: [Field; 64], ra: [Field; 64], rb: [Field; 64], sigma: u32) -> pub [u32; 64] {
    let mut out: [u32; 64] = [0; 64];
    for i in 0..64 {
        out[i] = eta_index_threshold(vrf[i], batch[i], ra[i], rb[i], sigma);
    }
    out
}
