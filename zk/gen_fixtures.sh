#!/usr/bin/env bash
# Regenerate the EntropyAMM ZK fixtures and Solidity verifier.
# Requires nargo 1.0.0 and bb 6.0.0 (noirup; bbup resolves bb from the nargo version).
# Proofs are zero-knowledge (blinded), so bytes differ per run; any run yields valid fixtures.
set -euo pipefail
export PATH="$HOME/.nargo/bin:$HOME/.bb:$PATH"
cd "$(dirname "$0")"
FIX=../contracts/test/fixtures

VRF_WORD="0x0b7e4a19c3d58f2e6a1b9c0d7e3f45a8b2c6d9e0f1a3b5c7d9e2f4a6b8c0d1e3"  # < BN254 r
BATCH_ID=1; BASE_FEE=30; MIN_FEE=1; MAX_FEE=200; SIGMA=14
# TEST-ONLY coordinator secrets, derived from public labels (they protect nothing): first 62 hex chars of
# sha256(label), i.e. 248 bits, always below the BN254 scalar field modulus.
test_secret() { printf '0x%s' "$(printf '%s' "$1" | shasum -a 256 | cut -c1-62)"; }
SECRET_OK="$(test_secret "entropy-amm fixture: coordinator A")"
SECRET_WRONG="$(test_secret "entropy-amm fixture: coordinator B")"

nargo compile --workspace >/dev/null

helper() {  # $1 = secret -> prints "commitment effective"
  cat > fee_helper/Prover.toml <<TOML
base_fee = "$BASE_FEE"
coordinator_secret = "$1"
vrf_word = "$VRF_WORD"
batch_id = "$BATCH_ID"
min_fee = "$MIN_FEE"
max_fee = "$MAX_FEE"
sigma_max = "$SIGMA"
TOML
  nargo execute --package fee_helper | sed -n 's/.*Circuit output: (\(0x[0-9a-f]*\), \([0-9]*\)).*/\1 \2/p'
}

prove() {  # $1 = name, $2 = secret
  read -r COMMIT EFF < <(helper "$2")
  cat > batch_fee/Prover.toml <<TOML
base_fee = "$BASE_FEE"
coordinator_secret = "$2"
secret_commitment = "$COMMIT"
vrf_word = "$VRF_WORD"
batch_id = "$BATCH_ID"
effective_fee = "$EFF"
min_fee = "$MIN_FEE"
max_fee = "$MAX_FEE"
sigma_max = "$SIGMA"
TOML
  nargo execute --package batch_fee >/dev/null
  mkdir -p "out/$1" "$FIX/$1"
  bb prove -b target/batch_fee.json -w target/batch_fee.gz -o "out/$1" --write_vk -t evm >/dev/null
  bb verify -k "out/$1/vk" -p "out/$1/proof" -i "out/$1/public_inputs" -t evm >/dev/null
  cp "out/$1/proof" "out/$1/public_inputs" "$FIX/$1/"
  printf '{"commitment":"%s","effective_fee":%s,"vrf_word":"%s","batch_id":%s}\n' \
    "$COMMIT" "$EFF" "$VRF_WORD" "$BATCH_ID" > "$FIX/$1/meta.json"
  echo "$1: commitment=$COMMIT effective_fee=$EFF proof=$(wc -c < "out/$1/proof")B (verified natively)"
}

prove valid "$SECRET_OK"
prove wrong_secret "$SECRET_WRONG"
bb write_solidity_verifier -k out/valid/vk -o ../contracts/src/verifiers/HonkVerifier.sol -t evm >/dev/null
cmp -s out/valid/vk out/wrong_secret/vk && echo "vk identical across witnesses (circuit-only): OK"
echo "verifier written to contracts/src/verifiers/HonkVerifier.sol"
