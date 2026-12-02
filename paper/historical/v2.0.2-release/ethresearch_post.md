Category: Economics (or Applications)

# The receipt-freeness barrier: hiding quotes doesn't stop RL market makers from colluding

I ran an experiment on a narrow question. When autonomous agents set AMM fees, can the mechanism itself make tacit collusion fail? Q-learning agents that compete on price are known to learn supra-competitive prices without communicating (Calvano et al., AER 2020). I wanted to know which on-chain designs actually break that, and which only look like they do.

Before building anything, I fixed pass/fail gates. A design had to bring a collusion index to 0.20 or below and raise retail welfare at p < 0.01. Most designs failed. The failures are the interesting part.

## Setup, and what it is not

- Tabular Q-learning, two fee-setting agents, 20 seeds per configuration.
- Two environments: the logit pricing game from Calvano et al., and a stylized constant-product AMM with loss-versus-rebalancing and liquidity that enters and exits on returns. The AMM is not calibrated to any real pool.
- Collusion is measured on posted fees, against the Nash and monopoly fees of the perturbed game itself. A profit-based index misleads here. Noise destroys profit whether or not agents collude, and it also shifts the competitive fee.

These are results about learning agents in a simulation, not about live markets.

## What failed

- **Noise on public quotes.** If quotes are readable on-chain, agents condition on each other's quotes directly. Execution noise only adds variance.
- **Randomized routing.** A routing temperature is a demand elasticity. Raising it raises the competitive fee and hurts traders.
- **Batched clearing.** It looked decisive at a 5% per-block discount. That rate has no economic basis. At a per-block discount of 0.999, converged learners collude again (Φ = 0.445) and punish deviations.

## The barrier

Hiding quotes with commit-reveal, plus fee noise, did suppress collusion. But a commitment can always be opened by whoever made it. When I gave agents an optional "publish my quote" action, they learned to use it, and collusion came back: Φ = 0.796 in the logit game and 0.802 in the AMM.

Secrecy is not enough. What is needed is receipt-freeness: an agent must be unable to prove what it did. That is the vote-buying problem from e-voting.

## A fix, with a caveat on how I got there

I used MACI-style encrypted overrides. The fee setter can silently replace its public quote and rotate its signing key, so any disclosed message might already be stale. Disclosure becomes cheap talk.

At the training horizon I had fixed in advance, this removed punishment but left collusion above the gate. I then trained 10x longer, after seeing that failure. With that horizon, 70% of logit and 95% of AMM sessions converged, and Φ fell to 0.082 (logit) and 0.097 (AMM). Messages carried at most 0.076 bits about the executed fee, and AMM retail surplus rose from 0.578 to 1.452. The paper reports both horizons.

## Implementation

**v1.0.0.** A self-contained Foundry AMM with 4-block batches, plus a Noir circuit proved with Barretenberg UltraHonk. The circuit decrypts the on-chain override queue, checks Schnorr signatures under the fee setter's current key, and applies hidden noise. The coordinator cannot choose the fee. Size: 15,155 gates, about 78 ms to prove, 2.42M gas to verify.

Building it exposed a leak in the obvious design. Deriving the noise from the public VRF word alone lets anyone subtract it and recover the base fee; a test does so in every one of 2,000 trials. The noise is now seeded with a committed coordinator secret, and the derivation is proved in zero knowledge.

**v2.0.0.** This replaces the single coordinator key with a 2-of-3 committee on Grumpkin:

- a joint-Feldman DKG;
- partial decryptions with DLEQ proofs, verified inside the circuit;
- noise from two members' secrets, committed on-chain before the batch closes.

The circuit grows to 40,965 gates, with 142 ms median proving and 2.56M verification gas. A single member holding its own share decrypted 0 of 36 test ciphertexts. Its best guess at the base fee was right 3.08% of the time, against a chance rate of 3.45%. On Base at 0.006 gwei, a batch costs $0.032 to $0.049, or $0.0019 per swap in a 64-swap batch.

## What is not solved

- **The prover still sees the batch witness in plaintext.** The threshold committee removes the standing single key, but whoever generates a batch's SNARK knows that batch's decrypted overrides and noise. Fixing this needs collaborative proving (a co-SNARK) or a TEE prover.
- **Unaudited.** The contracts and circuit are research code.
- **The override queue has 4 slots.** A non-refundable bond prices queue stuffing but does not prevent it. Override senders are also visible without relayers.
- **Only tabular learners.** A belief-filtering adversary I built never reached its target collusion level on held-out seeds. Whether stronger learners re-collude is open.

## What I would like feedback on

1. For a batch statement like this (threshold ECDH, signature checks, a small state machine), is a co-SNARK such as collaborative UltraHonk proving practical, or is a TEE prover the realistic option?
2. Does the receipt-freeness framing hold, or is there a disclosure channel I am missing (for example, side payments or off-chain attestations)?
3. Which parts of the AMM model would you change first to make the collusion results more credible?

I'm also looking for an arXiv endorser in cs.GT or cs.CR for the paper.

Code, paper and every script that generates the numbers: https://github.com/ss1738/entropy-amm
