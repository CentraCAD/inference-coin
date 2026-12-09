// Copyright (c) 2026 The Inference Coin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_PROOFOFCOMPUTE_H
#define BITCOIN_PROOFOFCOMPUTE_H

#include <uint256.h>

#include <array>
#include <cstdint>

class CBlockHeader;
namespace Consensus { struct Params; }

/**
 * Proof of Compute (Inference Coin's replacement for hash-only proof of work).
 *
 * One mining attempt ("ticket") is one full, deterministic inference run of the
 * canonical model:
 *
 *   seed    = header hash (covers prev block, merkle root, time, bits, nonce)
 *   prompt  = derived from the seed (public-good job; paid jobs come later)
 *   output  = canonical model generates COMPUTE_OUTPUT_TOKENS tokens,
 *             sampling noise drawn from the seed
 *   ticket  = SHA256d(seed || SHA256(output))
 *
 * A block is valid when ticket <= target(nBits). The ticket cannot be known
 * without running the model, and the model cannot run before the header (and
 * therefore the previous block) exists. The header stays 80 bytes, so any node,
 * including a headers-only client, can verify a header by re-running one inference.
 *
 * The canonical model here is TinyLM-0: an integer-only, fully deterministic
 * transformer used for the prototype network. It exists to prove the consensus
 * mechanism end to end; it will be replaced by a production open-weights model.
 */
namespace proofofcompute {

static constexpr int VOCAB = 256;
static constexpr int DIM = 32;
static constexpr int FF = 64;
static constexpr int LAYERS = 2;
static constexpr int PROMPT_TOKENS = 8;
static constexpr int OUTPUT_TOKENS = 16;
static constexpr int CONTEXT = PROMPT_TOKENS + OUTPUT_TOKENS;

using Prompt = std::array<uint8_t, PROMPT_TOKENS>;
using Output = std::array<uint8_t, OUTPUT_TOKENS>;

/** SHA256 of the canonical model's weights; pins the model in consensus. */
uint256 ModelId();

/** The public-good prompt selected by a seed. */
Prompt PromptFromSeed(const uint256& seed);

/** Run the canonical model: deterministic integer inference. */
Output RunInference(const uint256& seed, const Prompt& prompt);

/** Compute the ticket for a header (runs one inference; cached by header hash). */
uint256 GetComputeTicket(const CBlockHeader& header);

/** Ticket from a header hash alone (no cache). */
uint256 ComputeTicketFromSeed(const uint256& seed);

} // namespace proofofcompute

/** Check whether a block header satisfies Proof of Compute at its claimed difficulty. */
bool CheckProofOfCompute(const CBlockHeader& header, const Consensus::Params& params);

#endif // BITCOIN_PROOFOFCOMPUTE_H
