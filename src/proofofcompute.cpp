// Copyright (c) 2026 The Inference Coin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <proofofcompute.h>

#include <crypto/common.h>
#include <crypto/sha256.h>
#include <hash.h>
#include <pow.h>
#include <primitives/block.h>
#include <sync.h>
#include <util/check.h>
#include <util/hasher.h>

#include <algorithm>
#include <unordered_map>
#include <vector>

namespace proofofcompute {
namespace {

/** TinyLM-0 weights, all int8 in [-32, 31], derived from a public SHA256 stream. */
struct Weights {
    int8_t embed[VOCAB][DIM];
    int8_t pos[CONTEXT][DIM];
    struct Layer {
        int8_t wq[DIM][DIM], wk[DIM][DIM], wv[DIM][DIM], wo[DIM][DIM];
        int8_t w1[FF][DIM];
        int8_t w2[DIM][FF];
    } layer[LAYERS];
};

class WeightStream
{
    uint32_t m_counter{0};
    unsigned char m_block[CSHA256::OUTPUT_SIZE];
    size_t m_used{CSHA256::OUTPUT_SIZE};

public:
    int8_t Next()
    {
        if (m_used == CSHA256::OUTPUT_SIZE) {
            static constexpr char TAG[] = "INFRC TinyLM-0 weights";
            unsigned char ctr[4];
            WriteLE32(ctr, m_counter++);
            CSHA256().Write(reinterpret_cast<const unsigned char*>(TAG), sizeof(TAG) - 1).Write(ctr, 4).Finalize(m_block);
            m_used = 0;
        }
        // Reinterpret as signed and shift arithmetically: range [-32, 31].
        return static_cast<int8_t>(static_cast<int8_t>(m_block[m_used++]) >> 2);
    }
};

const Weights& GetWeights()
{
    static const Weights* const weights = [] {
        auto* w = new Weights;
        WeightStream s;
        auto fill = [&](int8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = s.Next(); };
        fill(&w->embed[0][0], sizeof(w->embed));
        fill(&w->pos[0][0], sizeof(w->pos));
        for (auto& l : w->layer) {
            fill(&l.wq[0][0], sizeof(l.wq));
            fill(&l.wk[0][0], sizeof(l.wk));
            fill(&l.wv[0][0], sizeof(l.wv));
            fill(&l.wo[0][0], sizeof(l.wo));
            fill(&l.w1[0][0], sizeof(l.w1));
            fill(&l.w2[0][0], sizeof(l.w2));
        }
        return w;
    }();
    return *weights;
}

int64_t Clamp(int64_t v, int64_t lim) { return std::clamp(v, -lim, lim); }

/** Truncating division (C++ semantics); written out so the Python reference matches exactly. */
int64_t DivTrunc(int64_t a, int64_t b) { return a / b; }

template <int ROWS, int COLS>
void MatVec(const int8_t (&w)[ROWS][COLS], const int64_t* x, int64_t* out, int shift)
{
    for (int r = 0; r < ROWS; ++r) {
        int64_t acc = 0;
        for (int c = 0; c < COLS; ++c) acc += int64_t{w[r][c]} * x[c];
        out[r] = acc >> shift; // arithmetic shift (floor), defined since C++20
    }
}

uint64_t SplitMix64(uint64_t& state)
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/** Sampling noise for one generated position: 256 values in [0, 255]. */
void SampleNoise(const uint256& seed, int position, int64_t* noise)
{
    unsigned char buf[CSHA256::OUTPUT_SIZE];
    unsigned char p[4];
    WriteLE32(p, static_cast<uint32_t>(position));
    CSHA256().Write(seed.data(), seed.size()).Write(p, 4).Finalize(buf);
    uint64_t state = ReadLE64(buf);
    for (int v = 0; v < VOCAB; ++v) noise[v] = static_cast<int64_t>(SplitMix64(state) >> 56);
}

} // namespace

uint256 ModelId()
{
    static const uint256 id = [] {
        const Weights& w = GetWeights();
        uint256 out;
        CSHA256().Write(reinterpret_cast<const unsigned char*>(&w), sizeof(Weights)).Finalize(out.begin());
        return out;
    }();
    return id;
}

Prompt PromptFromSeed(const uint256& seed)
{
    static constexpr char TAG[] = "INFRC prompt";
    unsigned char buf[CSHA256::OUTPUT_SIZE];
    CSHA256().Write(reinterpret_cast<const unsigned char*>(TAG), sizeof(TAG) - 1).Write(seed.data(), seed.size()).Finalize(buf);
    Prompt prompt;
    std::copy_n(buf, PROMPT_TOKENS, prompt.begin());
    return prompt;
}

Output RunInference(const uint256& seed, const Prompt& prompt)
{
    const Weights& W = GetWeights();
    int64_t kcache[LAYERS][CONTEXT][DIM];
    int64_t vcache[LAYERS][CONTEXT][DIM];
    std::array<uint8_t, CONTEXT> tokens{};
    std::copy(prompt.begin(), prompt.end(), tokens.begin());
    Output output{};

    for (int t = 0; t < CONTEXT - 1; ++t) {
        int64_t x[DIM];
        for (int i = 0; i < DIM; ++i) x[i] = 4 * int64_t{W.embed[tokens[t]][i]} + 4 * int64_t{W.pos[t][i]};

        for (int l = 0; l < LAYERS; ++l) {
            const auto& L = W.layer[l];
            int64_t q[DIM], tmp[DIM];
            MatVec(L.wq, x, q, 6);
            MatVec(L.wk, x, kcache[l][t], 6);
            MatVec(L.wv, x, vcache[l][t], 6);
            for (int i = 0; i < DIM; ++i) {
                q[i] = Clamp(q[i], 127);
                kcache[l][t][i] = Clamp(kcache[l][t][i], 127);
                vcache[l][t][i] = Clamp(vcache[l][t][i], 127);
            }
            // Attention with a linear, integer-only weighting (no floating point anywhere).
            int64_t score[CONTEXT];
            int64_t best = INT64_MIN;
            for (int u = 0; u <= t; ++u) {
                int64_t s = 0;
                for (int i = 0; i < DIM; ++i) s += q[i] * kcache[l][u][i];
                score[u] = s >> 6;
                best = std::max(best, score[u]);
            }
            int64_t sumw = 0;
            for (int u = 0; u <= t; ++u) {
                score[u] = std::max<int64_t>(0, score[u] - best + 256);
                sumw += score[u];
            }
            int64_t att[DIM];
            for (int i = 0; i < DIM; ++i) {
                int64_t acc = 0;
                for (int u = 0; u <= t; ++u) acc += score[u] * vcache[l][u][i];
                att[i] = DivTrunc(acc, sumw);
            }
            MatVec(L.wo, att, tmp, 6);
            for (int i = 0; i < DIM; ++i) x[i] = Clamp(x[i] + tmp[i], 32767);
            // Feed-forward block.
            int64_t h[FF];
            MatVec(L.w1, x, h, 6);
            for (int f = 0; f < FF; ++f) h[f] = std::clamp<int64_t>(h[f], 0, 32767);
            MatVec(L.w2, h, tmp, 7);
            for (int i = 0; i < DIM; ++i) x[i] = Clamp(x[i] + tmp[i], 32767);
        }

        if (t + 1 < PROMPT_TOKENS) continue; // still reading the prompt

        // Next-token logits (tied embeddings) plus seeded sampling noise; ties go to the lowest token.
        int64_t logits[VOCAB];
        MatVec(W.embed, x, logits, 6);
        int64_t noise[VOCAB];
        SampleNoise(seed, t + 1, noise);
        int best_tok = 0;
        int64_t best_score = INT64_MIN;
        for (int v = 0; v < VOCAB; ++v) {
            const int64_t s = logits[v] + noise[v];
            if (s > best_score) {
                best_score = s;
                best_tok = v;
            }
        }
        tokens[t + 1] = static_cast<uint8_t>(best_tok);
        output[t + 1 - PROMPT_TOKENS] = static_cast<uint8_t>(best_tok);
    }
    return output;
}

uint256 ComputeTicketFromSeed(const uint256& seed)
{
    const Output output = RunInference(seed, PromptFromSeed(seed));
    uint256 output_hash;
    CSHA256().Write(output.data(), output.size()).Finalize(output_hash.begin());
    return (HashWriter{} << seed << output_hash).GetHash();
}

uint256 GetComputeTicket(const CBlockHeader& header)
{
    // Tickets are pure functions of the header hash, so caching is consensus-safe.
    static Mutex cache_mutex;
    static std::unordered_map<uint256, uint256, SaltedUint256Hasher> cache GUARDED_BY(cache_mutex);
    const uint256 seed = header.GetHash();
    {
        LOCK(cache_mutex);
        if (auto it = cache.find(seed); it != cache.end()) return it->second;
    }
    const uint256 ticket = ComputeTicketFromSeed(seed);
    LOCK(cache_mutex);
    if (cache.size() >= 100'000) cache.clear();
    cache.emplace(seed, ticket);
    return ticket;
}

} // namespace proofofcompute

bool CheckProofOfCompute(const CBlockHeader& header, const Consensus::Params& params)
{
    // Fuzzing explores validation logic, not inference; keep it fast and deterministic.
    if (EnableFuzzDeterminism()) return CheckProofOfWork(header.GetHash(), header.nBits, params);
    return CheckProofOfWork(proofofcompute::GetComputeTicket(header), header.nBits, params);
}
