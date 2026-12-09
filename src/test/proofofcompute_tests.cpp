// Copyright (c) 2026 The Inference Coin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <chainparams.h>
#include <pow.h>
#include <primitives/block.h>
#include <proofofcompute.h>
#include <test/util/setup_common.h>
#include <util/chaintype.h>

#include <boost/test/unit_test.hpp>

#include <arith_uint256.h>
#include <atomic>
#include <chrono>
#include <limits>
#include <thread>
#include <vector>
#include <cstdlib>
#include <iostream>

using namespace proofofcompute;

BOOST_FIXTURE_TEST_SUITE(proofofcompute_tests, BasicTestingSetup)

// Expected values come from the independent Python reference implementation
// (test/functional/test_framework/proofofcompute.py). If either side changes,
// these tests fail: the two implementations must agree bit for bit.
BOOST_AUTO_TEST_CASE(model_matches_python_reference)
{
    BOOST_CHECK_EQUAL(ModelId().GetHex(), "44ac3d1d609e72edc2d276c901b68fde5c96bf1ced2d4cecb928f924f74cfe86");
    const uint256 seed{};
    const Output out = RunInference(seed, PromptFromSeed(seed));
    const Output expected{213, 213, 213, 213, 213, 216, 213, 213, 213, 84, 84, 51, 51, 1, 1, 85};
    BOOST_CHECK(out == expected);
    BOOST_CHECK_EQUAL(ComputeTicketFromSeed(seed).GetHex(), "f280b52e542740667a08feba2f2568e6e56cb68bf56921af33b1d0366977b769");
}

BOOST_AUTO_TEST_CASE(inference_is_deterministic_and_seed_dependent)
{
    const uint256 a{"0000000000000000000000000000000000000000000000000000000000000001"};
    const uint256 b{"0000000000000000000000000000000000000000000000000000000000000002"};
    BOOST_CHECK(RunInference(a, PromptFromSeed(a)) == RunInference(a, PromptFromSeed(a)));
    BOOST_CHECK(ComputeTicketFromSeed(a) != ComputeTicketFromSeed(b));
}

BOOST_AUTO_TEST_CASE(ticket_differs_from_header_hash)
{
    // Grinding the header hash alone must not satisfy the target: the ticket is a
    // different value that only an inference run can produce.
    CBlockHeader header;
    header.nBits = 0x207fffff;
    for (header.nNonce = 0; header.nNonce < 32; ++header.nNonce) {
        BOOST_CHECK(GetComputeTicket(header) != header.GetHash());
    }
}

BOOST_AUTO_TEST_CASE(genesis_blocks_satisfy_proof_of_compute)
{
    for (const auto chain : {ChainType::MAIN, ChainType::REGTEST}) {
        const auto params = CreateChainParams(*m_node.args, chain);
        BOOST_CHECK(CheckProofOfCompute(params->GenesisBlock(), params->GetConsensus()));
    }
}

BOOST_AUTO_TEST_CASE(ticket_rate)
{
    if (!std::getenv("INFRC_BENCH")) return;
    const auto start = std::chrono::steady_clock::now();
    uint256 seed{};
    for (int i = 0; i < 5000; ++i) seed = ComputeTicketFromSeed(seed);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "tickets/sec=" << 5000 / secs << std::endl;
}

// Development helper: INFRC_MINE_GENESIS=1 test_bitcoin -t proofofcompute_tests/mine_main_genesis
// Grinds the mainnet genesis nonce on every core and prints the values to pin in chainparams.
BOOST_AUTO_TEST_CASE(mine_main_genesis)
{
    if (!std::getenv("INFRC_MINE_GENESIS")) return;
    const auto params = CreateChainParams(*m_node.args, ChainType::MAIN);
    const CBlockHeader base = params->GenesisBlock();
    const auto target = DeriveTarget(base.nBits, params->GetConsensus().powLimit);
    BOOST_REQUIRE(target);
    std::atomic<bool> found{false};
    std::atomic<uint32_t> winner{0};
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            CBlockHeader h = base;
            for (uint64_t n = t; n <= std::numeric_limits<uint32_t>::max() && !found; n += threads) {
                h.nNonce = static_cast<uint32_t>(n);
                if (UintToArith256(ComputeTicketFromSeed(h.GetHash())) <= *target && !found.exchange(true)) winner = h.nNonce;
            }
        });
    }
    for (auto& th : pool) th.join();
    CBlockHeader header = base;
    header.nNonce = winner;
    BOOST_CHECK(CheckProofOfCompute(header, params->GetConsensus()));
    std::cout << "main genesis nonce=" << header.nNonce << " hash=" << header.GetHash().GetHex()
              << " merkle=" << header.hashMerkleRoot.GetHex() << std::endl;
}

BOOST_AUTO_TEST_SUITE_END()
