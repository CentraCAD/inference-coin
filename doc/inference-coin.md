# Inference Coin (INFRC)

Inference Coin is Bitcoin Core with one consensus change: the work that secures the
chain is AI inference instead of SHA-256 hashing. Monetary policy, transactions,
scripts and networking are Bitcoin's, unchanged.

## Status: prototype

| Area | State |
| --- | --- |
| Work function | `src/proofofcompute.{h,cpp}`: one mining attempt (ticket) = one deterministic inference run of TinyLM-0, an integer-only transformer. `ticket = SHA256d(header_hash ‖ SHA256(output))` must be ≤ target. |
| Reference implementation | `test/functional/test_framework/proofofcompute.py`, an independent Python version; unit tests pin both to the same outputs. |
| Regtest | Fully working: mine, send, and validate blocks; headers whose plain hash meets the target but whose ticket does not are rejected (`high-hash`). |
| Mainnet | Parameters rebranded (INFRC unit, port 8433, `infrc` bech32 prefix, minimum difficulty 2^23 tickets). A prototype genesis is mined and pinned; it is re-mined at launch once the work function is final. |
| Unit tests | 141 of 159 suites pass. Remaining failures are Bitcoin mainnet test vectors (addresses, keys, ports, magic bytes), assumeutxo snapshot hashes and testnet4, which need regenerating for INFRC. |
| Next | Proof of Served Inference (whitepaper v0.2): only paid customer jobs earn mining weight, part of every fee is burned, so miners cannot profit from self-generated prompts. It replaces the TinyLM-0 work function. |

## Try it

```sh
cmake -B build -DBUILD_GUI=OFF -DENABLE_IPC=OFF
cmake --build build -j$(nproc) --target bitcoind bitcoin-cli test_bitcoin
build/bin/test_bitcoin -t proofofcompute_tests
build/bin/bitcoind -regtest -daemon
build/bin/bitcoin-cli -regtest createwallet miner
build/bin/bitcoin-cli -regtest generatetoaddress 101 $(build/bin/bitcoin-cli -regtest getnewaddress)
build/bin/bitcoin-cli -regtest getbalance   # 50.00000000
```
