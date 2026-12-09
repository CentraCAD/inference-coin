#!/usr/bin/env python3
# Copyright (c) 2026 The Inference Coin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Independent Python reference implementation of Proof of Compute (TinyLM-0).

This mirrors src/proofofcompute.cpp exactly, using only integer arithmetic, so the
two implementations must agree bit for bit. It is used by the functional test
framework to mine blocks and serves as a second, readable specification.
"""
import hashlib
import struct

VOCAB = 256
DIM = 32
FF = 64
LAYERS = 2
PROMPT_TOKENS = 8
OUTPUT_TOKENS = 16
CONTEXT = PROMPT_TOKENS + OUTPUT_TOKENS
MASK64 = (1 << 64) - 1


def _sha256(b):
    return hashlib.sha256(b).digest()


def _weight_stream():
    counter = 0
    while True:
        block = _sha256(b"INFRC TinyLM-0 weights" + struct.pack("<I", counter))
        counter += 1
        for byte in block:
            signed = byte - 256 if byte > 127 else byte
            yield signed >> 2  # arithmetic shift, range [-32, 31]


def _matrix(stream, rows, cols):
    return [[next(stream) for _ in range(cols)] for _ in range(rows)]


class _Weights:
    def __init__(self):
        s = _weight_stream()
        self.embed = _matrix(s, VOCAB, DIM)
        self.pos = _matrix(s, CONTEXT, DIM)
        self.layers = []
        for _ in range(LAYERS):
            self.layers.append({
                "wq": _matrix(s, DIM, DIM), "wk": _matrix(s, DIM, DIM),
                "wv": _matrix(s, DIM, DIM), "wo": _matrix(s, DIM, DIM),
                "w1": _matrix(s, FF, DIM), "w2": _matrix(s, DIM, FF),
            })

    def serialize(self):
        out = bytearray()

        def add(m):
            for row in m:
                out.extend(v & 0xff for v in row)
        add(self.embed)
        add(self.pos)
        for layer in self.layers:
            for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
                add(layer[name])
        return bytes(out)


_WEIGHTS = None


def weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = _Weights()
    return _WEIGHTS


def model_id():
    """SHA256 of the weights, as raw bytes in the same order as the C++ struct."""
    return _sha256(weights().serialize())


def _clamp(v, lim):
    return max(-lim, min(lim, v))


def _div_trunc(a, b):
    """C++ integer division truncates toward zero; Python's // floors."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _matvec(w, x, shift):
    return [sum(wi * xi for wi, xi in zip(row, x)) >> shift for row in w]


def _splitmix64(state):
    state = (state + 0x9e3779b97f4a7c15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK64
    return state, z ^ (z >> 31)


def _sample_noise(seed, position):
    state = struct.unpack("<Q", _sha256(seed + struct.pack("<I", position))[:8])[0]
    noise = []
    for _ in range(VOCAB):
        state, r = _splitmix64(state)
        noise.append(r >> 56)
    return noise


def prompt_from_seed(seed):
    return list(_sha256(b"INFRC prompt" + seed)[:PROMPT_TOKENS])


def run_inference(seed, prompt):
    """seed: 32 raw bytes (internal byte order of the header hash)."""
    W = weights()
    kcache = [[None] * CONTEXT for _ in range(LAYERS)]
    vcache = [[None] * CONTEXT for _ in range(LAYERS)]
    tokens = list(prompt) + [0] * OUTPUT_TOKENS
    output = []
    for t in range(CONTEXT - 1):
        x = [4 * e + 4 * p for e, p in zip(W.embed[tokens[t]], W.pos[t])]
        for li, L in enumerate(W.layers):
            q = [_clamp(v, 127) for v in _matvec(L["wq"], x, 6)]
            kcache[li][t] = [_clamp(v, 127) for v in _matvec(L["wk"], x, 6)]
            vcache[li][t] = [_clamp(v, 127) for v in _matvec(L["wv"], x, 6)]
            scores = [sum(a * b for a, b in zip(q, kcache[li][u])) >> 6 for u in range(t + 1)]
            best = max(scores)
            scores = [max(0, s - best + 256) for s in scores]
            sumw = sum(scores)
            att = [_div_trunc(sum(scores[u] * vcache[li][u][i] for u in range(t + 1)), sumw) for i in range(DIM)]
            tmp = _matvec(L["wo"], att, 6)
            x = [_clamp(a + b, 32767) for a, b in zip(x, tmp)]
            h = [max(0, min(32767, v)) for v in _matvec(L["w1"], x, 6)]
            tmp = _matvec(L["w2"], h, 7)
            x = [_clamp(a + b, 32767) for a, b in zip(x, tmp)]
        if t + 1 < PROMPT_TOKENS:
            continue
        logits = _matvec(W.embed, x, 6)
        noise = _sample_noise(seed, t + 1)
        best_tok, best_score = 0, None
        for v in range(VOCAB):
            s = logits[v] + noise[v]
            if best_score is None or s > best_score:
                best_tok, best_score = v, s
        tokens[t + 1] = best_tok
        output.append(best_tok)
    return output


def ticket_from_seed(seed):
    """Return the ticket as raw 32 bytes (internal order). seed: header hash bytes (internal order)."""
    output = run_inference(seed, prompt_from_seed(seed))
    output_hash = _sha256(bytes(output))
    return _sha256(_sha256(seed + output_hash))


def ticket_int(header_bytes):
    """Ticket as an integer comparable to the target, from an 80-byte serialized header."""
    seed = _sha256(_sha256(header_bytes))
    return int.from_bytes(ticket_from_seed(seed), "little")
