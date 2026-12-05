"""Scoped readout owners and byte-metered aligned parity queries, in-process replay.

This models serialized application payloads, not network timing or a security
sandbox. Data residency is an explicit input assumption. No target state enters.
"""

import hashlib
import struct
import zlib

import numpy as np

from .bitstring_fit import local_counts

HEADER = struct.Struct("<BBIHHH")  # version, owner, query, pattern, first row, rows


def compact(payload):
    compressed = zlib.compress(payload, 9)
    return b"Z" + compressed if len(compressed) < len(payload) else b"R" + payload


def expand(payload):
    if payload[:1] == b"Z":
        return zlib.decompress(payload[1:])
    if payload[:1] == b"R":
        return payload[1:]
    raise ValueError("Unknown payload codec")


class WireMeter:
    def __init__(self):
        self.data = bytearray()
        self.entries = []

    def add(self, kind, owner, payload, **metadata):
        payload = bytes(payload)
        self.entries.append({"kind": kind, "owner": int(owner), "offset": len(self.data),
                             "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                             **metadata})
        self.data.extend(payload)
        return payload

    @property
    def total(self):
        return len(self.data)


class RegionalOwner:
    def __init__(self, number, first, bits, axes):
        self.number, self.first = number, first
        self.__bits = np.array(bits, dtype=np.uint8, copy=True)
        self.__axes = np.array(axes, dtype=np.uint8, copy=True)
        self.width = self.__bits.shape[-1]

    def parity(self, request):
        version, owner, query, pattern, first, rows = HEADER.unpack(request[:HEADER.size])
        if version != 1 or owner != self.number or first + rows > self.__bits.shape[1]:
            raise ValueError("Invalid regional query header")
        encoded = np.unpackbits(np.frombuffer(request[HEADER.size:], dtype=np.uint8))
        if len(encoded) % 2:
            raise ValueError("Invalid word encoding")
        word = encoded.reshape(-1, 2) @ np.array([2, 1])
        word = word[self.first:self.first + self.width]
        active = np.flatnonzero(word)
        if not len(active) or np.any(self.__axes[pattern, active] != word[active] - 1):
            raise ValueError("Question is unavailable in the measured basis")
        selected = self.__bits[pattern, first:first + rows][:, active]
        parity = np.bitwise_xor.reduce(selected, axis=1)
        return HEADER.pack(1, owner, query, pattern, first, rows) + np.packbits(parity).tobytes()

    def halo(self, width):
        return compact(np.packbits(self.__bits[:, :, :width].reshape(-1)).tobytes())

    def count_packet(self, axes, halo=None, halo_width=0):
        data = self.__bits
        if halo is not None:
            bits = np.unpackbits(np.frombuffer(expand(halo), dtype=np.uint8))
            bits = bits[:np.prod(data.shape[:2]) * halo_width].reshape(*data.shape[:2], halo_width)
            data = np.concatenate((data, bits), axis=-1)
        counts = local_counts(data, axes[:, self.first:self.first + data.shape[-1]], 4)
        counts = counts[:self.width].astype("<u2")
        return struct.pack("<HH", self.first, len(counts)) + compact(counts.tobytes())


class QueryBoard:
    def __init__(self, axes, bits, *, region_width=8, rows=1024):
        axes, bits = np.asarray(axes), np.asarray(bits)
        if (bits.ndim != 3 or axes.shape != (bits.shape[0], bits.shape[-1])
                or bits.dtype.kind not in "biu" or not np.isin(bits, [0, 1]).all()
                or not np.isin(axes, [0, 1, 2]).all() or bits.shape[-1] % region_width
                or not 1 <= rows <= min(65535, bits.shape[1])):
            raise ValueError("Invalid regional readout records")
        self.axes, self.n, self.rows = axes.copy(), bits.shape[-1], rows
        self.wire, self.cache = WireMeter(), {}
        self.owners = [RegionalOwner(i, first, bits[:, :, first:first + region_width],
                                    axes[:, first:first + region_width])
                       for i, first in enumerate(range(0, self.n, region_width))]

    def pattern(self, word):
        word = np.asarray(word)
        if word.shape != (self.n,) or not np.isin(word, [0, 1, 2, 3]).all() or not word.any():
            raise ValueError("Invalid observable")
        active = word > 0
        compatible = np.flatnonzero(np.all(self.axes[:, active] == word[active] - 1, axis=1))
        if not len(compatible):
            raise ValueError("Observable not covered by measured patterns")
        return int(compatible[0])

    def _key(self, owner, word, pattern):
        return (owner.number, tuple(word[owner.first:owner.first + owner.width]), pattern, 0, self.rows)

    def cost(self, word, *, grouped=False):
        pattern = self.pattern(word)
        k = sum(np.any(word[owner.first:owner.first + owner.width]) for owner in self.owners)
        evidence = 8 + 2 * 2**k if grouped else 12
        return evidence + sum(2 * HEADER.size + (2 * self.n + 7) // 8 + (self.rows + 7) // 8
                        for owner in self.owners
                        if np.any(word[owner.first:owner.first + owner.width])
                        and self._key(owner, word, pattern) not in self.cache)

    def ask(self, word, query_id, *, grouped=False):
        word = np.asarray(word, dtype=np.uint8)
        pattern, joint = self.pattern(word), np.zeros(self.rows, dtype=np.uint8)
        packed_word = np.packbits(((word[:, None] >> np.array([1, 0])) & 1).reshape(-1)).tobytes()
        before = self.wire.total
        expected = self.cost(word, grouped=grouped)
        for owner in self.owners:
            if not np.any(word[owner.first:owner.first + owner.width]):
                continue
            key = self._key(owner, word, pattern)
            if key not in self.cache:
                header = HEADER.pack(1, owner.number, query_id, pattern, 0, self.rows)
                request = self.wire.add("query_request", owner.number, header + packed_word, query=query_id)
                response = self.wire.add("parity_response", owner.number, owner.parity(request), query=query_id)
                if response[:HEADER.size] != header:
                    raise ValueError("Misaligned parity response")
                self.cache[key] = np.unpackbits(np.frombuffer(response[HEADER.size:], dtype=np.uint8))[:self.rows]
            joint = (joint * 2 + self.cache[key]) if grouped else (joint ^ self.cache[key])
        if grouped:
            k = sum(np.any(word[owner.first:owner.first + owner.width]) for owner in self.owners)
            counts = np.bincount(joint, minlength=2**k).astype(np.int64)
            evidence = struct.pack("<IHH", query_id, k, self.rows) + counts.astype("<u2").tobytes()
        else:
            counts = np.array([np.count_nonzero(joint == 0), np.count_nonzero(joint == 1)], dtype=np.int64)
            evidence = struct.pack("<III", query_id, *counts)
        self.wire.add("board_evidence", -1, evidence, query=query_id)
        if self.wire.total - before != expected:
            raise AssertionError("Wire cost prediction differs from actual serialization")
        return counts

    def deliver_local_counts(self):
        result = np.zeros((self.n - 3, 81, 16), dtype=np.int64)
        for i, owner in enumerate(self.owners):
            halo = None
            if i + 1 < len(self.owners):
                halo = self.wire.add("halo_transfer", i, self.owners[i + 1].halo(3))
            packet = self.wire.add("local_count_table", i, owner.count_packet(self.axes, halo, 3))
            first, count = struct.unpack("<HH", packet[:4])
            values = np.frombuffer(expand(packet[4:]), dtype="<u2").reshape(count, 81, 16)
            result[first:first + count] = values
        return result


def question_dictionary(axes, *, seed=20261109):
    axes = np.asarray(axes)
    n = axes.shape[1]
    rng = np.random.default_rng(seed)
    words, seen = [], set()
    for span in (5, 8, 12, 16, 24, 32):
        added = 0
        while added < 64:
            first = int(rng.integers(n - span + 1))
            if first // 8 == (first + span - 1) // 8:
                continue
            word = np.zeros(n, dtype=np.uint8)
            pattern = axes[rng.integers(len(axes))]
            word[first:first + span] = pattern[first:first + span] + 1
            key = bytes(word)
            if key not in seen:
                words.append(word)
                seen.add(key)
                added += 1
    while len(words) < 512:
        first, last = np.sort(rng.choice(n, 2, replace=False))
        if first // 8 == last // 8:
            continue
        word = np.zeros(n, dtype=np.uint8)
        pattern = axes[rng.integers(len(axes))]
        word[[first, last]] = pattern[[first, last]] + 1
        key = bytes(word)
        if key not in seen:
            words.append(word)
            seen.add(key)
    return np.array(words)[rng.permutation(len(words))]
