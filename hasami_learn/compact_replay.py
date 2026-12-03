"""Lossless per-field replay rows with bounded decoding and no pickle.

Binary fields use packed bits after a byte-for-byte reconstruction check.
Other fields retain their declared dtype and use zlib only when it saves bytes.
This covers fractional planes and arbitrary policies without encoder assumptions.
"""

from math import prod
import sys
import zlib

import numpy as np


class CompactField:
    def __init__(self, capacity, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        if self.dtype.hasobject:
            raise ValueError("compact replay requires a non-object dtype")
        self.width = prod(self.shape)
        self.raw_bytes = self.width * self.dtype.itemsize
        self.rows = [None] * capacity
        self.payload_bytes = 0
        self.object_bytes = 0

    def encode(self, value):
        array = np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype=self.dtype), self.shape))
        raw = array.tobytes()
        if self.width > 16 and np.all((array == 0) | (array == 1)):
            bits = np.packbits(array.reshape(-1).astype(np.uint8))
            restored = np.unpackbits(bits, count=self.width).astype(self.dtype)
            if restored.tobytes() == raw:
                return b"b" + bits.tobytes()
        compressed = zlib.compress(raw, level=1) if len(raw) > 64 else raw
        return b"z" + compressed if len(compressed) < len(raw) else b"r" + raw

    def decode(self, row):
        if row is None:
            return np.zeros(self.shape, self.dtype)
        tag, body = row[:1], row[1:]
        if tag == b"b":
            if len(body) != (self.width + 7) // 8:
                raise ValueError("invalid compact binary row length")
            return np.unpackbits(np.frombuffer(body, np.uint8), count=self.width).astype(self.dtype).reshape(self.shape)
        if tag == b"z":
            decoder = zlib.decompressobj()
            body = decoder.decompress(body, self.raw_bytes + 1)
            if not decoder.eof or decoder.unused_data:
                raise ValueError("invalid compact compressed row")
        elif tag != b"r":
            raise ValueError("unknown compact row codec")
        if len(body) != self.raw_bytes:
            raise ValueError("invalid compact row size")
        return np.frombuffer(body, self.dtype).reshape(self.shape)

    def put(self, index, row):
        previous = self.rows[index]
        self.payload_bytes += len(row) - (len(previous) if previous is not None else 0)
        self.object_bytes += sys.getsizeof(row) - (sys.getsizeof(previous) if previous is not None else 0)
        self.rows[index] = row

    def take(self, indices):
        result = np.empty((len(indices), *self.shape), self.dtype)
        for offset, index in enumerate(indices):
            result[offset] = self.decode(self.rows[index])
        return result

    def nbytes(self):
        return sys.getsizeof(self.rows) + self.object_bytes

    def archive(self, count):
        rows = self.rows[:count]
        offsets = np.zeros(count + 1, np.int64)
        offsets[1:] = np.cumsum([len(row) for row in rows], dtype=np.int64)
        return np.frombuffer(b"".join(rows), np.uint8), offsets

    def restore(self, payload, offsets, count, indices):
        if (payload.dtype != np.uint8 or payload.ndim != 1 or offsets.ndim != 1
                or offsets.dtype != np.int64 or len(offsets) != count + 1
                or offsets[0] != 0 or offsets[-1] != len(payload)
                or np.any(np.diff(offsets) <= 0)):
            raise ValueError("invalid compact replay offsets")
        for destination, index in enumerate(indices):
            row = payload[offsets[index]:offsets[index + 1]].tobytes()
            self.decode(row)
            self.put(destination, row)
