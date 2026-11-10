"""Messages between the trainer's process and the simulator's processes: a JSON header and raw array bytes.

The two sides run different Python environments (the simulator pins an old numerical stack), so nothing is pickled:
a message is a 4-byte length, a JSON header, and the arrays the header lists, as bytes.
"""

import json
import struct

import numpy as np


def send(stream, header: dict, arrays: dict | None = None) -> None:
    arrays = arrays or {}
    blobs = []
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        blobs.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})
    head = json.dumps({**header, "_arrays": blobs}).encode()
    stream.write(struct.pack("<I", len(head)))
    stream.write(head)
    for a in arrays.values():
        stream.write(np.ascontiguousarray(a).tobytes())
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        c = stream.read(n - got)
        if not c:
            raise EOFError("the other side closed the pipe")
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


def recv(stream) -> tuple[dict, dict]:
    (n,) = struct.unpack("<I", _read_exact(stream, 4))
    header = json.loads(_read_exact(stream, n))
    arrays = {}
    for b in header.pop("_arrays"):
        dtype = np.dtype(b["dtype"])
        count = int(np.prod(b["shape"])) if b["shape"] else 1
        arrays[b["name"]] = np.frombuffer(_read_exact(stream, count * dtype.itemsize), dtype=dtype).reshape(b["shape"]).copy()
    return header, arrays
