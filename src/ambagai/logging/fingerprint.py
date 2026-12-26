"""A short code for an array, to see in a log whether two runs drew or loaded the same numbers."""

from __future__ import annotations

import hashlib

import numpy as np

_LENGTH = 12


def fingerprint(*arrays: np.ndarray) -> str:
    """Return the first 12 characters of the SHA-256 of one or more arrays.

    The code covers the type, the shape and every byte, so a single changed value gives another
    code. Reading an array changes neither the array nor a random stream.

    Args:
        *arrays: the arrays, in a fixed order.

    Returns:
        Twelve hexadecimal characters.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:_LENGTH]
