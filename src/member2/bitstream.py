"""
Bitstream & Binary File Handling (Member 2).

Provides raw bitstring I/O (`write_bits`, `read_bits`), MSB-first bit-to-byte
packing/unpacking with trailing zero-padding, and an 8-byte big-endian
header format for compressed quadtree image files.
"""

from __future__ import annotations

import numbers
from pathlib import Path
import struct
from typing import Iterable, Union

MAGIC: bytes = b"QT"
HEADER_FORMAT: str = ">2sHHBB"
HEADER_SIZE: int = struct.calcsize(HEADER_FORMAT)  # 8 bytes

BitsInput = Union[str, Iterable[int]]


def _is_valid_int(value: object) -> bool:
    """Return True if value is an integral number (and not a bool)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _normalize_bits(bits: BitsInput) -> str:
    """Validate and normalize a bitstring or iterable of 0/1 ints to a '0'/'1' str."""
    if isinstance(bits, str):
        if any(ch not in ("0", "1") for ch in bits):
            raise ValueError("Bitstring must contain only '0' and '1' characters.")
        return bits

    try:
        iterator = iter(bits)
    except TypeError as exc:
        raise ValueError(f"Bits must be a str or iterable of 0/1 ints, got {type(bits).__name__}.") from exc

    chars: list[str] = []
    for bit in iterator:
        if not _is_valid_int(bit) or int(bit) not in (0, 1):
            raise ValueError(
                f"Bit sequence must contain only integer 0 or 1 values, got {bit!r}."
            )
        chars.append("1" if int(bit) == 1 else "0")
    return "".join(chars)


def pack_bits(bits: BitsInput) -> tuple[bytes, int]:
    """
    Pack a bit sequence into MSB-first bytes with trailing zero-padding.

    Returns:
        (payload_bytes, pad_bits) where pad_bits is in 0..7.
    """
    bit_str = _normalize_bits(bits)
    if not bit_str:
        return b"", 0

    pad_bits = (8 - (len(bit_str) % 8)) % 8
    padded = bit_str + ("0" * pad_bits)
    payload = int(padded, 2).to_bytes(len(padded) // 8, byteorder="big")
    return payload, pad_bits


def unpack_bits(data: bytes, pad_bits: int) -> str:
    """
    Unpack MSB-first bytes into a '0'/'1' bitstring and strip trailing pad_bits.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}.")
    if not _is_valid_int(pad_bits) or not (0 <= int(pad_bits) <= 7):
        raise ValueError(f"pad_bits must be an integer in 0..7, got {pad_bits!r}.")

    pad = int(pad_bits)
    if len(data) == 0:
        if pad != 0:
            raise ValueError("pad_bits must be 0 when payload data is empty.")
        return ""

    bit_str = "".join(f"{byte:08b}" for byte in data)
    if pad > 0:
        return bit_str[:-pad]
    return bit_str


def write_bits(bits: BitsInput, path: Union[str, Path]) -> int:
    """
    Write a raw bitstream to disk.

    Format: 1-byte uint8 pad_bits (0..7) followed by MSB-first packed bytes.
    Returns total bytes written.
    """
    payload, pad_bits = pack_bits(bits)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes([pad_bits]) + payload
    out_path.write_bytes(raw)
    return len(raw)


def read_bits(path: Union[str, Path]) -> str:
    """
    Read a raw bitstream written by `write_bits` and return a '0'/'1' string.
    """
    raw = Path(path).read_bytes()
    if len(raw) == 0:
        raise ValueError("Bitstream file is empty; missing padding header byte.")

    pad_bits = raw[0]
    payload = raw[1:]
    return unpack_bits(payload, pad_bits)


def pack_header(height: int, width: int, threshold: int, pad_bits: int) -> bytes:
    """
    Pack the 8-byte big-endian image file header:
        magic ('QT', 2s), height (uint16), width (uint16),
        threshold (uint8), padding_bits (uint8).
    """
    if not _is_valid_int(height) or not (1 <= int(height) <= 65535):
        raise ValueError(f"height must be an integer in 1..65535, got {height!r}.")
    if not _is_valid_int(width) or not (1 <= int(width) <= 65535):
        raise ValueError(f"width must be an integer in 1..65535, got {width!r}.")
    if not _is_valid_int(threshold) or not (0 <= int(threshold) <= 255):
        raise ValueError(f"threshold must be an integer in 0..255, got {threshold!r}.")
    if not _is_valid_int(pad_bits) or not (0 <= int(pad_bits) <= 7):
        raise ValueError(f"pad_bits must be an integer in 0..7, got {pad_bits!r}.")

    return struct.pack(
        HEADER_FORMAT,
        MAGIC,
        int(height),
        int(width),
        int(threshold),
        int(pad_bits),
    )


def unpack_header(header_bytes: bytes) -> dict[str, int]:
    """
    Unpack and validate an 8-byte big-endian image file header.
    """
    if len(header_bytes) != HEADER_SIZE:
        raise ValueError(
            f"Header must be exactly {HEADER_SIZE} bytes, got {len(header_bytes)}."
        )

    magic, height, width, threshold, pad_bits = struct.unpack(
        HEADER_FORMAT, header_bytes
    )
    if magic != MAGIC:
        raise ValueError(f"Invalid magic bytes {magic!r}; expected {MAGIC!r}.")
    if height < 1 or width < 1:
        raise ValueError(f"Invalid image dimensions {height}x{width}.")
    if not (0 <= pad_bits <= 7):
        raise ValueError(f"Invalid padding_bits {pad_bits}; expected 0..7.")

    return {
        "height": height,
        "width": width,
        "threshold": threshold,
        "pad_bits": pad_bits,
    }


def write_image_file(
    bits: BitsInput,
    path: Union[str, Path],
    height: int,
    width: int,
    threshold: int,
) -> int:
    """
    Write a compressed image file with the 8-byte header followed by packed bits.

    Returns total bytes written (8 + ceil(len(bits) / 8)).
    """
    payload, pad_bits = pack_bits(bits)
    header = pack_header(height, width, threshold, pad_bits)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = header + payload
    out_path.write_bytes(raw)
    return len(raw)


def read_image_file(path: Union[str, Path]) -> tuple[str, dict[str, int]]:
    """
    Read a compressed image file and return (bitstring, header_dict).
    """
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(
            f"File too short ({len(raw)} bytes); expected at least {HEADER_SIZE} bytes."
        )

    header = unpack_header(raw[:HEADER_SIZE])
    bits = unpack_bits(raw[HEADER_SIZE:], header["pad_bits"])
    return bits, header
