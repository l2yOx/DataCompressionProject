"""
Automated verification tests for Member 2's bitstream & file handling module.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.member2 import bitstream


def assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    """Assert that calling fn(*args, **kwargs) raises exc_type."""
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:
        raise AssertionError(
            f"Expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"Expected {exc_type.__name__} to be raised, but no error occurred.")


def test_padding_edge_cases(tmp_dir: Path) -> str:
    """Test lengths 0..17 covering empty, single-bit, and every remainder 0..7."""
    # Empty string
    empty_path = tmp_dir / "empty.bin"
    written = bitstream.write_bits("", empty_path)
    assert written == 1
    assert bitstream.read_bits(empty_path) == ""

    # Single bits
    for single in ("0", "1"):
        p = tmp_dir / f"single_{single}.bin"
        assert bitstream.write_bits(single, p) == 2
        assert bitstream.read_bits(p) == single

    # Lengths 0..17 (alternating and skewed patterns)
    for length in range(18):
        pattern = "".join("1" if (i % 3 == 0) else "0" for i in range(length))
        p = tmp_dir / f"len_{length}.bin"
        written = bitstream.write_bits(pattern, p)
        expected_bytes = 1 + math.ceil(length / 8)
        assert written == expected_bytes, f"length={length}: {written} != {expected_bytes}"
        decoded = bitstream.read_bits(p)
        assert decoded == pattern, f"Mismatch at length {length}"

    return "Passed (lengths 0..17, empty, single bits '0' and '1')"


def test_input_type_compatibility(tmp_dir: Path) -> str:
    """Verify str and list[int] produce identical files and read back as str."""
    bits_str = "10110"
    bits_list = [1, 0, 1, 1, 0]

    p_str = tmp_dir / "from_str.bin"
    p_list = tmp_dir / "from_list.bin"

    bitstream.write_bits(bits_str, p_str)
    bitstream.write_bits(bits_list, p_list)

    assert p_str.read_bytes() == p_list.read_bytes()
    assert bitstream.read_bits(p_str) == bits_str
    assert bitstream.read_bits(p_list) == bits_str
    return "Passed ('10110' == [1, 0, 1, 1, 0] bytes and round-trip)"


def test_exact_bit_packing() -> str:
    """Verify MSB-first packing and trailing zero padding on '101'."""
    payload, pad_bits = bitstream.pack_bits("101")
    assert payload == b"\xa0", f"Expected b'\\xa0' (0b10100000), got {payload!r}"
    assert pad_bits == 5, f"Expected pad_bits=5, got {pad_bits}"
    assert bitstream.unpack_bits(payload, pad_bits) == "101"
    return "Passed ('101' -> 0xA0, pad_bits=5)"


def test_header_round_trip(tmp_dir: Path) -> str:
    """Test write_image_file / read_image_file for 512x288 and 288x512 across thresholds."""
    dimensions = [(512, 288), (288, 512)]
    thresholds = [0, 10, 25, 50, 255]
    sample_bits = "11010010101100110101011"  # 23 bits -> 3 payload bytes, pad=1

    for height, width in dimensions:
        for thr in thresholds:
            img_path = tmp_dir / f"img_{height}x{width}_t{thr}.qtc"
            written = bitstream.write_image_file(sample_bits, img_path, height, width, thr)
            expected_size = 8 + math.ceil(len(sample_bits) / 8)
            assert written == expected_size
            assert img_path.stat().st_size == expected_size

            read_bits_out, header = bitstream.read_image_file(img_path)
            assert read_bits_out == sample_bits
            assert header == {
                "height": height,
                "width": width,
                "threshold": thr,
                "pad_bits": 1,
            }

    return "Passed (512x288 & 288x512, thresholds [0, 10, 25, 50, 255], exact 8+ceil(N/8) size)"


def test_numpy_integer_compatibility(tmp_dir: Path) -> str:
    """Verify NumPy integer scalars and arrays work seamlessly."""
    np_bits = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
    raw_path = tmp_dir / "np_bits.bin"
    bitstream.write_bits(np_bits, raw_path)
    assert bitstream.read_bits(raw_path) == "10110"

    img_path = tmp_dir / "np_header.qtc"
    bitstream.write_image_file(
        np_bits,
        img_path,
        np.int64(512),
        np.int64(288),
        np.uint8(25),
    )
    bits_out, header = bitstream.read_image_file(img_path)
    assert bits_out == "10110"
    assert header == {"height": 512, "width": 288, "threshold": 25, "pad_bits": 3}
    return "Passed (np.uint8 bit array and np.int64/np.uint8 header values)"


def test_large_random_bitstream(tmp_dir: Path) -> str:
    """Stress test round-trip with 200,003 bits (~288x512 quadtree scale)."""
    rng = random.Random(42)
    num_bits = 200_003
    large_bits = "".join(rng.choice("01") for _ in range(num_bits))
    large_path = tmp_dir / "large_200k.qtc"

    t0 = time.perf_counter()
    written = bitstream.write_image_file(large_bits, large_path, 288, 512, 20)
    decoded_bits, header = bitstream.read_image_file(large_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert written == 8 + math.ceil(num_bits / 8)
    assert decoded_bits == large_bits
    assert header == {"height": 288, "width": 512, "threshold": 20, "pad_bits": 5}
    return f"Passed ({num_bits:,} bits, {written:,} bytes, {elapsed_ms:.1f} ms)"


def test_error_handling(tmp_dir: Path) -> str:
    """Verify ValueError on invalid inputs, bad headers, and truncated files."""
    bad_bits_path = tmp_dir / "unused.bin"
    assert_raises(ValueError, bitstream.write_bits, "012", bad_bits_path)
    assert_raises(ValueError, bitstream.write_bits, [0, 2], bad_bits_path)
    assert_raises(ValueError, bitstream.write_bits, [True, False], bad_bits_path)

    # Empty file for read_bits
    empty_file = tmp_dir / "zero_bytes.bin"
    empty_file.write_bytes(b"")
    assert_raises(ValueError, bitstream.read_bits, empty_file)

    # Truncated image file (< 8 bytes)
    short_file = tmp_dir / "short.qtc"
    short_file.write_bytes(b"QT\x01\x20")
    assert_raises(ValueError, bitstream.read_image_file, short_file)

    # Bad magic bytes
    bad_magic = tmp_dir / "bad_magic.qtc"
    bad_magic.write_bytes(b"XX\x01\x20\x02\x00\x0a\x00")
    assert_raises(ValueError, bitstream.read_image_file, bad_magic)

    # Out-of-range header parameters
    assert_raises(ValueError, bitstream.pack_header, 288, 512, -1, 0)
    assert_raises(ValueError, bitstream.pack_header, 288, 512, 256, 0)
    assert_raises(ValueError, bitstream.pack_header, 288, 512, 10, 8)
    assert_raises(ValueError, bitstream.pack_header, 0, 512, 10, 0)
    assert_raises(ValueError, bitstream.pack_header, 288, 0, 10, 0)
    assert_raises(ValueError, bitstream.unpack_bits, b"", 1)
    assert_raises(ValueError, bitstream.unpack_bits, "abc", 0)

    return "Passed (all 13 error conditions raised ValueError)"


def run_all_tests() -> None:
    tests = [
        ("Padding edge cases (0..17 bits)", test_padding_edge_cases),
        ("Input type compatibility (str vs list[int])", test_input_type_compatibility),
        ("NumPy integer compatibility", test_numpy_integer_compatibility),
        ("Exact MSB-first bit packing", test_exact_bit_packing),
        ("8-byte header round-trip (512x288 & 288x512)", test_header_round_trip),
        ("Large random bitstream stress test", test_large_random_bitstream),
        ("Error handling & validation", test_error_handling),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, fn in tests:
            if fn is test_exact_bit_packing:
                detail = fn()
            else:
                detail = fn(tmp_dir)
            print(f"[PASS] {name}: {detail}")


if __name__ == "__main__":
    run_all_tests()
