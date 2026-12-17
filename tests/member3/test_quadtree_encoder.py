"""
Automated verification tests for Member 3's Quadtree Encoder.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))
from src.member1.preprocessing import load_dataset
from src.member2 import bitstream
from src.member3 import quadtree_encoder as qe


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
    raise AssertionError(
        f"Expected {exc_type.__name__} to be raised, but no error occurred."
    )


def test_hand_verified_4x4_example() -> str:
    """Verify exact bitstring and stats on a hand-worked 4x4 example (threshold=10)."""
    block = np.array(
        [
            [10, 12, 80, 84],
            [14, 16, 82, 86],
            [50, 52, 200, 240],
            [54, 56, 10, 90],
        ],
        dtype=np.uint8,
    )

    expected_bits = (
        "1"  # Root 4x4 splits (max 240 - min 10 = 230 > 10)
        + ("0" + f"{13:08b}")   # TL leaf (10..16, mean=13)
        + ("0" + f"{83:08b}")   # TR leaf (80..86, mean=83)
        + ("0" + f"{53:08b}")   # BL leaf (50..56, mean=53)
        + "1"                   # BR 2x2 splits (240 - 10 = 230 > 10)
        + ("0" + f"{200:08b}")  # BR-TL leaf
        + ("0" + f"{240:08b}")  # BR-TR leaf
        + ("0" + f"{10:08b}")   # BR-BL leaf
        + ("0" + f"{90:08b}")   # BR-BR leaf
    )

    bits, stats = qe.encode_block_with_stats(block, threshold=10)
    assert bits == expected_bits
    assert qe.encode_block(block, threshold=10) == expected_bits
    assert len(bits) == 65
    assert stats == {
        "split_nodes": 2,
        "leaf_nodes": 7,
        "split_bits": 2,
        "leaf_flag_bits": 7,
        "leaf_value_bits": 56,
        "leaf_bits": 63,
        "total_bits": 65,
    }
    return "Passed (exact 65-bit match: 2 splits, 7 leaves)"


def test_base_and_boundary_blocks() -> str:
    """Verify 1x1, constant 64x64, worst-case checkerboards, and threshold=255."""
    # 1x1 block
    bits_1x1 = qe.encode_block(np.array([[137]], dtype=np.uint8), threshold=0)
    assert bits_1x1 == "010001001"
    assert len(bits_1x1) == 9

    # Constant 64x64 block
    const_64 = np.full((64, 64), 42, dtype=np.uint8)
    bits_const, stats_const = qe.encode_block_with_stats(const_64, threshold=0)
    assert bits_const == "0" + f"{42:08b}"
    assert stats_const["split_nodes"] == 0
    assert stats_const["leaf_nodes"] == 1

    # Worst-case checkerboards (4x4 and 8x8 at threshold=0)
    for size in (4, 8):
        checker = np.indices((size, size)).sum(axis=0) % 2 * 255
        bits_chk, stats_chk = qe.encode_block_with_stats(
            checker.astype(np.uint8), threshold=0
        )
        expected_splits = (size * size - 1) // 3
        expected_leaves = size * size
        expected_total = expected_splits + 9 * expected_leaves
        assert stats_chk["split_nodes"] == expected_splits
        assert stats_chk["leaf_nodes"] == expected_leaves
        assert len(bits_chk) == expected_total

    # High threshold (255) on random 64x64 block -> single leaf
    rng = np.random.default_rng(123)
    rand_64 = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    bits_255, stats_255 = qe.encode_block_with_stats(rand_64, threshold=255)
    assert len(bits_255) == 9
    assert stats_255["split_nodes"] == 0
    assert stats_255["leaf_nodes"] == 1
    assert int(bits_255[1:], 2) == int(round(float(rand_64.mean())))

    return "Passed (1x1, constant 64x64, checkerboards 4x4 & 8x8, random 64x64 @ T=255)"


def test_traversal_order() -> str:
    """Verify exact DFS quadrant order TL -> TR -> BL -> BR on 2x2 block."""
    block = np.array([[10, 50], [100, 200]], dtype=np.uint8)
    expected = (
        "1"
        + "0" + f"{10:08b}"
        + "0" + f"{50:08b}"
        + "0" + f"{100:08b}"
        + "0" + f"{200:08b}"
    )
    bits = qe.encode_block(block, threshold=0)
    assert bits == expected
    return "Passed (TL=10 -> TR=50 -> BL=100 -> BR=200)"


def test_rounding_and_uint8_safety() -> str:
    """Verify uint8 subtraction does not overflow and round(127.5) == 128."""
    block = np.array([[0, 255], [0, 255]], dtype=np.uint8)

    # max - min = 255 > 254 -> must split (1 + 4*9 = 37 bits)
    bits_254, stats_254 = qe.encode_block_with_stats(block, threshold=254)
    assert len(bits_254) == 37
    assert stats_254["split_nodes"] == 1
    assert stats_254["leaf_nodes"] == 4

    # max - min = 255 <= 255 -> leaf with round(127.5) == 128
    bits_255 = qe.encode_block(block, threshold=255)
    assert bits_255 == "0" + f"{128:08b}"

    return "Passed (uint8 diff=255 safe; round(127.5)==128)"


def test_float_block_precision() -> str:
    """Verify float blocks are not truncated to int during max - min check."""
    float_block = np.array([[10.0, 10.9], [10.0, 10.9]], dtype=np.float64)
    # max - min = 0.9 > 0 -> must split into 4 leaves (1 + 4*9 = 37 bits)
    bits_0, stats_0 = qe.encode_block_with_stats(float_block, threshold=0)
    assert len(bits_0) == 37
    assert stats_0["split_nodes"] == 1
    assert stats_0["leaf_nodes"] == 4

    # max - min = 0.9 <= 1 -> leaf with round(10.45) == 10
    bits_1 = qe.encode_block(float_block, threshold=1)
    assert bits_1 == "0" + f"{10:08b}"
    return "Passed (float max-min=0.9 splits at T=0 and merges at T=1)"


def test_real_dataset_tiles_and_bitstream(tmp_dir: Path) -> str:
    """Encode real 64x64 dataset tiles via load_dataset() and round-trip via bitstream.py."""
    dataset_by_name = {item["name"]: item for item in load_dataset()}
    sample_names = ["beach_01.png", "cats_01.png"]
    thresholds = [0, 10, 25, 50]

    summary_lines: list[str] = []
    for name in sample_names:
        assert name in dataset_by_name, f"Missing dataset image: {name}"
        img = dataset_by_name[name]["image"]
        tile = img[:64, :64]
        label = name.removesuffix(".png")

        prev_bits = float("inf")
        for thr in thresholds:
            bits, stats = qe.encode_block_with_stats(tile, thr)
            assert stats["split_bits"] + stats["leaf_bits"] == len(bits)
            assert len(bits) <= prev_bits
            prev_bits = len(bits)

            bin_path = tmp_dir / f"{label}_t{thr}.bin"
            bitstream.write_bits(bits, bin_path)
            assert bitstream.read_bits(bin_path) == bits

            split_pct = 100.0 * stats["split_bits"] / stats["total_bits"]
            leaf_pct = 100.0 * stats["leaf_bits"] / stats["total_bits"]
            summary_lines.append(
                f"  {label:8s} T={thr:2d}: total_bits={stats['total_bits']:5d}, "
                f"splits={stats['split_nodes']:4d} ({split_pct:4.1f}%), "
                f"leaves={stats['leaf_nodes']:4d} ({leaf_pct:4.1f}%)"
            )

    print("Real 64x64 dataset tile summary:")
    for line in summary_lines:
        print(line)
    return "Passed (load_dataset() integration, monotonic bits, bitstream round-trip)"


def test_error_handling() -> str:
    """Verify ValueError on invalid block shapes, values, and thresholds (0..255 int)."""
    assert_raises(ValueError, qe.encode_block, np.zeros((4, 8), dtype=np.uint8), 10)
    assert_raises(ValueError, qe.encode_block, np.zeros((6, 6), dtype=np.uint8), 10)
    assert_raises(ValueError, qe.encode_block, np.zeros(16, dtype=np.uint8), 10)
    assert_raises(ValueError, qe.encode_block, np.zeros((4, 4, 1), dtype=np.uint8), 10)
    assert_raises(ValueError, qe.encode_block, np.array([[-1, 0], [0, 0]]), 10)
    assert_raises(ValueError, qe.encode_block, np.array([[0, 256], [0, 0]]), 10)
    assert_raises(ValueError, qe.encode_block, np.array([[True, False], [False, True]]), 10)
    assert_raises(ValueError, qe.encode_block, np.zeros((2, 2), dtype=np.uint8), -1)
    assert_raises(ValueError, qe.encode_block, np.zeros((2, 2), dtype=np.uint8), 256)
    assert_raises(ValueError, qe.encode_block, np.zeros((2, 2), dtype=np.uint8), 10.5)
    assert_raises(ValueError, qe.encode_block, np.zeros((2, 2), dtype=np.uint8), True)

    # NumPy integer scalar threshold should succeed
    bits_np_thr = qe.encode_block(np.zeros((2, 2), dtype=np.uint8), np.int64(10))
    assert bits_np_thr == "000000000"
    return "Passed (all 11 error conditions raised ValueError; np.int64 threshold accepted)"


def run_all_tests() -> None:
    tests = [
        ("Hand-verified 4x4 example (T=10)", test_hand_verified_4x4_example),
        ("Base and boundary blocks", test_base_and_boundary_blocks),
        ("DFS traversal order (TL->TR->BL->BR)", test_traversal_order),
        ("Rounding & uint8 arithmetic safety", test_rounding_and_uint8_safety),
        ("Float block max-min precision", test_float_block_precision),
        ("Error handling & input validation", test_error_handling),
    ]

    for name, fn in tests:
        detail = fn()
        print(f"[PASS] {name}: {detail}")

    with tempfile.TemporaryDirectory() as tmp:
        detail = test_real_dataset_tiles_and_bitstream(Path(tmp))
        print(f"[PASS] Real 64x64 dataset tiles + bitstream: {detail}")


if __name__ == "__main__":
    run_all_tests()
