"""
Quadtree Encoder (Member 3).

Encodes square power-of-2 8-bit grayscale image blocks using depth-first
quadtree decomposition (TL -> TR -> BL -> BR) with leaf condition:
    max - min <= threshold

Bit convention (shared with Member 4's decoder):
    - '0' (Leaf): followed by 8-bit MSB-first rounded mean (9 bits total)
    - '1' (Split): followed recursively by TL, TR, BL, BR quadrants
"""

from __future__ import annotations

import numbers

import numpy as np

LEAF_FLAG: str = "0"
SPLIT_FLAG: str = "1"


def _validate_block_and_threshold(
    block: object, threshold: int
) -> tuple[np.ndarray, int]:
    """Validate input block shape/values and threshold."""
    arr = np.asarray(block)

    if arr.dtype == np.bool_:
        raise ValueError("Block must be numeric (0..255), not boolean.")
    if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise ValueError(f"Block must contain numeric values, got dtype {arr.dtype}.")
    if arr.ndim != 2:
        raise ValueError(f"Block must be a 2D array, got {arr.ndim}D.")

    height, width = arr.shape
    if height != width:
        raise ValueError(f"Block must be square, got shape {arr.shape}.")
    if height < 1 or (height & (height - 1)) != 0:
        raise ValueError(
            f"Block side length must be a positive power of 2, got {height}."
        )
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("Block must not contain NaN or infinite values.")
    if float(arr.min()) < 0 or float(arr.max()) > 255:
        raise ValueError("Block pixel values must be within [0, 255].")

    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Integral):
        raise ValueError(f"Threshold must be an integer in 0..255, got {threshold!r}.")
    thr_val = int(threshold)
    if not (0 <= thr_val <= 255):
        raise ValueError(f"Threshold must be an integer in 0..255, got {threshold!r}.")

    return arr, thr_val


def _encode_recursive(
    block: np.ndarray,
    threshold: int,
    out: list[str],
    counts: list[int],
) -> None:
    """Recursively encode a square block in DFS order: TL, TR, BL, BR."""
    min_val = float(block.min())
    max_val = float(block.max())

    if (max_val - min_val) <= threshold:
        avg = int(round(float(block.mean())))
        out.append(LEAF_FLAG)
        out.append(f"{avg:08b}")
        counts[1] += 1
        return

    out.append(SPLIT_FLAG)
    counts[0] += 1

    half = block.shape[0] // 2
    _encode_recursive(block[:half, :half], threshold, out, counts)  # TL
    _encode_recursive(block[:half, half:], threshold, out, counts)  # TR
    _encode_recursive(block[half:, :half], threshold, out, counts)  # BL
    _encode_recursive(block[half:, half:], threshold, out, counts)  # BR


def encode_block_with_stats(
    block: object, threshold: int
) -> tuple[str, dict[str, int]]:
    """
    Encode a square power-of-2 block and return (bitstring, stats).

    Stats dictionary keys:
        split_nodes, leaf_nodes, split_bits, leaf_flag_bits,
        leaf_value_bits, leaf_bits, total_bits
    """
    arr, thr_val = _validate_block_and_threshold(block, threshold)
    out: list[str] = []
    counts = [0, 0]  # [split_nodes, leaf_nodes]
    _encode_recursive(arr, thr_val, out, counts)

    bits = "".join(out)
    split_nodes, leaf_nodes = counts
    stats = {
        "split_nodes": split_nodes,
        "leaf_nodes": leaf_nodes,
        "split_bits": split_nodes,
        "leaf_flag_bits": leaf_nodes,
        "leaf_value_bits": 8 * leaf_nodes,
        "leaf_bits": 9 * leaf_nodes,
        "total_bits": len(bits),
    }
    return bits, stats


def encode_block(block: object, threshold: int) -> str:
    """
    Encode a square power-of-2 grayscale block using quadtree decomposition.

    Returns a canonical '0'/'1' bitstring.
    """
    bits, _ = encode_block_with_stats(block, threshold)
    return bits
