# Dataset Collection and Preprocessing (Member 1)

## 1. Dataset Description

The dataset contains 20 photographs taken by a team member with a phone camera. They are organized into 4 categories of 5 photos each: `cats`, `night` (low light), `coffee`, and `beach`. The categories were chosen to cover different image content: fine texture (cat fur), very dark scenes with noise (night), objects with smooth backgrounds (coffee), and large smooth regions such as sky and sea combined with detailed areas (beach).

*Figure 1. Thumbnails of the 20 preprocessed grayscale images.*

## 2. Preprocessing

Every original photo went through the same steps, implemented in `preprocess_image()`:

- **Orientation fix:** EXIF rotation is applied so that phone photos are not stored sideways.
- **Grayscale:** the image is converted to 8 bits per pixel (mode `"L"`).
- **Resize:** if the longest side is larger than 512 pixels, the image is scaled down with the aspect ratio kept (Lanczos filter), so the longest side becomes exactly 512. Smaller images are not enlarged.
- **Storage:** the result is saved as PNG in `data/dataset/<category>/` with clean names (`cats_01.png` … `beach_05.png`). PNG is used only to store the prepared dataset; it is never used as a compressed output.

The Pillow library is used only to read, convert and resize the images, as allowed by the project rules.

## 3. Loading Function

`load_dataset()` reads all PNG files in a fixed (sorted) order and returns a list of dictionaries. Each item has the keys `name`, `category`, `image` (a 2-D `uint8` NumPy array), `height` and `width`. The sorted order guarantees that every team member gets the same image order and therefore comparable results.

Validation checks run on the loaded data: 20 images in total, 5 per category, every image is 2-D, `dtype` is `uint8`, and the longest side is at most 512. All checks passed.

## 4. Dataset Summary

| Category          |       Images | Size (H×W) | Pixels / image |        Total pixels |
| ----------------- | -----------: | ----------- | -------------: | ------------------: |
| cats              |            5 | 288×512    |        147,456 |             737,280 |
| night (low light) |            5 | 288×512    |        147,456 |             737,280 |
| coffee            |            5 | 288×512    |        147,456 |             737,280 |
| beach             |            5 | 288×512    |        147,456 |             737,280 |
| **Total**   | **20** | —          |             — | **2,949,120** |

All images have the same size, 288×512 pixels (16:9). Total original size: 2,949,120 pixels = 23,592,960 bits (8 bits per pixel).

## 5. Notes for the Other Stages

- The compression ratio must be computed as `CR = 8 × pixels / file bits`, using the pixel counts above and not the size of the PNG files.
- The width 512 is a multiple of 64, but the height 288 is not (288 = 4.5 × 64). Each image is padded to shape **320×512 (height × width)** by repeating its edge pixels before tiling, and the padding is cropped after decoding.

## 6. Contribution

Member 1 collected and organized the photographs, implemented the preprocessing pipeline and `load_dataset()`, prepared the thumbnails and the dataset description above, and will review the final report for consistency, completeness, formatting and compliance with the project requirements.

---

# Bitstream & File Handling (Member 2)

## 1. Bit Representation & Packing Rules

- **Canonical representation:** All bitstreams are returned as strings of `'0'` and `'1'` characters (e.g., `"01101001"`). Writer functions accept either a `'0'`/`'1'` `str` or any iterable of `0`/`1` integers (including NumPy integer types via `numbers.Integral`, excluding `bool`) and validate every symbol.
- **Bit ordering (MSB-first):** The first bit in the stream becomes the most significant bit (bit 7) of the first payload byte.
- **Final byte padding:** When the bit length $N$ is not a multiple of 8, `pad_bits = (8 - (N % 8)) % 8` trailing `'0'` bits (`0–7`) are appended to complete the final byte.
  - *Example:* `"101"` ($N = 3$) has `pad_bits = 5`, producing `"10100000"` $\rightarrow$ `0xA0` (`1` payload byte). On read, the trailing 5 bits are sliced off to recover `"101"`.
  - *Empty stream:* $N = 0$ yields `pad_bits = 0` and `0` payload bytes.

## 2. Binary File Formats

### 2.1 Compressed Image File Format (`write_image_file` / `read_image_file`)

Uses an **8-byte fixed big-endian header** (`struct.pack(">2sHHBB", b"QT", height, width, threshold, pad_bits)`) followed immediately by the packed payload bytes:

| Offset (bytes) |    Size (bytes) | Field            | Format              | Description                                                 |
| -------------- | --------------: | ---------------- | ------------------- | ----------------------------------------------------------- |
| `0`          |               2 | `magic`        | `2s` (`b"QT"`)  | Magic identifier for format validation                      |
| `2`          |               2 | `height`       | `uint16` (`>H`) | Original unpadded image height (`1–65535`, e.g. `288`) |
| `4`          |               2 | `width`        | `uint16` (`>H`) | Original unpadded image width (`1–65535`, e.g. `512`)  |
| `6`          |               1 | `threshold`    | `uint8` (`B`)   | Quadtree split threshold (`0–255`)                       |
| `7`          |               1 | `padding_bits` | `uint8` (`B`)   | Trailing zero-padding bits in final byte (`0–7`)         |
| `8`          | `ceil(N / 8)` | `payload`      | raw bytes           | MSB-first packed quadtree bitstream                         |

- **Total file size:** `8 + ceil(N / 8)` bytes (header overhead is 64 bits).
- **Validation on read:** Verifies file size $\ge 8$ bytes, `magic == b"QT"`, positive dimensions, and `0 <= padding_bits <= 7` (with `padding_bits == 0` when payload is empty).

### 2.2 Raw Bitstream File Format (`write_bits` / `read_bits`)

- **Byte `0`:** `padding_bits` (`uint8`, `0–7`)
- **Bytes `1..`:** MSB-first packed payload bytes (`ceil(N / 8)` bytes)

## 3. Public API (notebook code cell `086484a8`)

For Members 3, 4, 5, and 7:

- `write_bits(bits, path) -> int` — Packs and writes a raw bitstream to `path`; returns total file bits, including the padding header and final-byte padding.
- `read_bits(path) -> str` — Reads a raw bitstream file and returns the exact `'0'`/`'1'` string.
- `pack_bits(bits) -> tuple[bytes, int]` — Converts a bit sequence into `(payload_bytes, pad_bits)`.
- `unpack_bits(data, pad_bits) -> str` — Expands packed bytes and strips trailing `pad_bits`.
- `pack_header(height, width, threshold, pad_bits) -> bytes` — Encodes the 8-byte `>2sHHBB` header.
- `unpack_header(header_bytes) -> dict` — Decodes and validates the 8-byte header into `{"height", "width", "threshold", "pad_bits"}`.
- `write_image_file(bits, path, height, width, threshold) -> int` — Writes the 8-byte header + packed payload; returns total bytes written.
- `read_image_file(path) -> tuple[str, dict]` — Reads a compressed image file and returns `(bits, header_dict)`.

## 4. Recorded Bitstream Test Results

These results came from the standalone test script before the project was consolidated into its required single-notebook submission. The standalone script is not part of the final deliverable.

| Test Suite | Scope Verified | Result |
| --- | --- | --- |
| Padding edge cases | Lengths `0..17` (all remainders `0..7`), `""`, `"0"`, `"1"` | Pass |
| Input type compatibility | `"10110"` vs `[1, 0, 1, 1, 0]` byte-identical output & round-trip | Pass |
| NumPy integer compatibility | `np.uint8` bit array and `np.int64` / `np.uint8` header dimensions & threshold | Pass |
| Exact MSB-first bit packing | `"101"` $\rightarrow$ `b"\xa0"` with `pad_bits = 5` | Pass |
| 8-byte header round-trip | `512×288` & `288×512`, thresholds `[0, 10, 25, 50, 255]`, size `8 + ceil(N / 8)` | Pass |
| Large random bitstream stress test | `200,003` bits (`25,009` bytes, `24.3 ms`), bit-for-bit equality | Pass |
| Error handling & validation | 13 invalid cases (bad bits, non-bytes data, bad magic, truncated/empty files, out-of-range header fields) | Pass |


---

# Quadtree Encoder (Member 3)

## 1. Encoding Rules & Bitstream Format

- **Bit representation:** Returns a canonical `'0'`/`'1'` string compatible with the bitstream functions in notebook code cell `086484a8`.
- **Node flag convention (shared with Member 4's decoder):**
  - For blocks larger than 1×1, `'0'` **(Leaf node):** Followed immediately by the **8-bit unsigned MSB-first binary** value of the block's rounded mean (`f"{avg:08b}"`), totaling **9 bits**.
  - `'1'` **(Split node):** Followed recursively by its four quadrants in **depth-first order: TL $\rightarrow$ TR $\rightarrow$ BL $\rightarrow$ BR** (**1 bit per split node** plus descendant bits).
  - A 1×1 leaf has no node flag; it is represented directly by its **8-bit pixel value**.
- **Leaf condition:** `float(block.max()) - float(block.min()) <= threshold` (avoids `uint8` underflow/overflow and preserves floating-point precision).
- **Threshold contract:** `threshold` must be an integer in `0–255` (accepting `numbers.Integral` such as `np.int64`, excluding `bool`), matching Member 2's `uint8` binary header.
- **Rounded average:** `floor(float(block.mean()) + 0.5)`, as specified, guaranteed in `0–255`.
- **Quadrant slicing (`half = size // 2`):** `TL = block[:half, :half]`, `TR = block[:half, half:]`, `BL = block[half:, :half]`, `BR = block[half:, half:]`.

## 2. Worked 4×4 Example (`threshold = 10`)

Input 4×4 `uint8` block:

```text
[[ 10,  12,  80,  84],
 [ 14,  16,  82,  86],
 [ 50,  52, 200, 240],
 [ 54,  56,  10,  90]]
```

- **Root (4×4):** `240 - 10 = 230 > 10` $\rightarrow$ **Split** (`'1'`)
  - **TL (2×2):** `16 - 10 = 6 <= 10` $\rightarrow$ **Leaf**, mean `13` (`'0' + '00001101'`)
  - **TR (2×2):** `86 - 80 = 6 <= 10` $\rightarrow$ **Leaf**, mean `83` (`'0' + '01010011'`)
  - **BL (2×2):** `56 - 50 = 6 <= 10` $\rightarrow$ **Leaf**, mean `53` (`'0' + '00110101'`)
  - **BR (2×2):** `240 - 10 = 230 > 10` $\rightarrow$ **Split** (`'1'`)
    - **BR-TL:** `200` (`'11001000'`)
    - **BR-TR:** `240` (`'11110000'`)
    - **BR-BL:** `10` (`'00001010'`)
    - **BR-BR:** `90` (`'01011010'`)

Total output: `2` split nodes + `3` flagged leaves + `4` unflagged 1×1 leaves = `2 + 3 × 9 + 4 × 8 = 61` bits (`1000001101001010011000110101111001000111100000000101001011010`).

## 3. Public API (notebook code cell `07e5c275`)

For Members 4, 6, and 7:

- `encode_block(block, threshold) -> str` — Validates a square power-of-2 2D grayscale block (`0–255`) and integer `threshold` (`0–255`), then returns the DFS quadtree `'0'`/`'1'` bitstring.
- `encode_block_with_stats(block, threshold) -> tuple[str, dict[str, int]]` — Returns `(bits, stats)` with keys `split_nodes`, `leaf_nodes`, `split_bits`, `leaf_flag_bits`, `leaf_value_bits`, `leaf_bits`, and `total_bits`.

## 4. Recorded Quadtree Encoder Test Results

These results came from the standalone test script before the project was consolidated into its required single-notebook submission. The standalone script is not part of the final deliverable.

| Test Suite | Scope Verified | Result |
| --- | --- | --- |
| Hand-verified 4×4 example (`T = 10`) | Exact 61-bit output (`2` splits, `7` leaves) and stats dictionary | Pass |
| Base and boundary blocks | `1×1`, constant `64×64`, worst-case checkerboards (`4×4`, `8×8` at `T=0`), random `64×64` at `T=255` | Pass |
| DFS traversal order | `2×2` block `[[10, 50], [100, 200]]` verified as `TL -> TR -> BL -> BR` | Pass |
| Rounding & `uint8` safety | `[[0, 255], [0, 255]]` splits at `T=254` (`33` bits) and rounds `127.5` half-up to `128` at `T=255` | Pass |
| Float block `max - min` precision | `[[10.0, 10.9], [10.0, 10.9]]` splits at `T=0` (`33` bits) and merges at `T=1` | Pass |
| Error handling & validation | 11 invalid cases (shape, range, bool, non-int/out-of-range threshold `10.5`/`256`); `np.int64` threshold accepted | Pass |
| Real `64×64` dataset tiles + bitstream | Loaded via `load_dataset()`; monotonic bit reduction, stats consistency, and `bitstream` round-trip | Pass |

### Real `64×64` Dataset Tile Summary (Top-Left Crop, `4,096` pixels = `32,768` raw bits)

| Tile | Threshold | Total Bits | Split Nodes (Split %) | Leaf Nodes (Leaf %) |
| --- | ---: | ---: | ---: | ---: |
| `beach_01` (`data/dataset/beach/beach_01.png`) | `0` | `14,669` | `566` (`3.9%`) | `1,699` (`96.1%`) |
| `beach_01` | `10` | `37` | `1` (`2.7%`) | `4` (`97.3%`) |
| `beach_01` | `25` | `9` | `0` (`0.0%`) | `1` (`100.0%`) |
| `beach_01` | `50` | `9` | `0` (`0.0%`) | `1` (`100.0%`) |
| `cats_01` (`data/dataset/cats/cats_01.png`) | `0` | `34,013` | `1,360` (`4.0%`) | `4,081` (`96.0%`) |
| `cats_01` | `10` | `16,817` | `650` (`3.9%`) | `1,951` (`96.1%`) |
| `cats_01` | `25` | `5,245` | `193` (`3.7%`) | `580` (`96.3%`) |
| `cats_01` | `50` | `1,397` | `50` (`3.6%`) | `151` (`96.4%`) |

## 5. Image-Level Quadtree Codec (notebook code cell `665c6bd1`)

- `pad_image(img)` repeats the final row/column to pad grayscale `uint8` images to multiples of 64.
- `encode_image(img, path, setting)` encodes 64×64 tiles in row-major order and writes the dimensions, threshold, and padding-bit count in the file header. It returns the file size in bits.
- `decode_image(path)` decodes solely from the file, rebuilds the padded image, validates that the payload is consumed, then crops to the original dimensions.
- `decode_block(bits, pos, size)` mirrors the encoder's TL, TR, BL, BR traversal and returns the decoded block and next bit position (notebook code cell `82fee05b`).

An input pixel is one 8-bit grayscale (`uint8`) sample. In the quadtree payload, a 1×1 leaf stores that pixel's 8 value bits directly; a larger leaf stores a 1-bit leaf flag plus its 8-bit rounded average. Split flags, the image header, and final-byte padding also count toward the compressed file size.

The final notebook code cell (`c9777047`) exercises edge padding, bitstream read/write, tile order, lossless reconstruction, lossy reconstruction, and actual on-disk bit counts without relying on separate source or test files.
