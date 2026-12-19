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


# Baseline & Evaluation (Member 5)

**Team 24 · Problem 2 (Quadtree compression) · Data: photos**

## 1. Uniform Quantizer Baseline

The baseline quantizes every pixel on its own with `k` bits (`k = 1…7`),
as in the lecture. The 256 gray levels are split into `2^k` equal
intervals of width `step = 256 / 2^k` (`256 >> k` in the code).

-   **Encoder:** the index of a pixel is `q = pixel // step` (an integer
    from `0` to `2^k − 1`). It is written with exactly `k` bits per
    pixel, row by row, MSB-first.
-   **Decoder:** reads `q` back and returns the **middle of the
    interval**, `q · step + step // 2`. Using the middle halves the
    error compared with returning an interval edge: the error of every
    pixel stays within `step / 2`.
-   **File format (self-contained):** a **35-bit header** (height: 16
    bits, width: 16 bits, `k`: 3 bits) followed by `height × width × k`
    index bits. The bits are written with `write_bits`, so the last byte
    is padded with zeros. The decoder uses only the file.
-   **File size of one 288×512 image** (`35 + 147,456 · k` bits, rounded
    up to whole bytes):

  -----------------------------------------------------------------------------------
    k   step   Levels     Max error  File bits /    Theoretical RMSE    Measured RMSE
                           (step/2)        image          (step/√12)        (dataset)
  --- ------ -------- ------------- ------------ ------------------- ----------------
    1    128        2            64      147,496               36.95            35.88

    2     64        4            32      294,952               18.48            17.77

    3     32        8            16      442,408                9.24             9.10

    4     16       16             8      589,864                4.62             4.61

    5      8       32             4      737,320                2.31             2.34

    6      4       64             2      884,776                1.15             1.22

    7      2      128             1    1,032,232                0.58             0.71
  -----------------------------------------------------------------------------------

The measured RMSE follows the theory `step / √12` (the error is almost
uniform inside an interval) within 4% for `k = 1…5`, which confirms the
baseline is implemented correctly. For `k = 7` the step is 2, so pixels
`2q` are rebuilt as `2q + 1` (error 1) and pixels `2q + 1` as `2q + 1`
(error 0): `RMSE = √(0.5) = 0.707`.

## 2. Evaluation Method

Both methods (quadtree and baseline) are measured by the **same
function**, which receives the encoder and decoder as arguments, so the
comparison is fair.

For every setting and every one of the 20 images:

1.  The image is encoded to a **real file** on disk. The returned number
    of bits is checked against the actual file size
    (`file_bits == file size in bytes × 8`), so every compression ratio
    comes from the file itself, including the header and the final-byte
    padding.
2.  The image is decoded **from that file only**.
3.  The squared error `(decoded − original)²` is summed over all pixels.
    The images are converted to `float` first, because subtracting
    `uint8` values would wrap around (`5 − 10 = 251`).

### Metrics

  --------------------------------------------------------------------------------------------------
  Metric                              Definition
  ----------------------------------- --------------------------------------------------------------
  Total CR                            `8 × total original pixels / total file bits` (all images
                                      together, original unpadded pixels)

  Total RMSE                          `sqrt( sum of squared errors of all pixels / total pixels )`

  Worst file                          the image with the **lowest CR**

  Per-category values                 the same formulas applied to the 5 images of the category
  --------------------------------------------------------------------------------------------------

The sum of squared errors is stored per image and combined at the end,
because RMSE values of different images cannot be averaged directly. The
total CR is used instead of the mean of the per-image CRs because it
follows the project definition and does not let highly compressible
images dominate the result.

**Settings.** Quadtree thresholds `SETTINGS = [0, 8, 16, 32, 64]` and
baseline `k = 1…7`: 12 settings × 20 images = **240 encode/decode runs**
through real files (about 20 seconds). Original dataset size: 2,949,120
pixels = **23,592,960 bits**.

## 3. Public API (notebook cell: *Baseline & Evaluation*)

-   `uniform_encode(img, path, k) -> int`: writes the baseline file
    (35-bit header + `k` bits per pixel) and returns the number of file
    bits.
-   `uniform_decode(path) -> np.ndarray`: rebuilds the `uint8` image
    from the file only.
-   `evaluate_method(encode, decode, dataset, setting) -> list[dict]`:
    encodes and decodes every image through a real file; returns one row
    per image (`name`, `category`, `pixels`, `file_bits`, `sq_error`).
-   `summarize(rows) -> (CR, RMSE)`: total CR and RMSE of a group of
    rows (the whole dataset or one category).
-   `worst_file(rows) -> dict`: the image with the lowest CR.
-   `run_evaluation(dataset) -> dict`: evaluates the quadtree at every
    threshold in `SETTINGS` and the baseline at `k = 1…7`.
-   `print_overall_table(results)` and `print_category_table(results)`:
    the two result tables.
-   `save_results_csv(results, path)`: writes
    `outputs/evaluation/results.csv` (240 rows:
    `method, setting, image, category, pixels, file_bits, cr, rmse`),
    which Member 6 uses for the graphs.

## 4. Results

### 4.1 Overall results (whole dataset, 20 images)

  ---------------------------------------------------------------------------
  Method          Setting   Total file           CR         RMSE Worst file
                                  bits                           (lowest CR)
  ---------- ------------ ------------ ------------ ------------ ------------
  Quadtree        thr = 0   25,606,432        0.921        0.000 `cats_04`
                                                                 (0.868)

  Quadtree        thr = 8   13,993,504        1.686        1.398 `cats_04`
                                                                 (1.057)

  Quadtree       thr = 16    9,587,304        2.461        2.787 `cats_03`
                                                                 (1.405)

  Quadtree       thr = 32    5,502,224        4.288        5.452 `cats_03`
                                                                 (2.115)

  Quadtree       thr = 64    2,354,000       10.022       10.068 `night_05`
                                                                 (3.683)

  Uniform           k = 1    2,949,920        7.998       35.882 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 2    5,899,040        3.999       17.768 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 3    8,848,160        2.666        9.104 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 4   11,797,280        2.000        4.610 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 5   14,746,400        1.600        2.339 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 6   17,695,520        1.333        1.224 all images
                                                                 have the
                                                                 same CR

  Uniform           k = 7   20,644,640        1.143        0.707 all images
                                                                 have the
                                                                 same CR
  ---------------------------------------------------------------------------

The baseline spends `k` bits on every pixel, so all images have the same
CR (`≈ 8 / k`) and there is no worst image for it.

### 4.2 Results per category

**Quadtree (CR / RMSE)**

    Threshold beach            cats             coffee          night
  ----------- ---------------- ---------------- --------------- ---------------
            0 1.033 / 0.000    0.879 / 0.000    0.900 / 0.000   0.890 / 0.000
            8 2.088 / 1.403    1.237 / 1.248    1.844 / 1.450   1.841 / 1.478
           16 3.145 / 2.894    1.750 / 2.913    2.718 / 2.744   2.716 / 2.583
           32 6.174 / 5.572    3.178 / 6.099    4.474 / 5.196   4.296 / 4.863
           64 18.321 / 9.707   8.386 / 11.351   9.187 / 9.939   8.590 / 9.145

**Uniform quantizer (RMSE per category; the CR is the same for all
categories)**

    k      CR    beach     cats   coffee    night
  --- ------- -------- -------- -------- --------
    1   7.998   31.107   35.842   36.413   39.647
    2   3.999   17.663   18.778   17.593   16.993
    3   2.666    9.582    9.174    9.074    8.556
    4   2.000    4.640    4.663    4.563    4.573
    5   1.600    2.336    2.350    2.325    2.343
    6   1.333    1.221    1.225    1.224    1.225
    7   1.143    0.709    0.706    0.707    0.707

### 4.3 Best and worst compressed images (quadtree)

    Threshold Worst image (CR)     Best image (CR)
  ----------- -------------------- --------------------
            0 `cats_04` (0.868)    `beach_01` (1.14)
            8 `cats_04` (1.057)    `coffee_02` (3.18)
           16 `cats_03` (1.405)    `night_01` (4.70)
           32 `cats_03` (2.115)    `beach_01` (10.42)
           64 `night_05` (3.683)   `beach_01` (34.55)

At threshold 64 the per-image CR ranges from 3.68 to 34.55, a factor of
about 9. The baseline has no such spread. This shows that the quadtree
adapts to the content of each image.

## 5. Comparison with the Baseline

### 5.1 Same error, how much more compression?

For each quadtree point, the baseline CR at the **same RMSE** is
estimated by linear interpolation between the two neighbouring baseline
points (an approximation).

  -------------------------------------------------------------------------
  Quadtree        Quadtree (CR at   Baseline CR at the                 Gain
  setting         RMSE)                      same RMSE 
  --------------- --------------- -------------------- --------------------
  thr = 8         1.69 at 1.40                  ≈ 1.37               ≈ 1.2×

  thr = 16        2.46 at 2.79                  ≈ 1.68               ≈ 1.5×

  thr = 32        4.29 at 5.45                  ≈ 2.12               ≈ 2.0×

  thr = 64        10.02 at 10.07                ≈ 2.81               ≈ 3.6×
  -------------------------------------------------------------------------

### 5.2 Same compression, how much less error?

  Quadtree                            Nearest baseline point
  ----------------------------------- ---------------------------------
  CR 4.29, RMSE **5.45** (thr = 32)   CR 4.00, RMSE **17.77** (k = 2)
  CR 2.46, RMSE **2.79** (thr = 16)   CR 2.67, RMSE **9.10** (k = 3)

At the highest compression (thr = 64, CR = 10.0) the baseline cannot
follow: its best CR is 8.0 (k = 1) with an RMSE of 35.9.

### 5.3 Conclusions

-   The quadtree curve lies **below** the baseline curve at every lossy
    setting (`thr ≥ 8`), and the gap grows with the threshold. The
    requirement that the method must beat the uniform quantizer is met.
-   The reason is that the baseline treats every pixel the same way,
    while the quadtree stores flat regions (sky, sea, smooth
    backgrounds) as a few large blocks and spends its bits on edges and
    texture.
-   **`beach` compresses best** (CR 18.32 at thr = 64) because it has
    large smooth areas. **`cats` compresses worst** (CR 8.39) because
    fur is fine texture, so many blocks must be split.
-   **`thr = 0` is lossless but CR = 0.921 (\< 1):** each image is
    padded from 288 to 320 rows (11% more pixels to code) and the tree
    flags are added on top of 8 bits per pixel, so the file is larger
    than the original.
-   **Limitation:** in the near-lossless region (RMSE below about 1.2)
    the measured quadtree points (thr = 0 and 8) do not cover the gap,
    while the baseline reaches CR 1.33 and 1.14 with `k = 6` and
    `k = 7`. Smaller thresholds (for example 2 or 4) were not measured.

## 6. Verification

-   For every (method, setting, image), the returned file bits were
    checked against the real file size on disk (240 runs passed).
-   The baseline maximum pixel error was checked to be at most
    `step / 2` on a sample image, and the measured RMSE agrees with the
    theoretical `step / √12` (Section 1).
-   The quadtree totals in 4.1 are consistent with the per-image sample
    values reported by the decoder test (for example `beach_01`: CR
    34.55 at thr = 64, and the maximum error never exceeds the
    threshold).
-   All numbers in this section are produced by the evaluation cell of
    the notebook and saved in `outputs/evaluation/results.csv`.

## 7. Notes for the Other Stages

-   `results.csv` has one row per (method, setting, image) and is the
    input of Member 6's rate--distortion graphs and category analysis.
-   Total CR and total RMSE are computed exactly as defined in Section 2
    everywhere in the report, so tables and graphs agree.

## 8. Contribution

Member 5 implemented the uniform-quantizer baseline (encoder and decoder
with a real file format), the evaluation pipeline (CR from the actual
file size, RMSE, worst file, overall and per-category tables) for all
quadtree thresholds and for `k = 1…7`, verified the results, and
exported `results.csv` for the visualization stage.
