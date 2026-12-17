# Dataset Collection and Preprocessing

**Team 12 · Problem 2 (Quadtree Compression)**

## 1. Dataset description

The dataset contains 20 photographs taken by a team member with a phone camera. They are organized into 4 categories of 5 photos each: `cats`, `night` (low light), `coffee`, and `beach`. The categories were chosen to cover different image content: fine texture (cat fur), very dark scenes with noise (night), objects with smooth backgrounds (coffee), and large smooth regions such as sky and sea combined with detailed areas (beach).

*Figure 1. Thumbnails of the 20 preprocessed grayscale images.*

## 2. Preprocessing

Every original photo went through the same steps, implemented in `preprocess_image()`:

- **Orientation fix:** EXIF rotation is applied so that phone photos are not stored sideways.
- **Grayscale:** the image is converted to 8 bits per pixel (mode `"L"`).
- **Resize:** if the longest side is larger than 512 pixels, the image is scaled down with the aspect ratio kept (Lanczos filter), so the longest side becomes exactly 512. Smaller images are not enlarged.
- **Storage:** the result is saved as PNG in `dataset/<category>/` with clean names (`cats_01.png` … `beach_05.png`). PNG is used only to store the prepared dataset; it is never used as a compressed output.

The Pillow library is used only to read, convert and resize the images, as allowed by the project rules.

## 3. Loading function

`load_dataset()` reads all PNG files in a fixed (sorted) order and returns a list of dictionaries. Each item has the keys `name`, `category`, `image` (a 2-D `uint8` NumPy array), `height` and `width`. The sorted order guarantees that every team member gets the same image order and therefore comparable results.

Validation checks run on the loaded data: 20 images in total, 5 per category, every image is 2-D, `dtype` is `uint8`, and the longest side is at most 512. All checks passed.

## 4. Dataset summary

| Category | Images | Size (H×W) | Pixels / image | Total pixels |
| --- | ---: | --- | ---: | ---: |
| cats | 5 | 288×512 | 147,456 | 737,280 |
| night (low light) | 5 | 288×512 | 147,456 | 737,280 |
| coffee | 5 | 288×512 | 147,456 | 737,280 |
| beach | 5 | 288×512 | 147,456 | 737,280 |
| **Total** | **20** | — | — | **2,949,120** |

All images have the same size, 288×512 pixels (16:9). Total original size: 2,949,120 pixels = 23,592,960 bits (8 bits per pixel).

## 5. Notes for the other stages

- The compression ratio must be computed as `CR = 8 × pixels / file bits`, using the pixel counts above and not the size of the PNG files.
- The width 512 is a multiple of 64, but the height 288 is not (288 = 4.5 × 64). Every image is therefore padded to 512×320 by repeating its edge pixels before the quadtree tiles are built, and the padding is cropped after decoding.

## 6. Contribution

Member 1 collected and organized the photographs, implemented the preprocessing pipeline and `load_dataset()`, prepared the thumbnails and the dataset description above, and will review the final report for consistency, completeness, formatting and compliance with the project requirements.
