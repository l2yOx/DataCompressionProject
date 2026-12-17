# Data Compression Project — Quadtree Image Compression

## Setup

```bash
pip install -r requirements.txt
```

## Team Roles

### Member 1 – Dataset Collection, Preprocessing & Report Review

- Collect at least 20 photos from at least 4 different categories.
- Convert images to 8-bit grayscale.
- Resize images so the longest side is at most 512 pixels.
- Organize images into category folders.
- Implement `load_dataset()`.
- Prepare dataset thumbnails and description.
- Review the final report after all members submit their sections.
- Check consistency, completeness, formatting, and project requirements.

**Deliverables:** Prepared dataset, loading function, dataset documentation, and reviewed final report.

### Member 2 – Bitstream & File Handling

- Implement `write_bits(bits, path)`.
- Implement `read_bits(path)`.
- Define the binary file format and header structure.
- Store image dimensions and threshold in the header.
- Handle bit-to-byte conversion and final padding bits.
- Test reading and writing bitstreams.

**Deliverables:** Working bitstream functions, file format documentation, and test results.

### Member 3 – Quadtree Encoder

- Implement `encode_block(block, threshold)`.
- Apply the leaf condition: `max - min <= threshold`.
- Calculate and store the rounded average for each leaf.
- Split blocks into TL, TR, BL, and BR when necessary.
- Follow depth-first traversal.
- Test the encoder using the project example and sample blocks.

**Deliverables:** Working block encoder and test results.

### Member 4 – Quadtree Decoder

- Implement `decode_block(bits, pos, size)`.
- Read split and leaf information.
- Reconstruct image blocks using stored average values.
- Follow the same traversal order as the encoder.
- Test reconstruction with different thresholds.

**Deliverables:** Working block decoder and reconstructed sample images.

### Member 5 – Baseline & Evaluation

- Implement the Uniform Quantizer baseline for `k = 1` to `7`.
- Calculate Compression Ratio (CR) using actual file size.
- Calculate RMSE.
- Evaluate all required threshold settings.
- Identify the worst-compressed image.
- Prepare overall and per-category result tables.

**Deliverables:** Evaluation results and comparison tables.

### Member 6 – Visualization & Analysis

- Plot RMSE against CR for Quadtree and Uniform Quantizer.
- Create overall and per-category graphs.
- Analyze split and leaf bit percentages for different thresholds.
- Visualize block boundaries on 3 images.
- Analyze which image categories compress best and why.
- Answer the visual quality and blockiness questions.

**Deliverables:** Graphs, visualizations, and analysis.

### Member 7 – Image-Level Encoding, Decoding & Integration

- Implement `pad_image()` to pad images to multiples of 64.
- Divide images into 64×64 tiles in reading order.
- Implement `encode_image(img, path, setting)`.
- Implement `decode_image(path)`.
- Connect the image-level functions with the bitstream functions and Quadtree Encoder/Decoder.
- Rebuild the padded image and crop it to its original dimensions.
- Test the complete encoding and decoding pipeline.
- Integrate the final code and ensure all required functions work together.

**Deliverables:** Working image-level encoder/decoder, integrated code, and end-to-end test results.
