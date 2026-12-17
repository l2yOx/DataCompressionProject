"""Member 1: Dataset Collection, Preprocessing, and Loading."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ORIGINAL_FOLDER = PROJECT_ROOT / "data" / "original_images"
DATASET_FOLDER = PROJECT_ROOT / "data" / "dataset"
THUMBNAILS_FOLDER = PROJECT_ROOT / "data" / "thumbnails"

CATEGORIES = ["cats", "night", "coffee", "beach"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_image(input_path: Path, output_path: Path, max_side: int = 512) -> Image.Image:
    """Fix EXIF orientation, convert to 8-bit grayscale, resize if needed, and save as PNG."""
    img = Image.open(input_path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")

    width, height = img.size
    longest_side = max(width, height)
    if longest_side > max_side:
        scale = max_side / longest_side
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

    img.save(output_path)
    return img


def preprocess_dataset(
    original_folder: Path = ORIGINAL_FOLDER,
    dataset_folder: Path = DATASET_FOLDER,
    max_side: int = 512,
) -> None:
    """Preprocess all raw images from original_folder into dataset_folder."""
    for category in CATEGORIES:
        input_folder = Path(original_folder) / category
        output_folder = Path(dataset_folder) / category
        output_folder.mkdir(parents=True, exist_ok=True)

        for old_file in output_folder.glob("*.png"):
            old_file.unlink()

        image_paths = sorted(
            p for p in input_folder.iterdir()
            if p.suffix.lower() in VALID_EXTENSIONS
        )
        for i, image_path in enumerate(image_paths, 1):
            output_path = output_folder / f"{category}_{i:02d}.png"
            preprocess_image(image_path, output_path, max_side=max_side)


def load_dataset(dataset_path: Path = DATASET_FOLDER) -> list[dict]:
    """Load all preprocessed PNG images in sorted order."""
    dataset = []
    for category in CATEGORIES:
        category_path = Path(dataset_path) / category
        for image_path in sorted(category_path.glob("*.png")):
            img = Image.open(image_path).convert("L")
            img_array = np.array(img, dtype=np.uint8)
            dataset.append({
                "name": image_path.name,
                "category": category,
                "image": img_array,
                "height": img_array.shape[0],
                "width": img_array.shape[1],
            })
    return dataset


def validate_dataset(images: list[dict]) -> None:
    """Validate that loaded images meet project format and dimension requirements."""
    category_counts = {}
    for item in images:
        category = item["category"]
        img = item["image"]
        category_counts[category] = category_counts.get(category, 0) + 1
        assert len(img.shape) == 2, f"{item['name']} is not 2-D"
        assert img.dtype == np.uint8, f"{item['name']} dtype is {img.dtype}, expected uint8"
        assert max(img.shape) <= 512, f"{item['name']} exceeds 512px: {img.shape}"

    print(f"Total images: {len(images)}")
    for category, count in category_counts.items():
        print(f"  {category}: {count}")
    print("All validation checks passed!")


if __name__ == "__main__":
    loaded = load_dataset()
    validate_dataset(loaded)
