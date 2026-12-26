from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from modules.data_loader import load_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def extract_image_features(image_path):
    """Extract technical features from an image."""

    path = Path(image_path)

    result = {
        "width": None,
        "height": None,
        "format": None,
        "mode": None,
        "aspect_ratio": None,
        "file_size_kb": None,
        "image_valid": False
    }

    if not path.exists():
        return result

    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            width, height = image.size

            result.update({
                "width": width,
                "height": height,
                "format": image.format,
                "mode": image.mode,
                "aspect_ratio": round(width / height, 3),
                "file_size_kb": round(
                    path.stat().st_size / 1024, 2
                ),
                "image_valid": True
            })

    except (OSError, ValueError, UnidentifiedImageError):
        pass

    return result


def build_image_dataset():
    """Combine official metadata with image features."""

    metadata = load_metadata()

    features = [
        extract_image_features(path)
        for path in metadata["image_path"]
    ]

    feature_df = pd.DataFrame(features)

    dataset = pd.concat(
        [metadata.reset_index(drop=True), feature_df],
        axis=1
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "animal_image_features.csv"

    dataset.to_csv(output_path, index=False)

    return dataset, output_path


if __name__ == "__main__":
    print("Starting AnimalVision image preprocessing...")

    dataset, output_path = build_image_dataset()

    print("\n========== IMAGE PREPROCESSING REPORT ==========")
    print(f"Total records: {len(dataset)}")
    print(f"Valid images: {dataset['image_valid'].sum()}")
    print(f"Invalid images: {(~dataset['image_valid']).sum()}")

    print("\nImage dimensions:")
    print(dataset[["width", "height"]].describe())

    print("\nImage formats:")
    print(dataset["format"].value_counts(dropna=False))

    print("\nColour modes:")
    print(dataset["mode"].value_counts(dropna=False))

    print(f"\nSaved dataset: {output_path}")
    print("Preprocessing completed!")
