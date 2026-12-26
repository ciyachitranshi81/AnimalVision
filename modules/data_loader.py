from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
IMAGE_DIR = RAW_DATA_DIR / "images"
ANNOTATION_FILE = RAW_DATA_DIR / "annotations" / "list.txt"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_metadata():
    """Load official Oxford-IIIT Pet dataset metadata."""

    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    records = []

    with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            if len(parts) != 4:
                continue

            image_name, class_id, species_id, breed_id = parts

            breed_name = re.sub(r"_\d+$", "", image_name)
            breed_name = breed_name.replace("_", " ").title()

            species = {
                "1": "Cat",
                "2": "Dog"
            }.get(species_id, "Unknown")

            image_path = IMAGE_DIR / f"{image_name}.jpg"

            records.append({
                "image_name": image_name,
                "breed": breed_name,
                "class_id": int(class_id),
                "species_id": int(species_id),
                "species": species,
                "breed_id": int(breed_id),
                "image_path": str(image_path),
                "image_exists": image_path.is_file()
            })

    return pd.DataFrame(records)


def generate_summary(df):
    """Generate useful dataset statistics."""

    return {
        "total_records": len(df),
        "existing_images": int(df["image_exists"].sum()),
        "missing_images": int((~df["image_exists"]).sum()),
        "unique_breeds": int(df["breed"].nunique()),
        "unique_classes": int(df["class_id"].nunique()),
        "species_distribution": (
            df["species"].value_counts().to_dict()
        ),
        "breed_distribution": (
            df["breed"].value_counts().sort_values(
                ascending=False
            ).to_dict()
        )
    }


def save_processed_data(df):
    """Save cleaned metadata for dashboard use."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "animal_metadata.csv"

    df.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":
    metadata = load_metadata()
    summary = generate_summary(metadata)

    print("\n========== ANIMALVISION DATASET REPORT ==========")

    for key, value in summary.items():
        print(f"\n{key.replace('_', ' ').title()}:")
        print(value)

    output_file = save_processed_data(metadata)

    print("\n==============================================")
    print(f"Processed metadata saved to: {output_file}")
    print("Data loader completed successfully!")
