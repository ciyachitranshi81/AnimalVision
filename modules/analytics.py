from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "animal_image_features.csv"
)


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Run image preprocessing before analytics."
        )

    return pd.read_csv(DATA_FILE)


def get_overview(df):
    valid = df[df["image_valid"] == True]

    return {
        "total_images": len(df),
        "valid_images": len(valid),
        "invalid_images": len(df) - len(valid),
        "total_breeds": df["breed"].nunique(),
        "total_species": df["species"].nunique(),
        "average_width": round(valid["width"].mean(), 2),
        "average_height": round(valid["height"].mean(), 2),
        "average_file_size_kb": round(
            valid["file_size_kb"].mean(), 2
        )
    }


def get_species_distribution(df):
    return (
        df.groupby("species")
        .size()
        .reset_index(name="image_count")
    )


def get_breed_distribution(df):
    return (
        df.groupby(["species", "breed"])
        .size()
        .reset_index(name="image_count")
        .sort_values("image_count", ascending=False)
    )


def get_image_dimension_analysis(df):
    valid = df[df["image_valid"] == True]

    return (
        valid.groupby("species")
        .agg(
            average_width=("width", "mean"),
            average_height=("height", "mean"),
            average_file_size_kb=("file_size_kb", "mean")
        )
        .round(2)
        .reset_index()
    )


def get_class_imbalance(df):
    distribution = get_breed_distribution(df)

    distribution["percentage"] = (
        distribution["image_count"]
        / distribution["image_count"].sum()
        * 100
    ).round(2)

    return distribution


if __name__ == "__main__":
    dataset = load_dataset()

    print("\n========== ANIMALVISION ANALYTICS ==========")

    print("\nOverview:")
    print(get_overview(dataset))

    print("\nSpecies distribution:")
    print(get_species_distribution(dataset).to_string(index=False))

    print("\nTop 10 breeds:")
    print(
        get_breed_distribution(dataset)
        .head(10)
        .to_string(index=False)
    )

    print("\nImage dimension analysis:")
    print(get_image_dimension_analysis(dataset).to_string(index=False))

    print("\nClass imbalance:")
    print(
        get_class_imbalance(dataset)
        .to_string(index=False)
    )
