from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
from PIL import Image

ROOT = Path("data/raw")
IMAGE_DIR = ROOT / "images"
XML_DIR = ROOT / "annotations/xmls"
TRIMAP_DIR = ROOT / "annotations/trimaps"

records = []

for xml_file in XML_DIR.glob("*.xml"):
    root = ET.parse(xml_file).getroot()

    filename = root.findtext("filename")
    if not filename:
        continue

    image_path = next(
        (p for p in IMAGE_DIR.rglob(filename)),
        None
    )

    if image_path is None:
        continue

    with Image.open(image_path) as img:
        width, height = img.size

    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue

        records.append({
            "filename": filename,
            "breed": Path(filename).stem.rsplit("_", 1)[0],
            "animal": obj.findtext("name"),
            "width": width,
            "height": height,
            "xmin": int(box.findtext("xmin")),
            "ymin": int(box.findtext("ymin")),
            "xmax": int(box.findtext("xmax")),
            "ymax": int(box.findtext("ymax")),
            "trimap_available": (TRIMAP_DIR / f"{Path(filename).stem}.png").exists()
        })

df = pd.DataFrame(records)

df["bbox_area"] = (
    (df["xmax"] - df["xmin"]) *
    (df["ymax"] - df["ymin"])
)

df["image_area"] = df["width"] * df["height"]

df["bbox_ratio"] = df["bbox_area"] / df["image_area"]

output = Path("data/processed/animalvision_metadata.csv")
df.to_csv(output, index=False)

print("\n===== PREPROCESSING COMPLETE =====")
print("Total annotated objects:", len(df))
print("Unique images:", df["filename"].nunique())
print("Unique breeds:", df["breed"].nunique())
print("\nAnimal distribution:")
print(df["animal"].value_counts())
print("\nBreed distribution:")
print(df["breed"].value_counts())
print("\nSaved:", output)
