import os
import shutil
from pathlib import Path

# All 4 datasets
DATASET1 = "elephant-detection--1"
DATASET2 = "Elephant-Detection-4"
DATASET3 = "elephant-detection--2"
DATASET4 = "elephant-detection-h9pf7-2"
MERGED   = "elephant-merged"

splits = ["train", "valid", "test"]

# Clean old merged folder
if Path(MERGED).exists():
    shutil.rmtree(MERGED)
    print("Cleared old merged folder")

for split in splits:
    for sub in ["images", "labels"]:
        out_dir = Path(MERGED) / split / sub
        out_dir.mkdir(parents=True, exist_ok=True)

        for dataset in [DATASET1, DATASET2, DATASET3, DATASET4]:
            src = Path(dataset) / split / sub
            if not src.exists():
                print(f"Skipping missing: {src}")
                continue
            files = list(src.glob("*"))
            for f in files:
                dest = out_dir / f.name
                if dest.exists():
                    dest = out_dir / f"{dataset[:8]}_{f.name}"
                shutil.copy2(f, dest)
            print(f"Copied {len(files)} files to {out_dir}")

# Create final data.yaml
yaml_content = f"""path: {Path(MERGED).resolve()}
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['Elephant']
"""

with open(f"{MERGED}/data.yaml", "w") as f:
    f.write(yaml_content)

print("")
print("FINAL merge complete!")
print("Merged at:", Path(MERGED).resolve())
print("Total = ~6287 elephant images!")