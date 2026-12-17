
import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Define dataset paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "dataset" / "raw" / "real_and_fake_face"
DATASET_DIR = BASE_DIR / "dataset"

# 2. Define categories
categories = ["training_real", "training_fake"]

# 3. Supported image formats
image_extensions = {".jpg", ".jpeg", ".png"}

# 4. Check source folders
for category in categories:
    folder = RAW_DIR / category

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

# 5. Check destination folders are empty
splits = ["train", "validation", "test"]

for split in splits:
    for label in ["real", "fake"]:
        destination = DATASET_DIR / split / label

        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(
                f"{destination} is not empty. "
                "Please check it before running again."
            )

# 6. Create folders and split images
for category in categories:

    label = "real" if category == "training_real" else "fake"

    source_folder = RAW_DIR / category

    images = [
        file for file in source_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    print(f"\nProcessing {label.upper()} images...")
    print(f"Total images found: {len(images)}")

    # 70% training and 30% temporary
    train_images, temp_images = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )

    # Divide remaining images equally
    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=42
    )

    image_groups = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    # 7. Copy images into destination folders
    for split, files in image_groups.items():

        destination = DATASET_DIR / split / label
        destination.mkdir(parents=True, exist_ok=True)

        for image_file in files:
            shutil.copy2(
                image_file,
                destination / image_file.name
            )

        print(f"{split}: {len(files)} images copied")

# 8. Display final dataset summary
print("\n========== DATASET SUMMARY ==========")

for split in splits:
    for label in ["real", "fake"]:

        folder = DATASET_DIR / split / label

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in image_extensions
        )

        print(f"{split.upper()} - {label.upper()}: {count}")

print("\nDataset preparation completed successfully!")
