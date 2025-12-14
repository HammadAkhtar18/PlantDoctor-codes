import os
import shutil
from pathlib import Path

# Paths to datasets
plantvillage = r"D:\fypdataset\plant village dataset labeleld(claude)"
plantdoc = r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)"
plantcity = r"D:\fypdataset\PlantCity A Comprehensive Image Based on Multi Cro"

# Destination merged dataset
merged_root = r"D:\fypdataset\MergedDataset"
os.makedirs(merged_root, exist_ok=True)

# 100% matched class mapping (merged class name: [(dataset, original_class_folder), ...])
merged_classes = {
    "Tomato_Bacterial_Spot": [
        (plantvillage, "Tomato___Bacterial_spot"),
        (plantdoc, "Tomato leaf bacterial spot"),
        (plantcity, "tomato_bacterial_spot")
    ],
    "Tomato_Late_Blight": [
        (plantvillage, "Tomato___Late_blight"),
        (plantdoc, "Tomato leaf late blight"),
        (plantcity, "tomato_late_blight")
    ],
    "Tomato_Leaf_Mold": [
        (plantvillage, "Tomato___Leaf_Mold"),
        (plantdoc, "Tomato mold leaf"),
        (plantcity, "tomato_leaf_mold")
    ],
    "Tomato_Septoria_Leaf_Spot": [
        (plantvillage, "Tomato___Septoria_leaf_spot"),
        (plantdoc, "Tomato Septoria leaf spot"),
        (plantcity, "tomato_septoria_leaf")
    ],
    "Tomato_Early_Blight": [
        (plantvillage, "Tomato___Early_blight"),
        (plantdoc, "Tomato Early blight leaf"),
        (plantcity, "tomato_early_blight")
    ],
    "Tomato_Healthy": [
        (plantvillage, "Tomato___healthy"),
        (plantcity, "tomato_healthy_leaf")
    ],
    "Potato_Early_Blight": [
        (plantvillage, "Potato___Early_blight"),
        (plantdoc, "Potato leaf early blight")
    ],
    "Potato_Late_Blight": [
        (plantvillage, "Potato___Late_blight"),
        (plantdoc, "Potato leaf late blight")
    ],
    "Grape_Black_Rot": [
        (plantvillage, "Grape___Black_rot"),
        (plantdoc, "grape leaf black rot")
    ],
    "Corn_Gray_Leaf_Spot": [
        (plantdoc, "Corn Gray leaf spot"),
        (plantcity, "Corn gray leaf spot")
    ]
}

# Helper: copy images
def copy_images(src_dir, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    for file in os.listdir(src_dir):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            shutil.copy2(os.path.join(src_dir, file), os.path.join(dest_dir, file))

# Step 1: Handle merged classes
used_paths = set()
for new_class, sources in merged_classes.items():
    merged_dir = os.path.join(merged_root, new_class)
    for base_path, original_class in sources:
        src = os.path.join(base_path, original_class)
        if os.path.exists(src):
            used_paths.add((base_path, original_class))
            copy_images(src, merged_dir)

# Step 2: Add all other classes not used in merged_classes
def add_remaining_classes(base_path):
    for root, dirs, _ in os.walk(base_path):
        for cls in dirs:
            class_path = os.path.join(root, cls)
            if (base_path, cls) in used_paths:
                continue
            merged_dir = os.path.join(merged_root, Path(cls).name.replace(" ", "_"))
            copy_images(class_path, merged_dir)

add_remaining_classes(plantvillage)
add_remaining_classes(plantdoc)
add_remaining_classes(plantcity)

print("\n✅ MergedDataset created successfully!")
