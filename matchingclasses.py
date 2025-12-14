import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def explore_dataset(dataset_path, dataset_name):
    """Recursively explore dataset structure and image distribution"""
    print(f"\n=== {dataset_name} Dataset Analysis ===")

    class_counts = {}

    for root, dirs, files in os.walk(dataset_path):
        folder_name = Path(root).name
        image_count = sum(
            file.lower().endswith(('.jpg', '.png'))
            for file in files
        )
        if image_count > 0:
            class_counts[folder_name] = class_counts.get(folder_name, 0) + image_count

    df = pd.DataFrame({
        'Class': list(class_counts.keys()),
        'Image_Count': list(class_counts.values())
    }).sort_values('Image_Count', ascending=False)

    print(f"Total Classes: {len(df)}")
    print(f"Total Images: {df['Image_Count'].sum()}")
    print(f"Average Images per Class: {df['Image_Count'].mean():.1f}")
    print("\nTop 10 Classes by Image Count:")
    print(df.head(10))

    # Optional: plot distribution
    df.plot(kind='bar', x='Class', y='Image_Count', figsize=(12, 6), legend=False)
    plt.title(f"{dataset_name} - Class Distribution")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    return df

# 🔹 Define correct dataset paths
plantvillage_path = r"D:\fypdataset\plant village dataset labeleld(claude)"
plantdoc_path = r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)"

# 🔹 Analyze both datasets
plantvillage_df = explore_dataset(plantvillage_path, "PlantVillage")
plantdoc_df = explore_dataset(plantdoc_path, "PlantDoc")

# 🔍 Find exact common classes
common_classes = set(plantvillage_df['Class']) & set(plantdoc_df['Class'])

print(f"\n=== Common Classes ===")
print(f"Number of common classes: {len(common_classes)}")
if common_classes:
    print("Classes found in both datasets:")
    for cls in sorted(common_classes):
        print("-", cls)
else:
    print("No exactly matching class names found.")
