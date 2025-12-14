import os
from pathlib import Path
import pandas as pd
from difflib import SequenceMatcher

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

    return df

def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

# 🔹 Dataset paths
plantvillage_path = r"D:\fypdataset\plant village dataset labeleld(claude)"
plantdoc_path = r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)"

# 🔹 Load datasets
plantvillage_df = explore_dataset(plantvillage_path, "PlantVillage")
plantdoc_df = explore_dataset(plantdoc_path, "PlantDoc")

village_classes = plantvillage_df['Class'].tolist()
doc_classes = plantdoc_df['Class'].tolist()

# 🔍 Fuzzy match class names
matches = []
for class1 in village_classes:
    for class2 in doc_classes:
        sim = similar(class1, class2)
        if sim > 0.8:
            matches.append((class1, class2, round(sim * 100, 1)))  # percentage

# 🔽 Save to CSV
matches_df = pd.DataFrame(matches, columns=["PlantVillage_Class", "PlantDoc_Class", "Similarity_%"])
matches_df.sort_values("Similarity_%", ascending=False, inplace=True)
matches_df.to_csv("class_matches.csv", index=False)

# 📋 Print
print(f"\n=== Fuzzy Matched Classes (Saved to class_matches.csv) ===")
if matches_df.empty:
    print("No similar classes found.")
else:
    print(matches_df.to_string(index=False))
#