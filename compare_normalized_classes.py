import os
from pathlib import Path
import pandas as pd
import re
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

def normalize_class_name(name):
    """Clean and normalize class names for better matching"""
    name = name.lower()
    name = name.replace("___", " ")
    name = name.replace("_", " ")
    name = re.sub(r"\bleaf\b", "", name)  # remove 'leaf'
    name = re.sub(r"\s+", " ", name)      # remove extra spaces
    return name.strip()

def similarity(a, b):
    """Compute similarity between two strings"""
    return SequenceMatcher(None, a, b).ratio()

# 🔹 Dataset paths
plantvillage_path = r"D:\fypdataset\plant village dataset labeleld(claude)"
plantdoc_path = r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)"

# 🔹 Load datasets
plantvillage_df = explore_dataset(plantvillage_path, "PlantVillage")
plantdoc_df = explore_dataset(plantdoc_path, "PlantDoc")

# 🔹 Prepare class lists and normalize them
village_classes = plantvillage_df['Class'].tolist()
doc_classes = plantdoc_df['Class'].tolist()

village_map = {cls: normalize_class_name(cls) for cls in village_classes}
doc_map = {cls: normalize_class_name(cls) for cls in doc_classes}

# 🔍 Match based on normalized names
matches = []
for pv_raw, pv_norm in village_map.items():
    for pd_raw, pd_norm in doc_map.items():
        sim = similarity(pv_norm, pd_norm)
        if sim > 0.8:
            matches.append((pv_raw, pd_raw, pv_norm, pd_norm, round(sim * 100, 1)))

# 🔽 Save to CSV
columns = ["PlantVillage_Class", "PlantDoc_Class", "Normalized_PlantVillage", "Normalized_PlantDoc", "Similarity_%"]
matches_df = pd.DataFrame(matches, columns=columns)
matches_df.sort_values("Similarity_%", ascending=False, inplace=True)
matches_df.to_csv("normalized_class_matches.csv", index=False)

# 📋 Print
print(f"\n=== Normalized & Fuzzy Matched Classes (Saved to normalized_class_matches.csv) ===")
if matches_df.empty:
    print("No similar classes found.")
else:
    print(matches_df[["PlantVillage_Class", "PlantDoc_Class", "Similarity_%"]].to_string(index=False))
