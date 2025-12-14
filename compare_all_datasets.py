import os
from pathlib import Path
import pandas as pd
import re
from difflib import SequenceMatcher

def explore_dataset(dataset_path, dataset_name):
    """Recursively count images in subfolders (classes)"""
    print(f"\n=== {dataset_name} Dataset Analysis ===")
    class_counts = {}

    for root, dirs, files in os.walk(dataset_path):
        folder_name = Path(root).name
        image_count = sum(
            file.lower().endswith(('.jpg', '.png', '.jpeg'))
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

def normalize(name):
    """Normalize class names for better matching"""
    name = name.lower()
    name = name.replace("___", " ")
    name = name.replace("_", " ")
    name = re.sub(r"\bleaf\b", "", name)
    name = re.sub(r"\bcrop\b", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name

def similarity(a, b):
    """Return similarity between two class names"""
    return SequenceMatcher(None, a, b).ratio()

def fuzzy_match(dataset_a, dataset_b, name_a, name_b):
    """Return list of similar class matches between two datasets"""
    matches = []
    map_a = {cls: normalize(cls) for cls in dataset_a}
    map_b = {cls: normalize(cls) for cls in dataset_b}

    for raw_a, norm_a in map_a.items():
        for raw_b, norm_b in map_b.items():
            sim = similarity(norm_a, norm_b)
            if sim > 0.8:
                matches.append((name_a, raw_a, name_b, raw_b, round(sim * 100, 1)))
    return matches

# === Paths ===
pv_path = r"D:\fypdataset\plant village dataset labeleld(claude)"
pd_path = r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)"
pc_path = r"D:\fypdataset\PlantCity A Comprehensive Image Based on Multi Cro"

# === Analyze datasets ===
pv_df = explore_dataset(pv_path, "PlantVillage")
pd_df = explore_dataset(pd_path, "PlantDoc")
pc_df = explore_dataset(pc_path, "PlantCity")

# === Match classes ===
matches = []
matches += fuzzy_match(pv_df['Class'], pd_df['Class'], "PlantVillage", "PlantDoc")
matches += fuzzy_match(pv_df['Class'], pc_df['Class'], "PlantVillage", "PlantCity")
matches += fuzzy_match(pd_df['Class'], pc_df['Class'], "PlantDoc", "PlantCity")

# === Save to CSV ===
match_df = pd.DataFrame(matches, columns=[
    "Dataset_A", "Class_A", "Dataset_B", "Class_B", "Similarity_%"
])
match_df.sort_values("Similarity_%", ascending=False, inplace=True)
match_df.to_csv("all_dataset_class_matches.csv", index=False)

# === Display Top Matches ===
print("\n=== Fuzzy Matched Classes Across Datasets (Saved to all_dataset_class_matches.csv) ===")
if match_df.empty:
    print("No matches found.")
else:
    print(match_df.head(20).to_string(index=False))
