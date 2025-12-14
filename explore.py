import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def explore_dataset(dataset_path, dataset_name):
    """Recursively explore dataset structure and image distribution"""
    print(f"\n=== {dataset_name} Dataset Analysis ===")

    class_counts = {}

    # Go through all subdirectories
    for root, dirs, files in os.walk(dataset_path):
        folder_name = Path(root).name
        image_count = sum(
            file.lower().endswith(('.jpg', '.png'))
            for file in files
        )
        if image_count > 0:
            class_counts[folder_name] = class_counts.get(folder_name, 0) + image_count

    classes = list(class_counts.keys())
    image_counts = list(class_counts.values())

    # Create DataFrame
    df = pd.DataFrame({
        'Class': classes,
        'Image_Count': image_counts
    }).sort_values('Image_Count', ascending=False)

    # Print summary
    print(f"Total Classes: {len(classes)}")
    print(f"Total Images: {sum(image_counts)}")
    print(f"Average Images per Class: {sum(image_counts)/len(classes):.1f}")
    print("\nTop 10 Classes by Image Count:")
    print(df.head(10))

    # Plot
    df.plot(kind='bar', x='Class', y='Image_Count', figsize=(12, 6), legend=False)
    plt.title(f"{dataset_name} - Class Distribution")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    return df

# ✅ Use correct paths to top-level folders
plantvillage_df = explore_dataset(
    r"D:\fypdataset\plant village dataset labeleld(claude)", "PlantVillage"
)

plantdoc_df = explore_dataset(
    r"D:\fypdataset\PlantDoc-Dataset-master(claude-github)", "PlantDoc"
)
