import os
import shutil

# 🔧 Replace these with your actual paths
color_dataset_path =r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Color Images"
grayscale_dataset_path = r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Grayscale Images"

merged_dataset_path = r"D:\fypdataset\Merged"

# Loop through each class folder in the color dataset
for class_name in os.listdir(color_dataset_path):
    color_class_path = os.path.join(color_dataset_path, class_name)
    gray_class_path = os.path.join(grayscale_dataset_path, class_name)
    merged_class_path = os.path.join(merged_dataset_path, class_name)

    # Skip if it's not a folder or doesn't exist in both
    if not os.path.isdir(color_class_path) or not os.path.isdir(gray_class_path):
        print(f"⚠️ Skipping: {class_name}")
        continue

    # Create the target merged class folder
    os.makedirs(merged_class_path, exist_ok=True)

    # 👉 Copy color images directly
    for file in os.listdir(color_class_path):
        src = os.path.join(color_class_path, file)
        dst = os.path.join(merged_class_path, file)
        shutil.copy(src, dst)

    # 👉 Copy grayscale images with renamed filenames
    for file in os.listdir(gray_class_path):
        name, ext = os.path.splitext(file)
        new_name = f"{name}_gray{ext}"
        src = os.path.join(gray_class_path, file)
        dst = os.path.join(merged_class_path, new_name)
        shutil.copy(src, dst)

    print(f"✅ Merged class: {class_name}")

print("🎉 All classes merged successfully!")
