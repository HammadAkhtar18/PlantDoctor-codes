import os
import shutil
from PIL import Image

dataset_dir = r"D:\fypdataset\PlantDoc-Dataset-master"
output_dir = r"D:\fypdataset\PlantDoc-Cleaned"
os.makedirs(output_dir, exist_ok=True)

count = 0

# Go through train and test folders
for folder_type in ['train', 'test']:
    source_folder = os.path.join(dataset_dir, folder_type)
    target_folder = os.path.join(output_dir, folder_type)
    os.makedirs(target_folder, exist_ok=True)

    for class_name in os.listdir(source_folder):
        class_path = os.path.join(source_folder, class_name)
        if not os.path.isdir(class_path):
            continue

        # Create new class folder
        clean_class_name = class_name.strip().replace(" ", "_").lower()
        new_class_path = os.path.join(target_folder, clean_class_name)
        os.makedirs(new_class_path, exist_ok=True)

        for i, filename in enumerate(os.listdir(class_path)):
            old_file = os.path.join(class_path, filename)

            # Only process image files
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            try:
                # Check if image is valid
                img = Image.open(old_file)
                img.verify()

                # Rename to short name
                new_filename = f"{clean_class_name}_{i:04}.jpg"
                new_file = os.path.join(new_class_path, new_filename)
                shutil.copy(old_file, new_file)
                count += 1
            except:
                print(f"Skipped corrupt or unreadable: {old_file}")

print(f"\n✅ Cleaning complete. Total images copied: {count}")
