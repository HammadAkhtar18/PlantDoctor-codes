import os

# 🔍 Set path to your segmented images folder
segmented_path = r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Segmented Images"

# ✅ Check if path exists
if not os.path.exists(segmented_path):
    print(f"❌ Path does not exist: {segmented_path}")
else:
    # 🗂️ List all class folders (subdirectories)
    class_names = [d for d in os.listdir(segmented_path) if os.path.isdir(os.path.join(segmented_path, d))]
    print(f"✅ Found {len(class_names)} classes in segmented dataset.")
    print("📂 Classes:", class_names)
