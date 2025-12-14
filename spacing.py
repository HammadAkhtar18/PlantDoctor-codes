import os

# change this to the path of your dataset
root = "PlantVillage-Color Images - Copy"

for path, dirs, files in os.walk(root):
    for filename in files:
        # strip spaces at the end of the filename
        new_name = filename.rstrip()
        if new_name != filename:
            old_path = os.path.join(path, filename)
            new_path = os.path.join(path, new_name)
            print(f"Renaming: {old_path} -> {new_path}")
            os.rename(old_path, new_path)

print("✅ Cleanup complete. All trailing spaces removed.")
