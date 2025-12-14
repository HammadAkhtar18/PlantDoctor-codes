from PIL import Image
import os

def check_image_dimensions(root_dir):
    dimensions = {}
    total = 0

    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(root, file)
                try:
                    with Image.open(path) as img:
                        size = img.size  # (width, height)
                        dimensions[size] = dimensions.get(size, 0) + 1
                        total += 1
                except Exception as e:
                    print(f"❌ Failed to open {path}: {e}")

    print(f"\n🔍 Total images checked: {total}")
    print("📏 Image dimensions found:")
    for size, count in dimensions.items():
        print(f"  {size}: {count} image(s)")

    if len(dimensions) == 1:
        print("\n✅ All images have the same dimensions.")
    else:
        print("\n⚠️ Images have different dimensions. You may need to resize them.")

# Example usage
check_image_dimensions(r"D:\fypdataset\plant village dataset labeleld(claude)\PlantVillage Dataset (Labeled)\Color Images")
