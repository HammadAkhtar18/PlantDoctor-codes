import os

# Replace this with your dataset path
root_dir = r"D:\fypdataset\plant village dataset labeleld(claude)"

def print_structure(start_path, indent=""):
    for item in os.listdir(start_path):
        item_path = os.path.join(start_path, item)
        if os.path.isdir(item_path):
            print(f"{indent}📁 {item}/")
            print_structure(item_path, indent + "    ")
        else:
            if item.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                print(f"{indent}🖼️  {item}")

# Run it
print(f"🔍 Scanning dataset structure in:\n{root_dir}\n")
print_structure(root_dir)
