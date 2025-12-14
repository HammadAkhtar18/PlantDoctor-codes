import os
import re
import sys

# === CONFIG ===
DATASET_DIR = r"D:\fypdataset\PlantDoc-Dataset-master"  # full absolute path
DRY_RUN = False  # True = only preview, False = actually rename

# forbidden chars in filenames for Kaggle/ZIP
FORBIDDEN_CHARS = r'[&=%?,]'


def sanitize_filename(name):
    base, ext = os.path.splitext(name)
    clean_base = re.sub(FORBIDDEN_CHARS, "_", base)
    clean_base = clean_base.strip().strip(".")
    return f"{clean_base}{ext}"


def winpath(path):
    if sys.platform.startswith("win"):
        abs_path = os.path.abspath(path)
        if not abs_path.startswith("\\\\?\\"):
            return "\\\\?\\" + abs_path
    return path


def clean_forbidden_chars(root_dir):
    renamed = []
    for root, _, files in os.walk(root_dir):
        for f in files:
            if re.search(FORBIDDEN_CHARS, f):
                old_path = os.path.join(root, f)
                new_name = sanitize_filename(f)
                new_path = os.path.join(root, new_name)

                counter = 1
                while os.path.exists(winpath(new_path)):
                    base, ext = os.path.splitext(new_name)
                    new_name = f"{base}_{counter}{ext}"
                    new_path = os.path.join(root, new_name)
                    counter += 1

                if not DRY_RUN:
                    try:
                        os.rename(winpath(old_path), winpath(new_path))
                    except FileNotFoundError:
                        print(f"[WARN] Couldn’t access: {old_path}")
                        continue

                renamed.append((old_path, new_path))

    print(f"\n✅ Finished sanitizing filenames under: {root_dir}")
    if renamed:
        print(f"Renamed {len(renamed)} files with forbidden characters.")
        for old, new in renamed[:10]:
            print(f"- {old} → {new}")
        if len(renamed) > 10:
            print(f"... and {len(renamed) - 10} more.")
    else:
        print("No forbidden characters found.")
    return renamed


if __name__ == "__main__":
    clean_forbidden_chars(DATASET_DIR)
