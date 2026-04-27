import os

ROOT_PATH = "."


def explore_py_files(path, level=0):
    indent = " " * 4 * level
    folder_name = os.path.basename(path) if level != 0 else "PROJECT_ROOT"

    py_files = [f for f in os.listdir(path) if f.endswith(".py")]

    # Print folder only if it has .py files or subfolders
    if py_files:
        print(f"{indent}📂 {folder_name}")

        for f in py_files:
            print(f"{indent}    📄 {f}")

    # Recurse into subfolders
    for item in os.listdir(path):
        full_path = os.path.join(path, item)
        if os.path.isdir(full_path):
            explore_py_files(full_path, level + 1)


def summarize_modules(path):
    print("\n🔍 Key Modules Detected:\n")

    keywords = ["encoder", "synthesizer", "vocoder", "utils"]

    for root, dirs, _ in os.walk(path):
        for d in dirs:
            for key in keywords:
                if key in d.lower():
                    print(f"✅ {key.upper()} module → {os.path.join(root, d)}")


if __name__ == "__main__":
    print("\n=== PYTHON FILE STRUCTURE ===\n")
    explore_py_files(ROOT_PATH)

    summarize_modules(ROOT_PATH)