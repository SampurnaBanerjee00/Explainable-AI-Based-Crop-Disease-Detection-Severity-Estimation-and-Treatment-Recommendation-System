import os
import shutil

# Correct path pointing to the inner folder containing train and valid
DATASET_ROOT = "New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"

splits = ["train", "valid"]
TARGET_PREFIXES = ("Tomato", "Potato", "Corn")

for split in splits:
    split_path = os.path.join(DATASET_ROOT, split)
    if not os.path.exists(split_path):
        print(f"Skipping {split_path} (not found)")
        continue
        
    print(f"\nCleaning '{split}' folder...")
    folders = os.listdir(split_path)
    
    deleted_count = 0
    kept_count = 0
    
    for folder in folders:
        if folder.startswith(TARGET_PREFIXES):
            kept_count += 1
        else:
            folder_to_delete = os.path.join(split_path, folder)
            shutil.rmtree(folder_to_delete)
            deleted_count += 1
            print(f"  [-] Removed: {folder}")
            
    print(f"Finished {split}: Kept {kept_count} target folders, Deleted {deleted_count} unrelated folders.")

print("\nDataset cleaning completed successfully!")