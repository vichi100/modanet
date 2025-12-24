import os
import zipfile
import requests
import fiftyone as fo
from tqdm import tqdm

DATASET_NAME = "modanet"
IMAGES_URL = "https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip"
IMAGES_DIR = "images"
ANNOTATIONS_PATH = "annotations/modanet2018_instances_train.json"

def download_file(url, filename):
    """Downloads a file with a progress bar."""
    response = requests.get(url, stream=True)
    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024 # 1MB
    progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)
    
    with open(filename, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()

def main():
    # 1. Check if dataset already exists in FiftyOne
    if DATASET_NAME in fo.list_datasets():
        print(f"Dataset '{DATASET_NAME}' already exists in FiftyOne.")
        dataset = fo.load_dataset(DATASET_NAME)
        print(dataset)
        return

    # 2. Check/Download images
    if not os.path.exists(IMAGES_DIR):
        print(f"'{IMAGES_DIR}' directory not found.")
        zip_path = "images.zip"
        
        if not os.path.exists(zip_path):
             print(f"Downloading images from {IMAGES_URL}...")
             download_file(IMAGES_URL, zip_path)
        
        print("Verifying zip structure...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Check if all files are inside a single top-level directory
            file_list = zip_ref.namelist()
            top_level_dirs = {f.split('/')[0] for f in file_list if '/' in f}
            
            # If all files share a common directory (e.g., 'images/'), extract to current dir
            # If they are flat or mixed, extract to IMAGES_DIR
            if len(top_level_dirs) == 1 and list(top_level_dirs)[0] == IMAGES_DIR:
                print(f"Zip contains top-level '{IMAGES_DIR}' folder. Extracting to current directory...")
                zip_ref.extractall(".")
            else:
                print(f"Zip structure uncertain or flat. Extracting to '{IMAGES_DIR}'...")
                zip_ref.extractall(IMAGES_DIR)
        
        # Optional: cleanup zip
        # os.remove(zip_path)
    else:
        print(f"'{IMAGES_DIR}' directory found. Skipping download.")

    # 3. Load into FiftyOne
    print("Loading dataset into FiftyOne...")
    # The zip might verify extraction structure (often creates a 'coco_text' or similar, 
    # but based on the user's ls, they have annotations separately).
    # We assume 'images/' contains the actual .jpg files.
    
    # Verify annotations exist
    # Download annotations if missing
    if not os.path.exists(ANNOTATIONS_PATH):
        print(f"Annotations not found at {ANNOTATIONS_PATH}. Downloading...")
        # Use media.githubusercontent.com to get the actual file (not LFS pointer)
        ann_url = "https://media.githubusercontent.com/media/eBay/modanet/master/modanet2018_instances_train.json"
        
        # Determine relative path for wget output
        ann_dir = os.path.dirname(ANNOTATIONS_PATH)
        if not os.path.exists(ann_dir):
            os.makedirs(ann_dir)
            
        import subprocess
        subprocess.check_call(["wget", "-O", ANNOTATIONS_PATH, ann_url])

    if not os.path.exists(ANNOTATIONS_PATH):
        raise FileNotFoundError(f"Annotations file not found at {ANNOTATIONS_PATH}")

    dataset = fo.Dataset.from_dir(
        dataset_type=fo.types.COCODetectionDataset,
        data_path=IMAGES_DIR,
        labels_path=ANNOTATIONS_PATH,
        name=DATASET_NAME,
    )

    print("Dataset loaded successfully!")
    print(dataset)
    
    # Make persistent
    dataset.persistent = True

if __name__ == "__main__":
    main()
