import os
import json
import cv2
import numpy as np
from tqdm import tqdm

DATASET_ROOT = "."
IMAGE_DIR = os.path.join(DATASET_ROOT, "images")
ANN_DIR = os.path.join(DATASET_ROOT, "annotations")
OUTPUT_MASK_DIR = os.path.join(DATASET_ROOT, "masks")

os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

def create_masks(annotation_file):
    with open(annotation_file) as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    annotations = coco["annotations"]

    for img_id, img_info in tqdm(images.items()):
        h, w = img_info["height"], img_info["width"]
        mask = np.zeros((h, w), dtype=np.uint8)

        for ann in annotations:
            if ann["image_id"] != img_id:
                continue

            class_id = ann["category_id"]
            for seg in ann["segmentation"]:
                pts = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [pts], class_id)

        out_path = os.path.join(
            OUTPUT_MASK_DIR,
            img_info["file_name"].replace(".jpg", ".png")
        )
        cv2.imwrite(out_path, mask)

if __name__ == "__main__":
    create_masks(os.path.join(ANN_DIR, "modanet2018_instances_train.json"))
    create_masks(os.path.join(ANN_DIR, "modanet2018_instances_val.json"))
