---
description: How to deploy this project to RunPod for training
---

# Deploying Model Training to RunPod

You mentioned **RunPod Serverless**, but for long-running training jobs like this (hours), **RunPod Pods** (GPU Instances) are the standard and recommended solution. Serverless is typically used for short-lived inference requests (hosting the model after training).

This workflow guides you through deploying a GPU Pod to train your model.

## Prerequisites
1.  **Docker Desktop** installed and running on your Mac.
2.  **Docker Hub** account (free).
3.  **RunPod** account with credits.

## Step 1: Build and Push Docker Image
First, we package your code and dependencies into a Docker image.

1.  **Login to Docker Hub**:
    ```bash
    docker login
    ```
2.  **Build the Image**:
    Replace `yourusername` with your Docker Hub username.
    ```bash
    docker build -t yourusername/modanet-train:v1 .
    ```
    *(Note: This uses the `.dockerignore` file to exclude the large `images/` folder, keeping the upload fast. The script will re-download the data on the cloud.)*

3.  **Push to Registry**: To sahre with rest of the world so you deploy on other services
    ```bash
    docker push yourusername/modanet-train:v1
    ```

## Step 2: Deploy on RunPod
1.  Go to [RunPod Console](https://console.runpod.io/pods/deploy).
2.  Click **"Deploy"** on a GPU instance (e.g., RTX 3090 or RTX 4090 are good value).
3.  **Configure Template**:
    *   Click **"Change Docker Image"**.
    *   **Image Name**: Enter `yourusername/modanet-train:v1`.
    *   **Container Disk**: Increase to at least **20 GB** (dataset is ~2GB + unzipped + masks + checkpoints).
    *   **Volume Disk**: Optional, but recommended (e.g., 20 GB) to persist data if you terminate the pod.
4.  **Launch** the Pod.

## Step 3: Run Training
1.  Once the Pod is **Running**, click **"Connect"** -> **"Start Web Terminal"** (or use SSH).
2.  In the terminal, run the setup scripts (since we excluded data from the build):
    ```bash
    # 1. Download images (fast on cloud network)
    python scripts/download_images.py

    # 2. Create masks
    python scripts/create_masks.py

    # 3. Start Training
    python scripts/train.py
    ```
3.  **Monitor**: You will see the progress bar (tqdm) just like on your local machine.

## Step 4: Retrieve Model
After training finishes:
1.  The model `deeplabv3_modanet.pth` will be saved in the container.
2.  Download it to your local machine:
    *   **Via Jupyter**: proper click "Connect" -> "Jupyter Lab", navigate to file, Right Click -> Download.
    *   **Via SCP**: `scp -P [PORT] root@[IP]:/workspace/deeplabv3_modanet.pth ./`

## Troubleshooting

### 1. "No such file or directory" (Scripts missing)
If `ls scripts/` fails, it's because the **Volume Disk** mounted at `/workspace` is hiding your code.
**Fix**: In the RunPod Template, change **Volume Mount Path** from `/workspace` to **/workspace/data**.

### 2. "toomanyrequests: You have reached your unauthenticated pull rate limit"
This means Docker Hub blocked the download because you are anonymous.
**Fix**:
1.  In RunPod "Customize Deployment", click **"+ Select Registry Auth"**.
2.  Add your Docker Hub username (`vichihub`) and password (or Access Token).
3.  Deploy again. RunPod will now use your authenticated account limits.

### 3. "FileNotFoundError: Annotations file not found"
The `datasets/coco/annotations/modanet2018_instances_train.json` file might be missing because it was excluded from the build.
**Fix**: Run this in the Web Terminal:
```bash
wget -P annotations https://github.com/cad0p/maskrcnn-modanet/raw/master/datasets/coco/annotations/modanet2018_instances_train.json
```