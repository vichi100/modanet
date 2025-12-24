# Use PyTorch base image with CUDA support
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /workspace

# Install system dependencies (needed for opencv)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libcurl4 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy local files
COPY . /workspace

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run the download and processing scripts if images are missing
# (This allows the container to self-setup if data isn't mounted)
# Note: In a real runpod pod, you might run these manually.
# Keep the container running
CMD ["sleep", "infinity"]
