#!/bin/bash

# Nano Banana Setup Script
# This script sets up the Nano Banana environment on NVIDIA Jetson Orin Nano

echo "Setting up Nano Banana..."

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Create symbolic links for NVMe storage
echo "Creating symbolic links for model storage..."
# Assuming /mnt/nvme is mounted
if [ -d "/mnt/nvme" ]; then
    ln -sf /mnt/nvme/models models_nvme
    ln -sf /mnt/nvme/manga data/manga_library
else
    echo "Warning: /mnt/nvme not found. Please mount NVMe drive and run setup again."
fi

# Set up swap space
echo "Setting up swap space..."
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Download models (placeholder - add actual download commands)
echo "Downloading models..."
# Add wget or git clone commands for each model here

echo "Setup complete. Please configure config/config.json as needed."