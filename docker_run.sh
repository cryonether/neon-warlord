#!/bin/bash

set -e

IMAGE_NAME="neon-warlord"
CONTAINER_NAME="neon-warlord-container"

CURRENT_DIR="$(pwd)"

# Build image
docker build \
    -f "$CURRENT_DIR/Dockerfile" \
    -t "$IMAGE_NAME" \
    "$CURRENT_DIR"

# Remove existing container if present
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

# Run interactive Zsh container with current folder mounted
docker run -it \
    --name "$CONTAINER_NAME" \
    --add-host=host.docker.internal:host-gateway \
    -e OLLAMA_HOST="http://host.docker.internal:11434" \
    -v "$CURRENT_DIR:/workspace" \
    -w /workspace \
    "$IMAGE_NAME"

echo "Container session ended!"