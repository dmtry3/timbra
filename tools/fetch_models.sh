#!/usr/bin/env bash
# Fetch official Magenta DDSP-VST models (DDSP-VST-Models.zip + extract_features_micro.tflite)
# Usage: ./tools/fetch_models.sh [target_dir]
set -euo pipefail

TARGET_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)/models}"
mkdir -p "$TARGET_DIR"

FEAT_URL="https://raw.githubusercontent.com/magenta/ddsp-vst/main/models/pitch-detection/extract_features_micro.tflite"
MODELS_URL="https://storage.googleapis.com/ddsp-vst/releases/DDSP-VST-Models.zip"

if [ ! -f "$TARGET_DIR/extract_features_micro.tflite" ]; then
    echo "Downloading extract_features_micro.tflite..."
    curl -fL --progress-bar -o "$TARGET_DIR/extract_features_micro.tflite" "$FEAT_URL"
else
    echo "extract_features_micro.tflite already present."
fi

if [ ! -f "$TARGET_DIR/Violin.tflite" ]; then
    TMPDIR="$(mktemp -d)"
    trap 'rm -rf "$TMPDIR"' EXIT
    echo "Downloading DDSP-VST-Models.zip (~76 MB)..."
    curl -fL --progress-bar -o "$TMPDIR/DDSP-VST-Models.zip" "$MODELS_URL"
    unzip -q "$TMPDIR/DDSP-VST-Models.zip" -d "$TMPDIR/unzipped"
    find "$TMPDIR/unzipped" -name "*.tflite" ! -path "*/__MACOSX/*" ! -name "._*" -exec cp -f {} "$TARGET_DIR/" \;
    chmod 644 "$TARGET_DIR"/*.tflite
    echo "Models installed to $TARGET_DIR:"
    ls -lh "$TARGET_DIR"/*.tflite
else
    echo "DDSP instrument models already present in $TARGET_DIR."
fi
