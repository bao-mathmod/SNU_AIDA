# #!/bin/bash
set -e

# --- Configuration ---
URL="https://datasets.cellxgene.cziscience.com/9deda9ad-6a71-401e-b909-5263919d85f9.h5ad"
OUT_DIR="/mnt/18T/chibao/atlas/data/00_raw_data"

# If CUSTOM_NAME is empty, it will fallback to the name in the URL
CUSTOM_NAME="AIDAv2DataFreezeCT_cell_gene.h5ad"
FILENAME="${CUSTOM_NAME:-$(basename "$URL")}"

FULL_PATH="$OUT_DIR/$FILENAME"

mkdir -p "$OUT_DIR"

echo "=================================================="
echo " Starting Advanced Download Process"
echo " Destination: $FULL_PATH"
echo "=================================================="

if ! command -v aria2c &> /dev/null; then
    echo "❌ Error: aria2c is not installed. Run: sudo apt install aria2"
    exit 1
fi

set +e 
aria2c \
    --split=16 \
    --max-connection-per-server=16 \
    --continue=true \
    --max-tries=5 \
    --retry-wait=5 \
    --dir="$OUT_DIR" \
    --out="$FILENAME" \
    "$URL"

DOWNLOAD_STATUS=$?
set -e

if [ $DOWNLOAD_STATUS -ne 0 ]; then
    echo "❌ aria2c failed (Exit code: $DOWNLOAD_STATUS)."
    exit $DOWNLOAD_STATUS
fi

# 3. Validation
echo "🔍 Validating file format at $FULL_PATH..."

if [[ -f "$FULL_PATH" ]] && file "$FULL_PATH" | grep -iqE "Hierarchical Data Format|HDF5"; then
    echo "✅ Success! File is a valid HDF5 (.h5ad) format."
else
    echo "⚠️ Warning: File validation failed or file not found."
    exit 1
fi