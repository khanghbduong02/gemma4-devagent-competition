#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"

MODEL_NAME="gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2"
MODEL_DIR="${1:-${REPO_ROOT}/models/${MODEL_NAME}}"
KAGGLE_URL="https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct"

echo "=== Gemma 4 31B QAT model setup ==="
echo "Target directory: ${MODEL_DIR}"
echo

if [ -f "${MODEL_DIR}/model.safetensors" ]; then
    echo "Model already present at ${MODEL_DIR} — skipping download."
    exit 0
fi

mkdir -p "${MODEL_DIR}"

if command -v kaggle >/dev/null 2>&1; then
    echo "Downloading via Kaggle CLI..."
    kaggle models instances versions download \
        google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 \
        -p "${MODEL_DIR}" --unzip
else
    echo "Kaggle CLI not found."
    echo "Install it with: pip install kaggle --break-system-packages"
    echo "Then configure your API token (~/.kaggle/kaggle.json), or download"
    echo "manually from:"
    echo "  ${KAGGLE_URL}"
    echo "and extract the archive into: ${MODEL_DIR}"
    exit 1
fi

echo
echo "Verifying expected files..."
for f in chat_template.jinja config.json generation_config.json \
         model.safetensors processor_config.json tokenizer.json tokenizer_config.json; do
    if [ ! -f "${MODEL_DIR}/${f}" ]; then
        echo "  MISSING: ${f}"
    else
        echo "  OK: ${f}"
    fi
done

echo
echo "Done. Model available at: ${MODEL_DIR}"