#!/bin/bash
# Download whisper.cpp models
# Models available: tiny, base, small, medium, large
# For Jetson Orin with ~8GB shared RAM, base.en or small is recommended

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"

mkdir -p "$MODEL_DIR"

MODELS_BASE_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main"

download_model() {
    local model="$1"
    local filename="ggml-${model}.bin"
    local url="${MODELS_BASE_URL}/${filename}"
    local target="${MODEL_DIR}/${filename}"
    
    if [ -f "$target" ]; then
        echo "✅ Model ${model} already exists at ${target}"
        return 0
    fi
    
    echo "⬇️  Downloading ${model} model..."
    curl -L -o "$target" "$url"
    echo "✅ Downloaded ${model} to ${target}"
}

# Default: download base (fast, good for most use cases)
MODEL="${1:-base}"

case "$MODEL" in
    tiny|tiny.en)
        download_model "$MODEL"
        echo "📐 tiny: ~75MB, fastest, lower accuracy"
        ;;
    base|base.en)
        download_model "$MODEL"
        echo "📐 base: ~142MB, good balance of speed/accuracy"
        ;;
    small|small.en)
        download_model "$MODEL"
        echo "📐 small: ~466MB, better accuracy, slower"
        ;;
    medium|medium.en)
        download_model "$MODEL"
        echo "📐 medium: ~1.5GB, high accuracy, needs more RAM"
        ;;
    large)
        download_model "$MODEL"
        echo "📐 large: ~2.9GB, best accuracy, may not fit in Jetson RAM"
        ;;
    all)
        for m in tiny tiny.en base base.en small small.en; do
            download_model "$m"
        done
        ;;
    *)
        echo "Usage: $0 [tiny|tiny.en|base|base.en|small|small.en|medium|medium.en|large|all]"
        echo "  Default: base"
        exit 1
        ;;
esac

echo ""
echo "🎯 Set WHISPER_MODEL env var to use a specific model, e.g.:"
echo "   export WHISPER_MODEL=${MODEL_DIR}/ggml-base.en.bin"
