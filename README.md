# Jetson Whisper API 🎙️

Speech-to-text API using [whisper.cpp](https://github.com/ggerganov/whisper.cpp) with CUDA acceleration on NVIDIA Jetson Orin.

## Features

- **Fast GPU transcription** — whisper.cpp with CUDA on Jetson Orin
- **Web UI** — Record audio directly from the browser or upload files
- **REST API** — Simple HTTP endpoint for integration with other apps
- **Real-time** — Record → transcribe → see results in seconds

## Requirements

- NVIDIA Jetson Orin (or any Jetson with CUDA support)
- CUDA 12.6+ 
- whisper.cpp compiled with CUDA (included as submodule reference)
- Python 3.10+
- ffmpeg

## Quick Start

```bash
# 1. Build whisper.cpp with CUDA (if not already built)
cd /home/tronics/whisper.cpp
PATH=/usr/local/cuda/bin:$PATH cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_SME=OFF
cmake --build build --config Release -j$(nproc)

# 2. Download a model
cd /home/tronics/jetson-whisper-api
bash download-model.sh base.en

# 3. Install Python dependencies
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn python-multipart

# 4. Run the API
python app.py
```

Open `http://jetson-ip:8080` in a browser.

## API Usage

### Transcribe audio

```bash
curl -X POST http://jetson:8080/api/transcribe \
  -F "file=@audio.wav" \
  -F "language=es"
```

Response:
```json
{
  "text": "Hola, esta es una prueba de transcripción",
  "segments": [],
  "language": "es",
  "model": "base",
  "processing_time_seconds": 1.23,
  "status": "ok"
}
```

### Check status

```bash
curl http://jetson:8080/api/status
```

### Parameters

| Parameter | Values | Default | Description |
|-----------|--------|---------|-------------|
| `language` | `es`, `en`, `auto` | `es` | Language code |
| `model` | `tiny`, `base`, `small`, `medium` | `base` | Model size (requires download) |

## Models

| Model | Size | RAM | Speed | Accuracy |
|-------|------|-----|-------|----------|
| tiny.en | ~75MB | ~1GB | ⚡⚡⚡ | ⭐⭐ |
| base.en | ~142MB | ~1GB | ⚡⚡⚡ | ⭐⭐⭐ |
| small.en | ~466MB | ~2GB | ⚡⚡ | ⭐⭐⭐⭐ |
| medium.en | ~1.5GB | ~5GB | ⚡ | ⭐⭐⭐⭐⭐ |

Recommended for Jetson Orin: **base.en** (best speed/accuracy tradeoff)

## Install as systemd service

```bash
sudo cp jetson-whisper-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now jetson-whisper-api
```

## Architecture

```
Browser ──► FastAPI (:8080) ──► ffmpeg (to WAV 16kHz) ──► whisper-cli (CUDA) ──► JSON
              │
              └── Static files (Web UI with mic recording)
```

## License

MIT
