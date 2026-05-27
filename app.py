#!/usr/bin/env python3
"""
Jetson Whisper API - FastAPI server + Web UI
Uses whisper.cpp for fast CUDA-accelerated transcription on Jetson Orin
"""
import os
import subprocess
import tempfile
import json
import time
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

# Configuration
WHISPER_CPP_BIN = os.environ.get("WHISPER_CPP_BIN", "/home/tronics/whisper.cpp/build/bin/whisper-cli")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/home/tronics/jetson-whisper-api/models"))
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "base")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8080"))

# Available models mapping
MODEL_FILES = {
    "tiny": "ggml-tiny.bin",
    "tiny.en": "ggml-tiny.en.bin",
    "base": "ggml-base.bin",
    "base.en": "ggml-base.en.bin",
    "small": "ggml-small.bin",
    "small.en": "ggml-small.en.bin",
    "medium": "ggml-medium.bin",
    "medium.en": "ggml-medium.en.bin",
}

app = FastAPI(title="Jetson Whisper API", version="1.0.0")

# Serve static files
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")


def get_model_path(model_name: str) -> Path:
    """Get model file path and verify it exists"""
    filename = MODEL_FILES.get(model_name)
    if not filename:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model_name}'. Available: {list(MODEL_FILES.keys())}")
    path = MODELS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Model file not found: {path}. Run download-model.sh {model_name}")
    return path


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the web UI"""
    html_path = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text())


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Query(default="es", description="Language code (es, en, auto)"),
    model: str = Query(default=DEFAULT_MODEL, description="Model: tiny, base, small, medium (+ .en variants)"),
):
    """
    Transcribe an audio file using whisper.cpp with CUDA acceleration.
    
    Accepts: WAV, MP3, OGG, FLAC, WebM audio
    Returns: JSON with transcription text, language, and timing
    """
    if not Path(WHISPER_CPP_BIN).exists():
        raise HTTPException(status_code=500, detail=f"whisper-cli not found at {WHISPER_CPP_BIN}")
    
    model_path = get_model_path(model)

    # Save uploaded file to temp
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Convert to 16-bit WAV 16kHz mono via ffmpeg (whisper.cpp requirement)
    wav_path = tmp_path + ".wav"
    out_base = tmp_path + ".result"
    try:
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", tmp_path,
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            wav_path
        ]
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise HTTPException(status_code=400, detail=f"ffmpeg conversion failed: {result.stderr[:500]}")
    finally:
        os.unlink(tmp_path)

    if not Path(wav_path).exists():
        raise HTTPException(status_code=500, detail="WAV conversion produced no output")

    # Run whisper.cpp with CUDA
    try:
        t0 = time.time()
        
        cmd = [
            WHISPER_CPP_BIN,
            "-m", str(model_path),
            "-f", wav_path,
            "--output-json",
            "--output-file", out_base,
        ]
        
        if language != "auto":
            cmd.extend(["-l", language])
        else:
            cmd.extend(["-l", "auto"])
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        elapsed = time.time() - t0
        
        # Parse JSON output from whisper.cpp
        json_out_path = out_base + ".json"
        transcription = ""
        segments = []
        detected_lang = language
        
        if Path(json_out_path).exists():
            try:
                with open(json_out_path) as f:
                    data = json.load(f)
                
                trans_list = data.get("transcription", [])
                for seg in trans_list:
                    text = seg.get("text", "").strip()
                    if text:
                        timestamps = seg.get("timestamps", {})
                        segments.append({
                            "start": timestamps.get("from", "00:00:00.000"),
                            "end": timestamps.get("to", "00:00:00.000"),
                            "text": text
                        })
                transcription = " ".join(s["text"] for s in segments).strip()
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Fallback: parse stdout
        if not transcription and result.stdout:
            lines = result.stdout.strip().split("\n")
            text_lines = []
            capture = False
            for line in lines:
                # Look for transcription lines (timestamp segments or plain text after model loading)
                stripped = line.strip()
                if stripped and not stripped.startswith(("whisper_", "ggml_", "main:", "system_info:", "Device", "Encode")):
                    if "[" in stripped and "]" in stripped:
                        text_part = stripped.split("]", 1)[-1].strip()
                        if text_part:
                            text_lines.append(text_part)
                            capture = True
                    elif capture and stripped:
                        text_lines.append(stripped)
            transcription = " ".join(text_lines).strip()
        
        if not transcription:
            transcription = "(no transcription produced)"
        
        response = {
            "text": transcription,
            "segments": segments,
            "language": detected_lang,
            "model": model,
            "processing_time_seconds": round(elapsed, 2),
            "status": "ok" if result.returncode == 0 else "error",
        }
        
        if result.returncode != 0 and result.stderr:
            response["error_detail"] = result.stderr[:500]
        
        return JSONResponse(response)
        
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Transcription timed out (>120s)")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {str(e)}")
    finally:
        for p in [wav_path, out_base + ".json"]:
            try:
                os.unlink(p)
            except OSError:
                pass


@app.get("/api/status")
async def status():
    """Check service status, available models, and GPU info"""
    available_models = []
    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        available_models.append({
            "name": name,
            "available": path.exists(),
            "size_mb": round(path.stat().st_size / 1024 / 1024, 1) if path.exists() else None,
        })
    
    return {
        "whisper_cpp": Path(WHISPER_CPP_BIN).exists(),
        "models_dir": str(MODELS_DIR),
        "default_model": DEFAULT_MODEL,
        "models": available_models,
        "gpu": "NVIDIA Jetson Orin (CUDA 12.6)",
        "status": "ready" if Path(WHISPER_CPP_BIN).exists() else "not_ready",
    }


if __name__ == "__main__":
    print(f"🎙️  Jetson Whisper API starting on {HOST}:{PORT}")
    print(f"   whisper-cli: {WHISPER_CPP_BIN} ({'✅' if Path(WHISPER_CPP_BIN).exists() else '❌'})")
    print(f"   models dir: {MODELS_DIR}")
    print(f"   default model: {DEFAULT_MODEL}")
    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        print(f"   {name}: {'✅' if path.exists() else '❌'} {path}")
    uvicorn.run(app, host=HOST, port=PORT)
