# Parakeet-TDT 0.6b ASR Server

A lightweight, high-performance REST API server for Speech-to-Text (ASR) using the **NVIDIA Parakeet-TDT 0.6b-v2** model. This server is built with **FastAPI** and **NVIDIA NeMo**, optimized for execution on NVIDIA GPUs.

## Features
- **FastAPI Backend:** Asynchronous, low-latency request handling.
- **State-of-the-art ASR:** Uses Parakeet-TDT (Token-and-Duration Transducer) for superior accuracy and speed.
- **GPU Accelerated:** Full support for CUDA-based inference.
- **Simple Interface:** Standard `multipart/form-data` file uploads via POST.

---

## Prerequisites

Before installation, ensure your system meets the following requirements:
- **OS:** Linux
- **Hardware:** NVIDIA GPU (Ampere architecture or newer recommended)
- **Drivers:** NVIDIA Driver 525+ and CUDA 11.8+
- **Python:** 3.10+

---

## Installation

### 1. System Dependencies
Install the required system audio and build libraries:
```bash
sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg build-essential
````

### 2\. Python Environment

It is highly recommended to use a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3\. Install Packages

Install the dependencies. Note the single quotes around `nemo-toolkit[asr]` to prevent shell errors in `zsh`:

```bash
pip install Cython packaging
pip install 'nemo-toolkit[asr]' fastapi uvicorn torch librosa python-multipart
```

-----

## Running the Server

Start the server using Uvicorn:

```bash
python main.py
```

The server will be available at `http://localhost:8000`. 
You can access the interactive Swagger documentation at `http://localhost:8000/docs`.

-----

## API Usage

### Transcribe Audio

**Endpoint:** `POST /transcribe`  
**Payload:** `multipart/form-data`

#### Example using cURL:

```bash
curl -X POST "http://localhost:8000/transcribe" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/your/audio_file.wav"
```

#### Example Response:

```json
{
  "filename": "audio_file.wav",
  "transcription": "the quick brown fox jumps over the lazy dog",
  "status": "success"
}
```

-----

## Model Details

  - **Model Name:** `nvidia/parakeet-tdt-0.6b-v2`
  - **Architecture:** Token-and-Duration Transducer (TDT)
  - **Parameters:** 600 Million
  - **Optimization:** This server uses the standard NeMo implementation. For production-grade throughput, consider using the [NVIDIA NIM](https://www.google.com/search?q=https://www.nvidia.com/en-us/ai/nim/) container.