#!/usr/bin/env python3

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
import torch
import json
import os
import soundfile as sf
from collections import OrderedDict
import nltk
from datetime import datetime
import uuid
import tempfile
from typing import Optional
from txtsplit import txtsplit

# -------------------------------------------------------------------
# IMPORT YOUR TEXT-TO-SPEECH FUNCTIONS
# -------------------------------------------------------------------
import styletts2importable
import ljspeechimportable

# Constants and Paths
VOICES_JSON_PATH = "voices.json"
OUTPUT_DIR = "C:/tmp"  # Directory where audio files will be saved
UPLOAD_DIR = "C:/tmp/uploads"  # Directory for uploaded voice files

# Ensure directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Download necessary NLTK data
try:
    nltk.download("punkt_tab", quiet=True)
except:
    pass

##############################################################################
# DEVICE CONFIGURATION
##############################################################################
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

##############################################################################
# LOAD PREDEFINED VOICES ON STARTUP
##############################################################################
voicelist = ['f-us-1', 'f-us-2', 'f-us-3', 'f-us-4', 'm-us-1', 'm-us-2', 'm-us-3', 'm-us-4']
voices = {}

print("Loading predefined voices...")
for v in voicelist:
    voice_path = f'voices/{v}.wav'
    if os.path.exists(voice_path):
        voices[v] = styletts2importable.compute_style(voice_path)
        print(f"Loaded voice: {v}")
    else:
        print(f"Warning: Voice file not found: {voice_path}")

##############################################################################
# PYDANTIC MODELS FOR API
##############################################################################

class TTSRequest(BaseModel):
    text: str
    voice: str
    speed: int = 120  # Default speed percentage
    diffusion_steps: int = 7
    alpha: float = 0.3
    beta: float = 0.7
    embedding_scale: float = 1.0
    filename: str = None

class VoiceCloneRequest(BaseModel):
    text: str
    speed: int = 120
    diffusion_steps: int = 20
    alpha: float = 0.3
    beta: float = 0.7
    embedding_scale: float = 1.0
    filename: str = None

class LJSpeechRequest(BaseModel):
    text: str
    diffusion_steps: int = 7
    embedding_scale: float = 1.0
    filename: str = None

class TTSResponse(BaseModel):
    success: bool
    message: str
    audio_file: str = None
    duration: float = None
    download_url: str = None

class VoiceListResponse(BaseModel):
    voices: list

##############################################################################
# UTILITY FUNCTIONS
##############################################################################

def save_audio_file(audio_data, sample_rate, filename=None):
    """Save audio data to a file in the output directory."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"tts_{timestamp}_{unique_id}.wav"
    
    if not filename.endswith('.wav'):
        filename += '.wav'
    
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    try:
        sf.write(file_path, audio_data, sample_rate)
        return file_path, filename
    except Exception as e:
        raise Exception(f"Failed to save audio file: {str(e)}")

def process_long_text(text, voice_style, speed_val, alpha, beta, diffusion_steps, embedding_scale):
    """Process long text by splitting it into chunks."""
    if len(text) > 50000:
        raise ValueError("Text must be <50k characters")
    
    texts = txtsplit(text)
    audios = []
    
    for t in texts:
        if t.strip():  # Only process non-empty chunks
            audio_chunk = styletts2importable.inference(
                t, voice_style, 
                alpha=alpha, 
                beta=beta, 
                diffusion_steps=diffusion_steps, 
                embedding_scale=embedding_scale
            )
            audios.append(audio_chunk)
    
    if not audios:
        raise ValueError("No valid text chunks to process")
    
    return np.concatenate(audios)

def process_ljspeech_text(text, diffusion_steps, embedding_scale):
    """Process text using LJSpeech model."""
    if len(text) > 150000:
        raise ValueError("Text must be <150k characters")
    
    texts = txtsplit(text)
    audios = []
    noise = torch.randn(1, 1, 256).to(device)
    
    for t in texts:
        if t.strip():
            audio_chunk = ljspeechimportable.inference(
                t, noise, 
                diffusion_steps=diffusion_steps, 
                embedding_scale=embedding_scale
            )
            audios.append(audio_chunk)
    
    if not audios:
        raise ValueError("No valid text chunks to process")
    
    return np.concatenate(audios)

##############################################################################
# FASTAPI APPLICATION
##############################################################################

app = FastAPI(
    title="StyleTTS2 Enhanced API",
    description="API for generating speech using StyleTTS2 with predefined voices and voice cloning",
    version="2.0.0"
)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "StyleTTS2 Enhanced API Server",
        "version": "2.0.0",
        "device": str(device),
        "endpoints": {
            "POST /generate": "Generate speech with predefined voices",
            "POST /clone-json": "Generate speech with voice cloning (JSON format)",
            "POST /clone": "Generate speech with voice cloning from uploaded audio",
            "POST /ljspeech": "Generate speech using LJSpeech model",
            "GET /voices": "List available predefined voices",
            "GET /download/{filename}": "Download generated audio file",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy", 
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "loaded_voices": len(voices)
    }

@app.get("/voices", response_model=VoiceListResponse)
async def list_voices():
    """Get list of available predefined voices."""
    return VoiceListResponse(voices=list(voices.keys()))

@app.post("/generate", response_model=TTSResponse)
async def generate_speech(request: TTSRequest):
    """
    Generate speech from text using predefined voices.
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if request.voice not in voices:
            available_voices = list(voices.keys())
            raise HTTPException(
                status_code=404, 
                detail=f"Voice '{request.voice}' not found. Available voices: {available_voices}"
            )
        
        if not 50 <= request.speed <= 200:
            raise HTTPException(status_code=400, detail="Speed must be between 50 and 200")
        
        if not 3 <= request.diffusion_steps <= 25:
            raise HTTPException(status_code=400, detail="Diffusion steps must be between 3 and 25")
        
        print(f"Generating speech: '{request.text[:50]}...' with voice: {request.voice}")
        
        # Get voice style
        voice_style = voices[request.voice]
        
        # Process text
        audio_data = process_long_text(
            request.text, voice_style, request.speed/100,
            request.alpha, request.beta, request.diffusion_steps, request.embedding_scale
        )
        
        # Save audio file
        file_path, filename = save_audio_file(audio_data, 24000, request.filename)
        duration = len(audio_data) / 24000
        
        return TTSResponse(
            success=True,
            message="Speech generated successfully",
            audio_file=file_path,
            duration=duration,
            download_url=f"/download/{filename}"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in generate_speech: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

class VoiceCloneJSONRequest(BaseModel):
    text: str
    voice_file_path: str  # Path to existing voice file on server
    speed: int = 120
    diffusion_steps: int = 20
    alpha: float = 0.3
    beta: float = 0.7
    embedding_scale: float = 1.0
    filename: str = None

class VoiceCloneBase64Request(BaseModel):
    text: str
    voice_file_base64: str  # Base64 encoded audio file
    voice_file_name: str = "voice_sample.wav"
    speed: int = 120
    diffusion_steps: int = 20
    alpha: float = 0.3
    beta: float = 0.7
    embedding_scale: float = 1.0
    filename: str = None

@app.post("/clone", response_model=TTSResponse)
async def clone_voice(
    text: str = Form(...),
    voice_file: UploadFile = File(...),
    speed: int = Form(120),
    diffusion_steps: int = Form(20),
    alpha: float = Form(0.3),
    beta: float = Form(0.7),
    embedding_scale: float = Form(1.0),
    filename: str = Form(None)
):
    """
    Generate speech using voice cloning from an uploaded audio file.
    (Original multipart form endpoint)
    """
    try:
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if not voice_file.filename.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
            raise HTTPException(status_code=400, detail="Voice file must be audio format (.wav, .mp3, .flac, .ogg)")
        
        if not 50 <= speed <= 200:
            raise HTTPException(status_code=400, detail="Speed must be between 50 and 200")
        
        if not 3 <= diffusion_steps <= 25:
            raise HTTPException(status_code=400, detail="Diffusion steps must be between 3 and 25")
        
        if embedding_scale > 1.3 and len(text) < 20:
            print("Warning: Short text with high embedding scale may cause static")
        
        # Save uploaded file temporarily
        temp_voice_path = os.path.join(UPLOAD_DIR, f"temp_{uuid.uuid4().hex}_{voice_file.filename}")
        
        try:
            with open(temp_voice_path, "wb") as buffer:
                content = await voice_file.read()
                buffer.write(content)
            
            print(f"Processing voice clone with file: {voice_file.filename}")
            
            # Compute style from uploaded voice
            voice_style = styletts2importable.compute_style(temp_voice_path)
            
            # Process text
            audio_data = process_long_text(
                text, voice_style, speed/100,
                alpha, beta, diffusion_steps, embedding_scale
            )
            
            # Save output audio
            file_path, output_filename = save_audio_file(audio_data, 24000, filename)
            duration = len(audio_data) / 24000
            
            return TTSResponse(
                success=True,
                message="Voice cloning completed successfully",
                audio_file=file_path,
                duration=duration,
                download_url=f"/download/{output_filename}"
            )
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_voice_path):
                os.remove(temp_voice_path)
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in clone_voice: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clone-json", response_model=TTSResponse)
async def clone_voice_json(request: VoiceCloneJSONRequest):
    """
    Generate speech using voice cloning from a file path (JSON endpoint).
    The voice file must already exist on the server.
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if not os.path.exists(request.voice_file_path):
            raise HTTPException(status_code=404, detail=f"Voice file not found: {request.voice_file_path}")
        
        if not 50 <= request.speed <= 200:
            raise HTTPException(status_code=400, detail="Speed must be between 50 and 200")
        
        if not 3 <= request.diffusion_steps <= 25:
            raise HTTPException(status_code=400, detail="Diffusion steps must be between 3 and 25")
        
        if request.embedding_scale > 1.3 and len(request.text) < 20:
            print("Warning: Short text with high embedding scale may cause static")
        
        print(f"Processing voice clone with file: {request.voice_file_path}")
        
        # Compute style from voice file
        voice_style = styletts2importable.compute_style(request.voice_file_path)
        
        # Process text
        audio_data = process_long_text(
            request.text, voice_style, request.speed/100,
            request.alpha, request.beta, request.diffusion_steps, request.embedding_scale
        )
        
        # Save output audio
        file_path, output_filename = save_audio_file(audio_data, 24000, request.filename)
        duration = len(audio_data) / 24000
        
        return TTSResponse(
            success=True,
            message="Voice cloning completed successfully",
            audio_file=file_path,
            duration=duration,
            download_url=f"/download/{output_filename}"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in clone_voice_json: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clone-base64", response_model=TTSResponse)
async def clone_voice_base64(request: VoiceCloneBase64Request):
    """
    Generate speech using voice cloning from base64 encoded audio (JSON endpoint).
    """
    import base64
    
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if not 50 <= request.speed <= 200:
            raise HTTPException(status_code=400, detail="Speed must be between 50 and 200")
        
        if not 3 <= request.diffusion_steps <= 25:
            raise HTTPException(status_code=400, detail="Diffusion steps must be between 3 and 25")
        
        if request.embedding_scale > 1.3 and len(request.text) < 20:
            print("Warning: Short text with high embedding scale may cause static")
        
        # Decode base64 audio
        try:
            audio_data = base64.b64decode(request.voice_file_base64)
        except Exception as e:
            raise HTTPException(status_code=400, detail="Invalid base64 audio data")
        
        # Save to temporary file
        temp_voice_path = os.path.join(UPLOAD_DIR, f"temp_{uuid.uuid4().hex}_{request.voice_file_name}")
        
        try:
            with open(temp_voice_path, "wb") as f:
                f.write(audio_data)
            
            print(f"Processing voice clone with base64 file: {request.voice_file_name}")
            
            # Compute style from voice file
            voice_style = styletts2importable.compute_style(temp_voice_path)
            
            # Process text
            audio_output = process_long_text(
                request.text, voice_style, request.speed/100,
                request.alpha, request.beta, request.diffusion_steps, request.embedding_scale
            )
            
            # Save output audio
            file_path, output_filename = save_audio_file(audio_output, 24000, request.filename)
            duration = len(audio_output) / 24000
            
            return TTSResponse(
                success=True,
                message="Voice cloning completed successfully",
                audio_file=file_path,
                duration=duration,
                download_url=f"/download/{output_filename}"
            )
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_voice_path):
                os.remove(temp_voice_path)
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in clone_voice_base64: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ljspeech", response_model=TTSResponse)
async def ljspeech_generate(request: LJSpeechRequest):
    """
    Generate speech using the LJSpeech model.
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if not 3 <= request.diffusion_steps <= 25:
            raise HTTPException(status_code=400, detail="Diffusion steps must be between 3 and 25")
        
        print(f"Generating LJSpeech: '{request.text[:50]}...'")
        
        # Process text with LJSpeech
        audio_data = process_ljspeech_text(
            request.text, request.diffusion_steps, request.embedding_scale
        )
        
        # Save audio file
        file_path, filename = save_audio_file(audio_data, 24000, request.filename)
        duration = len(audio_data) / 24000
        
        return TTSResponse(
            success=True,
            message="LJSpeech generation completed successfully",
            audio_file=file_path,
            duration=duration,
            download_url=f"/download/{filename}"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in ljspeech_generate: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download a generated audio file."""
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        file_path,
        media_type="audio/wav",
        filename=filename
    )

if __name__ == "__main__":
    import uvicorn
    
    print("Starting StyleTTS2 Enhanced FastAPI server...")
    print(f"Audio files will be saved to: {OUTPUT_DIR}")
    print(f"Temporary uploads will be saved to: {UPLOAD_DIR}")
    print(f"Loaded {len(voices)} predefined voices: {list(voices.keys())}")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000,
        reload=False
    )