#!/usr/bin/env python3

import os
import json
import time
import threading
from datetime import datetime
import numpy as np
import torch
import soundfile as sf
from collections import OrderedDict
import nltk
from txtsplit import txtsplit

# Import your TTS functions
import styletts2importable
import ljspeechimportable

class StyleTTS2FileSystemEnhanced:
    def __init__(self, base_path="C:/tmp"):
        # Set base directory
        self.base_path = base_path
        
        # Create directory if it doesn't exist
        os.makedirs(self.base_path, exist_ok=True)
        
        # File paths for communication (all in C:/tmp)
        self.request_file = os.path.join(self.base_path, "tts_request.json")
        self.status_file = os.path.join(self.base_path, "tts_status.json")
        self.output_audio = os.path.join(self.base_path, "MyOutput.wav")
        
        # TTS Configuration
        self.voices_json_path = "voices.json"  # This stays in working directory
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Status tracking
        self.last_request_id = None
        self.processing = False
        
        # Load predefined voices on startup (like the REST API)
        self.predefined_voices = {}
        self.load_predefined_voices()
        
        print(f"StyleTTS2 Enhanced File System initialized on device: {self.device}")
        print(f"Base path: {self.base_path}")
        print(f"Files will be created in: {os.path.abspath(self.base_path)}")
        
        # Download NLTK data if needed
        try:
            nltk.download("punkt_tab", quiet=True)
        except:
            pass
    
    def load_predefined_voices(self):
        """Load predefined voices from voice files (like the REST API does)"""
        voicelist = ['f-us-1', 'f-us-2', 'f-us-3', 'f-us-4', 'm-us-1', 'm-us-2', 'm-us-3', 'm-us-4']
        
        print("Loading predefined voices...")
        for v in voicelist:
            voice_path = f'voices/{v}.wav'
            if os.path.exists(voice_path):
                self.predefined_voices[v] = styletts2importable.compute_style(voice_path)
                print(f"Loaded voice: {v}")
            else:
                print(f"Warning: Voice file not found: {voice_path}")
    
    def load_voices_json(self):
        """Load available voices from voices.json (legacy support)"""
        try:
            with open(self.voices_json_path, "r") as f:
                return json.load(f, object_pairs_hook=OrderedDict)
        except FileNotFoundError:
            print(f"Warning: {self.voices_json_path} not found")
            return OrderedDict()
        except json.JSONDecodeError:
            print(f"Warning: {self.voices_json_path} is not valid JSON")
            return OrderedDict()
    
    def update_status(self, status, message="", progress=0):
        """Update status file for external applications to read"""
        status_data = {
            "status": status,  # "idle", "processing", "ready", "error"
            "message": message,
            "progress": progress,
            "timestamp": datetime.now().isoformat(),
            "last_request_id": self.last_request_id
        }
        
        try:
            with open(self.status_file, "w", encoding='utf-8') as f:
                json.dump(status_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error updating status: {e}")
    
    def read_request(self):
        """Read TTS request from file"""
        try:
            if not os.path.exists(self.request_file):
                return None
            
            # Check file size to avoid reading incomplete files
            file_size = os.path.getsize(self.request_file)
            if file_size == 0:
                return None
            
            # Try to read with a small delay to avoid concurrent access
            time.sleep(0.01)
            
            with open(self.request_file, "r", encoding='utf-8') as f:
                content = f.read().strip()
                
                # Check if content is valid JSON format
                if not content.startswith('{') or not content.endswith('}'):
                    print(f"Invalid JSON format in {self.request_file}, skipping...")
                    return None
                
                request_data = json.loads(content)
            
            # Check if this is a new request
            request_id = request_data.get("request_id")
            if request_id and request_id != self.last_request_id:
                return request_data
            
            return None
            
        except json.JSONDecodeError as e:
            return None
        except Exception as e:
            print(f"Error reading request: {e}")
            return None
    
    def process_long_text(self, text, voice_style, speed_val, alpha, beta, diffusion_steps, embedding_scale):
        """Process long text by splitting it into chunks (from REST API)"""
        if len(text) > 50000:
            raise ValueError("Text must be <50k characters")
        
        texts = txtsplit(text)
        audios = []
        
        for i, t in enumerate(texts):
            if t.strip():  # Only process non-empty chunks
                self.update_status("processing", f"Processing chunk {i+1}/{len(texts)}", 
                                 int(20 + (i / len(texts)) * 70))  # Progress from 20% to 90%
                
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
    
    def process_ljspeech_text(self, text, diffusion_steps, embedding_scale):
        """Process text using LJSpeech model (from REST API)"""
        if len(text) > 150000:
            raise ValueError("Text must be <150k characters")
        
        texts = txtsplit(text)
        audios = []
        noise = torch.randn(1, 1, 256).to(self.device)
        
        for i, t in enumerate(texts):
            if t.strip():
                self.update_status("processing", f"Processing LJSpeech chunk {i+1}/{len(texts)}", 
                                 int(20 + (i / len(texts)) * 70))
                
                audio_chunk = ljspeechimportable.inference(
                    t, noise, 
                    diffusion_steps=diffusion_steps, 
                    embedding_scale=embedding_scale
                )
                audios.append(audio_chunk)
        
        if not audios:
            raise ValueError("No valid text chunks to process")
        
        return np.concatenate(audios)
    
    def generate_audio_predefined(self, text, voice_key, speed, diffusion_steps, alpha, beta, embedding_scale):
        """Generate audio using predefined voices"""
        print(f"Generating audio with predefined voice: {voice_key}")
        
        if voice_key not in self.predefined_voices:
            available_voices = list(self.predefined_voices.keys())
            if available_voices:
                voice_key = available_voices[0]
                print(f"Voice not found, using {voice_key} instead")
            else:
                raise Exception("No predefined voices available")
        
        voice_style = self.predefined_voices[voice_key]
        
        # Process text with all the enhanced functionality
        audio_np = self.process_long_text(
            text, voice_style, speed, alpha, beta, diffusion_steps, embedding_scale
        )
        
        return audio_np
    
    def generate_audio_clone(self, text, voice_file_path, speed, diffusion_steps, alpha, beta, embedding_scale):
        """Generate audio using voice cloning"""
        print(f"Generating audio with voice cloning: {voice_file_path}")
        
        if not os.path.exists(voice_file_path):
            raise Exception(f"Voice file not found: {voice_file_path}")
        
        self.update_status("processing", f"Computing voice style from {voice_file_path}", 10)
        
        # Compute style from voice file (like the REST API)
        voice_style = styletts2importable.compute_style(voice_file_path)
        
        # Process text
        audio_np = self.process_long_text(
            text, voice_style, speed, alpha, beta, diffusion_steps, embedding_scale
        )
        
        return audio_np
    
    def generate_audio_ljspeech(self, text, diffusion_steps, embedding_scale):
        """Generate audio using LJSpeech model"""
        print(f"Generating audio with LJSpeech model")
        
        audio_np = self.process_ljspeech_text(text, diffusion_steps, embedding_scale)
        return audio_np
    
    def process_request(self, request_data):
        """Process a TTS request with enhanced functionality"""
        self.processing = True
        self.last_request_id = request_data.get("request_id")
        
        try:
            # Extract request parameters
            request_type = request_data.get("type", "predefined")  # "predefined", "clone", "ljspeech"
            text = request_data.get("text", "").strip()
            
            # Validate request
            if not text:
                raise Exception("Text cannot be empty")
            
            # Common parameters
            speed = request_data.get("speed", 120) / 100.0  # Convert percentage to multiplier
            diffusion_steps = request_data.get("diffusion_steps", 7)
            alpha = request_data.get("alpha", 0.3)
            beta = request_data.get("beta", 0.7)
            embedding_scale = request_data.get("embedding_scale", 1.0)
            
            # Custom filename support
            filename = request_data.get("filename", "MyOutput.wav")
            if not filename.endswith('.wav'):
                filename += '.wav'
            output_path = os.path.join(self.base_path, filename)
            
            # Update status to processing
            self.update_status("processing", f"Starting {request_type} generation", 5)
            
            # Generate audio based on request type
            if request_type == "clone":
                voice_file_path = request_data.get("voice_file_path", "")
                if not voice_file_path:
                    raise Exception("voice_file_path is required for voice cloning")
                
                if embedding_scale > 1.3 and len(text) < 20:
                    print("Warning: Short text with high embedding scale may cause static")
                
                audio_np = self.generate_audio_clone(
                    text, voice_file_path, speed, diffusion_steps, alpha, beta, embedding_scale
                )
                
            elif request_type == "ljspeech":
                audio_np = self.generate_audio_ljspeech(text, diffusion_steps, embedding_scale)
                
            else:  # predefined voice (default)
                voice = request_data.get("voice", "m-us-2")  # Default voice
                audio_np = self.generate_audio_predefined(
                    text, voice, speed, diffusion_steps, alpha, beta, embedding_scale
                )
            
            # Save audio
            self.update_status("processing", "Saving audio file", 95)
            sample_rate = 24000
            sf.write(output_path, audio_np, sample_rate)
            
            duration = len(audio_np) / sample_rate
            success_msg = f"Audio generated successfully (duration: {duration:.2f}s, file: {filename})"
            print(success_msg)
            
            self.update_status("ready", success_msg, 100)
                
        except Exception as e:
            error_msg = f"Error processing {request_data.get('type', 'unknown')} request: {str(e)}"
            print(error_msg)
            self.update_status("error", error_msg, 0)
        
        finally:
            self.processing = False
    
    def run(self):
        """Main loop - monitors request file and processes requests"""
        print("StyleTTS2 Enhanced File System started")
        print(f"Monitoring: {self.request_file}")
        print(f"Output audio: {self.output_audio}")
        print(f"Status file: {self.status_file}")
        
        # Initialize status
        self.update_status("idle", "Ready for requests")
        
        # Display available voices
        print(f"Available predefined voices ({len(self.predefined_voices)}): {list(self.predefined_voices.keys())}")
        print("\nSupported request types:")
        print("- predefined: Use predefined voices")
        print("- clone: Voice cloning from file path")
        print("- ljspeech: LJSpeech model")
        
        while True:
            try:
                # Check for new requests
                if not self.processing:
                    request_data = self.read_request()
                    if request_data:
                        print(f"\nNew {request_data.get('type', 'predefined')} request: {request_data.get('request_id')}")
                        
                        # Process in separate thread to avoid blocking
                        thread = threading.Thread(
                            target=self.process_request, 
                            args=(request_data,)
                        )
                        thread.daemon = True
                        thread.start()
                
                # Small delay to avoid excessive CPU usage
                time.sleep(0.1)
                
            except KeyboardInterrupt:
                print("\nShutting down StyleTTS2 Enhanced File System")
                break
            except Exception as e:
                print(f"Unexpected error in main loop: {e}")
                time.sleep(1)

def main():
    """Initialize and run the StyleTTS2 Enhanced File System"""
    import sys
    
    # Allow custom base path from command line
    base_path = "C:/tmp"
    if len(sys.argv) > 1:
        base_path = sys.argv[1]
    
    print(f"Starting StyleTTS2 Enhanced File System with base path: {base_path}")
    
    tts_system = StyleTTS2FileSystemEnhanced(base_path)
    tts_system.run()

if __name__ == "__main__":
    main()