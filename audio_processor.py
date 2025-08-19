#!/usr/bin/env python3
"""
Audio Processing Script for FireRedASR
=====================================

This script processes audio files in the audio_sample folder using FireRedASR-AED-L model
for speech-to-text conversion.

Requirements:
- FireRedASR repository cloned and set up
- FireRedASR-AED-L model downloaded
- ffmpeg installed for audio conversion
- Python environment with required dependencies

Author: Generated for Medwhisper project
Date: 2025
"""

import os
import sys
import glob
import subprocess
import json
from datetime import datetime
from pathlib import Path

# Add FireRedASR to path
current_dir = Path(__file__).parent
firered_dir = current_dir / "FireRedASR"
sys.path.insert(0, str(firered_dir))

# Import FireRedASR
try:
    from fireredasr.models.fireredasr import FireRedAsr
except ImportError as e:
    print(f"Error importing FireRedASR: {e}")
    print("Make sure you have set up the environment correctly:")
    print("1. Clone FireRedASR repository")
    print("2. Install dependencies with pip install -r requirements.txt")
    print("3. Download the model weights")
    sys.exit(1)


class AudioProcessor:
    """Audio processor using FireRedASR for speech-to-text conversion."""
    
    def __init__(self, model_dir="FireRedASR/pretrained_models/FireRedASR-AED-L"):
        """
        Initialize the audio processor.
        
        Args:
            model_dir (str): Path to the FireRedASR model directory
        """
        self.model_dir = model_dir
        self.model = None
        self.temp_dir = Path("temp_audio")
        self.temp_dir.mkdir(exist_ok=True)
        
    def load_model(self):
        """Load the FireRedASR model."""
        try:
            print(f"Loading FireRedASR model from {self.model_dir}...")
            self.model = FireRedAsr.from_pretrained("aed", self.model_dir)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
            
    def convert_audio_format(self, input_path, output_path):
        """
        Convert audio to 16kHz 16-bit PCM format using ffmpeg.
        
        Args:
            input_path (str): Path to input audio file
            output_path (str): Path to output WAV file
            
        Returns:
            bool: True if conversion successful, False otherwise
        """
        try:
            cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le",
                "-f", "wav", output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ Converted {input_path} to {output_path}")
                return True
            else:
                print(f"✗ Error converting {input_path}: {result.stderr}")
                return False
        except Exception as e:
            print(f"✗ Exception during conversion of {input_path}: {e}")
            return False
            
    def transcribe_audio(self, wav_path, uttid, use_gpu=1):
        """
        Transcribe audio file using FireRedASR.
        
        Args:
            wav_path (str): Path to WAV file
            uttid (str): Utterance ID
            use_gpu (int): Whether to use GPU (1) or CPU (0)
            
        Returns:
            str: Transcription text or None if error
        """
        try:
            results = self.model.transcribe(
                [uttid],
                [wav_path],
                {
                    "use_gpu": use_gpu,
                    "beam_size": 3,
                    "nbest": 1,
                    "decode_max_len": 0,
                    "softmax_smoothing": 1.0,
                    "aed_length_penalty": 0.0,
                    "eos_penalty": 1.0
                }
            )
            
            if results and len(results) > 0:
                # Extract the transcription text from results
                transcription = results[0].get('text', '') if isinstance(results[0], dict) else str(results[0])
                return transcription
            else:
                return None
                
        except Exception as e:
            # If GPU out of memory, try with CPU
            if "CUDA out of memory" in str(e) and use_gpu == 1:
                print(f"⚠️ GPU out of memory for {wav_path}, retrying with CPU...")
                return self.transcribe_audio(wav_path, uttid, use_gpu=0)
            else:
                print(f"✗ Error transcribing {wav_path}: {e}")
                return None
            
    def process_audio_folder(self, audio_folder="audio_sample", output_file=None):
        """
        Process all audio files in the specified folder.
        
        Args:
            audio_folder (str): Path to folder containing audio files
            output_file (str): Path to output JSON file (optional)
        """
        # Supported audio formats
        audio_extensions = ["*.mp3", "*.wav", "*.m4a", "*.flac", "*.ogg"]
        
        # Find all audio files
        audio_files = []
        for ext in audio_extensions:
            audio_files.extend(glob.glob(os.path.join(audio_folder, ext)))
            
        if not audio_files:
            print(f"No audio files found in {audio_folder}")
            return
            
        print(f"Found {len(audio_files)} audio files to process")
        
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
            
        results = []
        successful_transcriptions = 0
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}] Processing: {audio_file}")
            
            # Generate utterance ID from filename
            uttid = Path(audio_file).stem
            
            # Convert to WAV format
            wav_path = self.temp_dir / f"{uttid}.wav"
            if self.convert_audio_format(audio_file, str(wav_path)):
                # Transcribe
                transcription = self.transcribe_audio(str(wav_path), uttid, use_gpu=1)
                
                if transcription:
                    print(f"✓ Transcription: {transcription}")
                    results.append({
                        "file": audio_file,
                        "uttid": uttid,
                        "transcription": transcription,
                        "timestamp": datetime.now().isoformat()
                    })
                    successful_transcriptions += 1
                else:
                    print(f"✗ Failed to transcribe {audio_file}")
                    results.append({
                        "file": audio_file,
                        "uttid": uttid,
                        "transcription": None,
                        "error": "Transcription failed",
                        "timestamp": datetime.now().isoformat()
                    })
                    
                # Clean up temporary WAV file
                if wav_path.exists():
                    wav_path.unlink()
            else:
                results.append({
                    "file": audio_file,
                    "uttid": uttid,
                    "transcription": None,
                    "error": "Audio conversion failed",
                    "timestamp": datetime.now().isoformat()
                })
                
        # Save results
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"transcription_results_{timestamp}.json"
            
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            
        print(f"\n" + "="*60)
        print(f"PROCESSING COMPLETE")
        print(f"Total files: {len(audio_files)}")
        print(f"Successful transcriptions: {successful_transcriptions}")
        print(f"Failed transcriptions: {len(audio_files) - successful_transcriptions}")
        print(f"Results saved to: {output_file}")
        print(f"="*60)
        
        # Clean up temp directory
        if self.temp_dir.exists():
            for temp_file in self.temp_dir.iterdir():
                temp_file.unlink()
            self.temp_dir.rmdir()


def main():
    """Main function to run the audio processor."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process audio files with FireRedASR")
    parser.add_argument("--audio_folder", default="audio_sample", 
                       help="Path to folder containing audio files (default: audio_sample)")
    parser.add_argument("--model_dir", default="FireRedASR/pretrained_models/FireRedASR-AED-L",
                       help="Path to FireRedASR model directory")
    parser.add_argument("--output", default=None,
                       help="Output JSON file path (default: auto-generated)")
    parser.add_argument("--gpu", type=int, default=1,
                       help="Use GPU (1) or CPU (0) - default: 1")
    
    args = parser.parse_args()
    
    # Check if audio folder exists
    if not os.path.exists(args.audio_folder):
        print(f"Error: Audio folder '{args.audio_folder}' does not exist")
        sys.exit(1)
        
    # Check if model directory exists
    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory '{args.model_dir}' does not exist")
        print("Make sure you have downloaded the FireRedASR-AED-L model")
        sys.exit(1)
        
    # Check if ffmpeg is available
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: ffmpeg is not installed or not in PATH")
        print("Please install ffmpeg to convert audio files")
        sys.exit(1)
        
    # Create and run processor
    processor = AudioProcessor(args.model_dir)
    processor.process_audio_folder(args.audio_folder, args.output)


if __name__ == "__main__":
    main()

