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
            
    def get_audio_duration(self, audio_path):
        """
        Get audio duration using ffprobe.
        
        Args:
            audio_path (str): Path to audio file
            
        Returns:
            float: Duration in seconds, or 0 if error
        """
        try:
            cmd = [
                "ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                "-of", "csv=p=0", audio_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return float(result.stdout.strip())
            return 0
        except Exception:
            return 0
    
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
    
    def split_audio_chunks(self, audio_path, chunk_duration=50):
        """
        Split long audio into chunks for processing.
        
        Args:
            audio_path (str): Path to audio file
            chunk_duration (int): Duration of each chunk in seconds
            
        Returns:
            list: List of chunk file paths
        """
        duration = self.get_audio_duration(audio_path)
        if duration <= chunk_duration:
            return [audio_path]
        
        chunks = []
        uttid = Path(audio_path).stem
        
        try:
            num_chunks = int(duration / chunk_duration) + 1
            print(f"📝 Splitting {audio_path} ({duration:.1f}s) into {num_chunks} chunks...")
            
            for i in range(num_chunks):
                start_time = i * chunk_duration
                chunk_path = self.temp_dir / f"{uttid}_chunk_{i:03d}.wav"
                
                cmd = [
                    "ffmpeg", "-y", "-i", audio_path,
                    "-ss", str(start_time), "-t", str(chunk_duration),
                    "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le",
                    "-f", "wav", str(chunk_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    # Check if chunk has meaningful audio content
                    chunk_duration_actual = self.get_audio_duration(str(chunk_path))
                    if chunk_duration_actual > 0.5:  # At least 0.5 seconds
                        chunks.append(str(chunk_path))
                        print(f"  ✓ Created chunk {i+1}: {chunk_duration_actual:.1f}s")
                    else:
                        chunk_path.unlink()  # Remove empty chunk
                else:
                    print(f"  ✗ Failed to create chunk {i+1}")
                    
            return chunks
            
        except Exception as e:
            print(f"✗ Error splitting audio: {e}")
            return [audio_path]
            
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
            
    def process_audio_files(self, audio_paths, output_file=None):
        """
        Process specified audio files (supports unlimited duration through chunking).
        
        Args:
            audio_paths (list): List of audio file paths to process
            output_file (str): Path to output JSON file (optional)
        """
        if not audio_paths:
            print("No audio files specified")
            return
            
        print(f"📁 Processing {len(audio_paths)} audio file(s) with unlimited duration support")
        print("🌍 Languages supported: Mandarin Chinese, Chinese dialects, English")
        print("⏱️ No duration limits (automatic chunking for long files)")
        print("")
        
        # Show files to be processed
        for i, audio_file in enumerate(audio_paths, 1):
            duration = self.get_audio_duration(audio_file)
            print(f"  {i}. {audio_file} ({duration:.1f}s)")
        print("")
        
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
            
        results = []
        successful_transcriptions = 0
        
        for i, audio_file in enumerate(audio_paths, 1):
            print(f"\n[{i}/{len(audio_paths)}] Processing: {audio_file}")
            
            # Generate utterance ID from filename
            uttid = Path(audio_file).stem
            duration = self.get_audio_duration(audio_file)
            
            # Check if audio needs chunking
            if duration > 50:  # Split if longer than 50 seconds
                print(f"⏱️ Long audio detected ({duration:.1f}s), using chunking approach...")
                
                # Split into chunks
                chunks = self.split_audio_chunks(audio_file)
                
                if chunks:
                    chunk_transcriptions = []
                    
                    for j, chunk_path in enumerate(chunks):
                        chunk_uttid = f"{uttid}_chunk_{j:03d}"
                        print(f"  📝 Processing chunk {j+1}/{len(chunks)}: {Path(chunk_path).name}")
                        
                        transcription = self.transcribe_audio(chunk_path, chunk_uttid, use_gpu=1)
                        
                        if transcription:
                            chunk_transcriptions.append(transcription)
                            print(f"    ✓ Chunk transcription: {transcription[:100]}{'...' if len(transcription) > 100 else ''}")
                        else:
                            print(f"    ✗ Failed to transcribe chunk {j+1}")
                        
                        # Clean up chunk file
                        if Path(chunk_path).exists():
                            Path(chunk_path).unlink()
                    
                    # Combine chunk transcriptions
                    if chunk_transcriptions:
                        combined_transcription = " ".join(chunk_transcriptions)
                        print(f"✓ Combined transcription ({len(chunks)} chunks): {combined_transcription}")
                        
                        results.append({
                            "file": audio_file,
                            "uttid": uttid,
                            "transcription": combined_transcription,
                            "duration_seconds": duration,
                            "chunks_processed": len(chunks),
                            "timestamp": datetime.now().isoformat()
                        })
                        successful_transcriptions += 1
                    else:
                        print(f"✗ Failed to transcribe any chunks from {audio_file}")
                        results.append({
                            "file": audio_file,
                            "uttid": uttid,
                            "transcription": None,
                            "error": "All chunks failed transcription",
                            "duration_seconds": duration,
                            "chunks_attempted": len(chunks),
                            "timestamp": datetime.now().isoformat()
                        })
                else:
                    print(f"✗ Failed to split {audio_file} into chunks")
                    results.append({
                        "file": audio_file,
                        "uttid": uttid,
                        "transcription": None,
                        "error": "Audio chunking failed",
                        "duration_seconds": duration,
                        "timestamp": datetime.now().isoformat()
                    })
            else:
                # Standard processing for short files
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
                            "duration_seconds": duration,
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
                            "duration_seconds": duration,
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
                        "duration_seconds": duration,
                        "timestamp": datetime.now().isoformat()
                    })
                
        # Save results
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"transcription_results_{timestamp}.json"
            
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            
        print(f"\n" + "="*60)
        print(f"🎉 PROCESSING COMPLETE")
        print(f"Total files: {len(audio_paths)}")
        print(f"Successful transcriptions: {successful_transcriptions}")
        print(f"Failed transcriptions: {len(audio_paths) - successful_transcriptions}")
        print(f"Results saved to: {output_file}")
        print(f"🌍 Supported languages: Mandarin Chinese, Chinese dialects, English")
        print(f"⏱️ No duration limits applied (chunking used for long files)")
        print(f"="*60)
        
        # Clean up temp directory
        if self.temp_dir.exists():
            for temp_file in self.temp_dir.iterdir():
                temp_file.unlink()
            self.temp_dir.rmdir()
            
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
            
        print(f"Found {len(audio_files)} audio files in {audio_folder}")
        self.process_audio_files(audio_files, output_file)
        
    def process_single_file(self, audio_file, output_file=None):
        """
        Process a single audio file.
        
        Args:
            audio_file (str): Path to audio file
            output_file (str): Path to output JSON file (optional)
        """
        if not os.path.exists(audio_file):
            print(f"❌ Error: Audio file '{audio_file}' does not exist")
            return
            
        print(f"🎵 Processing single file: {audio_file}")
        self.process_audio_files([audio_file], output_file)


def main():
    """Main function to run the audio processor."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process audio files with FireRedASR - Supports multiple languages and unlimited duration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process entire folder (default)
  python audio_processor.py
  
  # Process specific file
  python audio_processor.py --file audio_sample/hinton.mp3
  
  # Process multiple specific files
  python audio_processor.py --files audio_sample/file1.mp3 audio_sample/file2.wav
  
  # Process folder with custom output
  python audio_processor.py --audio_folder my_audio --output my_results.json
  
  # Force CPU usage for memory constraints
  python audio_processor.py --file large_audio.mp3 --gpu 0

Supported Languages: Mandarin Chinese, Chinese dialects, English
No Duration Limits: Automatic chunking for long audio files
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--file", 
                           help="Process single audio file")
    input_group.add_argument("--files", nargs="+",
                           help="Process multiple specific audio files")
    input_group.add_argument("--audio_folder", default="audio_sample", 
                           help="Process all audio files in folder (default: audio_sample)")
    
    # Other options
    parser.add_argument("--model_dir", default="FireRedASR/pretrained_models/FireRedASR-AED-L",
                       help="Path to FireRedASR model directory")
    parser.add_argument("--output", default=None,
                       help="Output JSON file path (default: auto-generated)")
    parser.add_argument("--gpu", type=int, default=1,
                       help="Use GPU (1) or CPU (0) - default: 1")
    
    args = parser.parse_args()
    
    # Determine which files to process
    if args.file:
        # Single file mode
        if not os.path.exists(args.file):
            print(f"❌ Error: Audio file '{args.file}' does not exist")
            sys.exit(1)
        audio_files = [args.file]
        print(f"🎵 Single file mode: {args.file}")
        
    elif args.files:
        # Multiple files mode
        audio_files = []
        for file_path in args.files:
            if os.path.exists(file_path):
                audio_files.append(file_path)
            else:
                print(f"⚠️ Warning: File '{file_path}' does not exist, skipping...")
        
        if not audio_files:
            print("❌ Error: No valid audio files found")
            sys.exit(1)
            
        print(f"📁 Multiple files mode: {len(audio_files)} files")
        
    else:
        # Folder mode (default)
        if not os.path.exists(args.audio_folder):
            print(f"❌ Error: Audio folder '{args.audio_folder}' does not exist")
            sys.exit(1)
            
        # Find audio files in folder
        audio_extensions = ["*.mp3", "*.wav", "*.m4a", "*.flac", "*.ogg"]
        audio_files = []
        for ext in audio_extensions:
            audio_files.extend(glob.glob(os.path.join(args.audio_folder, ext)))
            
        if not audio_files:
            print(f"❌ No audio files found in '{args.audio_folder}'")
            sys.exit(1)
            
        print(f"📁 Folder mode: {len(audio_files)} files in {args.audio_folder}")
        
    # Check if model directory exists
    if not os.path.exists(args.model_dir):
        print(f"❌ Error: Model directory '{args.model_dir}' does not exist")
        print("Make sure you have downloaded the FireRedASR-AED-L model")
        sys.exit(1)
        
    # Check if ffmpeg and ffprobe are available
    for tool in ["ffmpeg", "ffprobe"]:
        try:
            subprocess.run([tool, "-version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"❌ Error: {tool} is not installed or not in PATH")
            print(f"Please install {tool} to process audio files")
            sys.exit(1)
    
    print("🔥 FireRedASR Audio Processor")
    print("============================")
    print("🌍 Languages: Mandarin Chinese, Chinese dialects, English")
    print("⏱️ Duration: No limits (automatic chunking)")
    print(f"🖥️ Processing: {'GPU' if args.gpu else 'CPU'}")
    print("")
        
    # Create and run processor
    processor = AudioProcessor(args.model_dir)
    processor.process_audio_files(audio_files, args.output)


if __name__ == "__main__":
    main()

