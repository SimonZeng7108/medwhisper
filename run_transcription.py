#!/usr/bin/env python3
"""
Simple Runner Script for Audio Transcription
===========================================

This is a simplified script to run audio transcription using FireRedASR.
Run this script after setting up the environment.

Usage:
    python run_transcription.py

Requirements:
- FireRedASR environment set up
- Audio files in audio_sample folder
- ffmpeg installed
"""

import os
import sys
from pathlib import Path

def setup_environment():
    """Set up the required environment variables."""
    current_dir = Path(__file__).parent
    firered_dir = current_dir / "FireRedASR"
    
    # Add to Python path
    sys.path.insert(0, str(firered_dir))
    
    # Set environment variables
    firered_utils = firered_dir / "fireredasr" / "utils"
    firered_main = firered_dir / "fireredasr"
    
    # Add to PATH
    current_path = os.environ.get('PATH', '')
    new_path = f"{firered_main}:{firered_utils}:{current_path}"
    os.environ['PATH'] = new_path
    
    # Set PYTHONPATH
    current_pythonpath = os.environ.get('PYTHONPATH', '')
    new_pythonpath = f"{firered_dir}:{current_pythonpath}"
    os.environ['PYTHONPATH'] = new_pythonpath

def main():
    """Main function to run transcription."""
    print("Setting up environment...")
    setup_environment()
    
    print("Starting audio transcription...")
    
    # Import and run the audio processor
    try:
        from audio_processor import AudioProcessor
        
        # Create processor instance
        processor = AudioProcessor()
        
        # Process audio files
        processor.process_audio_folder()
        
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure FireRedASR is properly set up and dependencies are installed")
    except Exception as e:
        print(f"Error during processing: {e}")

if __name__ == "__main__":
    main()

