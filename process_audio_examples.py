#!/usr/bin/env python3
"""
Example Usage Script for FireRedASR Audio Processing
=================================================

This script demonstrates various ways to use the FireRedASR audio processor
with support for multiple languages and unlimited duration.

Author: Generated for Medwhisper project
Date: 2025
"""

import os
import sys
from pathlib import Path

# Add FireRedASR to path
current_dir = Path(__file__).parent
firered_dir = current_dir / "FireRedASR"
sys.path.insert(0, str(firered_dir))

from audio_processor import AudioProcessor


def example_single_file():
    """Example: Process a single audio file."""
    print("🎵 Example: Processing single file")
    print("=" * 40)
    
    processor = AudioProcessor()
    
    # Process the bullet.mp3 file
    audio_file = "audio_sample/bullet.mp3"
    if os.path.exists(audio_file):
        processor.process_single_file(audio_file, "single_file_results.json")
    else:
        print(f"File {audio_file} not found")


def example_multiple_files():
    """Example: Process multiple specific files."""
    print("\n📁 Example: Processing multiple specific files")
    print("=" * 50)
    
    processor = AudioProcessor()
    
    # Process both files in audio_sample
    audio_files = [
        "audio_sample/bullet.mp3",
        "audio_sample/hinton.mp3"
    ]
    
    # Filter existing files
    existing_files = [f for f in audio_files if os.path.exists(f)]
    
    if existing_files:
        processor.process_audio_files(existing_files, "multiple_files_results.json")
    else:
        print("No audio files found")


def example_folder_processing():
    """Example: Process entire folder."""
    print("\n📁 Example: Processing entire folder")
    print("=" * 40)
    
    processor = AudioProcessor()
    processor.process_audio_folder("audio_sample", "folder_results.json")


def example_long_audio_chunking():
    """Example: Demonstrate chunking for long audio (simulated)."""
    print("\n⏱️ Example: Long audio processing with chunking")
    print("=" * 50)
    
    print("This example would demonstrate chunking for audio > 50 seconds")
    print("The system automatically:")
    print("1. Detects audio duration")
    print("2. Splits into 50-second chunks if needed")
    print("3. Processes each chunk separately")
    print("4. Combines transcriptions")
    print("5. No duration limits!")


def main():
    """Run all examples."""
    print("🔥 FireRedASR Processing Examples")
    print("=================================")
    print("🌍 Languages: Mandarin Chinese, Chinese dialects, English")
    print("⏱️ Duration: No limits (automatic chunking)")
    print("🎯 Processing: Individual files, multiple files, or folders")
    print("")
    
    # Set up environment
    os.environ['PATH'] = f"{firered_dir}/fireredasr/:{firered_dir}/fireredasr/utils/:{os.environ.get('PATH', '')}"
    os.environ['PYTHONPATH'] = f"{firered_dir}:{os.environ.get('PYTHONPATH', '')}"
    
    try:
        # Run examples
        example_single_file()
        example_multiple_files()
        example_folder_processing()
        example_long_audio_chunking()
        
        print("\n✅ All examples completed!")
        print("Check the generated JSON files for results.")
        
    except Exception as e:
        print(f"❌ Error running examples: {e}")
        print("Make sure:")
        print("1. FireRedASR environment is properly set up")
        print("2. Model is downloaded")
        print("3. Audio files exist in audio_sample/")


if __name__ == "__main__":
    main()
