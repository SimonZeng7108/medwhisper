#!/usr/bin/env python3
"""
Test Script for Integrated ASR + Diarization Pipeline
===================================================

This script demonstrates the integrated FireRedASR + Speaker Diarization functionality.
"""

import os
import sys
import json
from pathlib import Path

# Setup environment
current_dir = Path(__file__).parent
firered_dir = current_dir / "FireRedASR"
sys.path.insert(0, str(firered_dir))

# Set environment variables
os.environ['PATH'] = f"{firered_dir}/fireredasr/:{firered_dir}/fireredasr/utils/:{os.environ.get('PATH', '')}"
os.environ['PYTHONPATH'] = f"{firered_dir}:{os.environ.get('PYTHONPATH', '')}"

def test_basic_functionality():
    """Test the basic ASR + diarization pipeline without advanced dependencies."""
    print("🧪 Testing Basic ASR + Diarization (No external dependencies)")
    print("=" * 60)
    
    try:
        from asr_with_diarization import ASRWithDiarization
        
        # Initialize processor (without HF token to test basic functionality)
        processor = ASRWithDiarization(use_hf_token=False)
        
        # Test with existing audio files
        audio_files = ["audio_sample/bullet.mp3", "audio_sample/hinton.mp3"]
        existing_files = [f for f in audio_files if os.path.exists(f)]
        
        if not existing_files:
            print("❌ No test audio files found")
            return
        
        print(f"📁 Testing with {len(existing_files)} files:")
        for file in existing_files:
            print(f"  - {file}")
        print("")
        
        # Process first file as demo
        test_file = existing_files[0]
        print(f"🎵 Processing: {test_file}")
        
        result = processor.process_audio_file(test_file, max_speakers=2)
        
        print("\n📊 Results:")
        print("-" * 40)
        print(f"Speakers found: {result['summary']['num_speakers']}")
        print(f"Confidence: {result['summary']['confidence']:.2f}")
        print(f"Segments: {len(result['segments'])}")
        
        # Show first segment as example
        if result['segments']:
            seg = result['segments'][0]
            print(f"\nExample segment:")
            print(f"  Speaker: {seg['speaker']}")
            print(f"  Time: {seg['start']:.1f}s - {seg['end']:.1f}s") 
            print(f"  Text: {seg['text'][:100]}{'...' if len(seg['text']) > 100 else ''}")
        
        # Save demo result
        with open("demo_asr_diarization_result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Demo result saved to: demo_asr_diarization_result.json")
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()

def show_expected_output_format():
    """Show the expected JSON output format."""
    print("\n📋 Expected Output Format:")
    print("=" * 30)
    
    example_output = {
        "speakers": [
            {"id": "SPEAKER_1", "description": "Speaker identified by voice characteristics"},
            {"id": "SPEAKER_2", "description": "Speaker identified by voice characteristics"}
        ],
        "segments": [
            {
                "start": 0.0,
                "end": 5.2,
                "speaker": "SPEAKER_1", 
                "text": "Example transcription text for speaker 1"
            },
            {
                "start": 5.2,
                "end": 10.5,
                "speaker": "SPEAKER_2",
                "text": "Example transcription text for speaker 2"
            }
        ],
        "summary": {
            "num_speakers": 2,
            "notes": "Processing notes and methodology used",
            "confidence": 0.85
        },
        "metadata": {
            "file": "audio_sample/example.mp3",
            "duration_seconds": 120.5,
            "transcription_full": "Complete transcription text...",
            "timestamp": "2025-01-24T10:30:00.000000"
        }
    }
    
    print(json.dumps(example_output, indent=2, ensure_ascii=False))

def main():
    """Run tests and demonstrations."""
    print("🔥 FireRedASR + Speaker Diarization Test Suite")
    print("=" * 50)
    print("🌍 Languages: Mandarin Chinese, Chinese dialects, English")
    print("🎭 Feature: Speaker identification + Speech-to-text")
    print("⏱️ Duration: No limits (automatic chunking)")
    print("")
    
    # Show expected format
    show_expected_output_format()
    
    # Test basic functionality
    test_basic_functionality()
    
    print("\n🎯 Usage Instructions:")
    print("=" * 25)
    print("1. Install dependencies:")
    print("   ./setup_diarization.sh")
    print("")
    print("2. Basic usage (no HF token needed):")
    print("   python asr_with_diarization.py --file audio.mp3 --no_hf_token")
    print("")
    print("3. Advanced usage (with HuggingFace token):")
    print("   python asr_with_diarization.py --file audio.mp3")
    print("")
    print("4. Multiple files with speaker limit:")
    print("   python asr_with_diarization.py --files *.mp3 --max_speakers 3")

if __name__ == "__main__":
    main()
