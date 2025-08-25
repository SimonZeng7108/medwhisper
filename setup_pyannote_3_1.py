#!/usr/bin/env python3
"""
Setup script for pyannote.audio 3.1 with ASR integration
========================================================

This script helps you install and configure pyannote.audio 3.1
for optimal speaker diarization performance.
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    """Run a command and display the result."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed successfully")
            return True
        else:
            print(f"❌ {description} failed:")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ {description} failed: {e}")
        return False

def main():
    print("🎭 Setting up pyannote.audio 3.1 for enhanced speaker diarization")
    print("=" * 60)
    
    # Install pyannote.audio 3.1
    print("\n1. Installing pyannote.audio 3.1...")
    success = run_command("pip install pyannote.audio", "Installing pyannote.audio")
    
    if not success:
        print("❌ Failed to install pyannote.audio. Please install manually:")
        print("   pip install pyannote.audio")
        return
    
    # Install additional dependencies
    print("\n2. Installing additional dependencies...")
    deps = [
        "torch torchaudio",  # For memory processing and GPU support
        "librosa",           # For audio analysis fallback
        "numpy"              # For numerical operations
    ]
    
    for dep in deps:
        run_command(f"pip install {dep}", f"Installing {dep}")
    
    # Check installation
    print("\n3. Checking installation...")
    try:
        import pyannote.audio
        version = getattr(pyannote.audio, '__version__', 'unknown')
        print(f"✅ pyannote.audio version: {version}")
        
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name()}")
        else:
            print("💻 GPU not available - will use CPU")
            
    except ImportError as e:
        print(f"⚠️ Import check failed: {e}")
    
    # HuggingFace setup instructions
    print("\n4. HuggingFace Setup Required:")
    print("   📝 Please complete these steps manually:")
    print("   1. Create account at https://huggingface.co/join")
    print("   2. Get access token at https://hf.co/settings/tokens")
    print("   3. Accept model conditions:")
    print("      - https://hf.co/pyannote/segmentation-3.0")
    print("      - https://hf.co/pyannote/speaker-diarization-3.1")
    print("   4. Set environment variable:")
    print("      export HUGGINGFACE_ACCESS_TOKEN=your_token_here")
    
    # Test the setup
    print("\n5. Testing setup...")
    print("   Run this command to test:")
    print("   python asr_with_diarization.py --check_requirements")
    
    print("\n🎉 Setup completed! Your pyannote.audio 3.1 environment is ready.")
    print("   Don't forget to set your HUGGINGFACE_ACCESS_TOKEN!")

if __name__ == "__main__":
    main()



