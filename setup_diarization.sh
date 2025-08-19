#!/bin/bash

# Speaker Diarization Setup Script
# ================================
# This script sets up speaker diarization capabilities for the ASR pipeline

set -e

echo "🎭 Setting up Speaker Diarization for FireRedASR"
echo "==============================================="

# Activate the FireRedASR environment
eval "$(conda shell.bash hook)"
conda activate fireredasr

echo "📦 Installing pyannote.audio for speaker diarization..."
pip install pyannote.audio

echo "📦 Installing additional audio processing dependencies for aggressive detection..."
pip install librosa soundfile numpy scipy

echo "🎯 Setting up aggressive diarization features..."
echo "  - Energy-based speaker change detection"
echo "  - Spectral feature analysis (MFCC, centroid, rolloff)"
echo "  - Automatic speaker splitting for long audio"

echo "🔑 Setting up HuggingFace authentication (optional)..."
echo ""
echo "For advanced speaker diarization, you can:"
echo "1. Create a HuggingFace account at https://huggingface.co"
echo "2. Get an access token from https://huggingface.co/settings/tokens"
echo "3. Run: huggingface-cli login"
echo ""
echo "Or use basic speaker detection (no HF token required)"

echo ""
echo "✅ Diarization setup complete!"
echo ""
echo "Usage examples:"
echo "# Basic usage (no HF token)"
echo "python asr_with_diarization.py --file audio.mp3 --no_hf_token"
echo ""
echo "# Advanced usage (with HF token)"
echo "python asr_with_diarization.py --file audio.mp3"
echo ""
echo "# Limit speakers"
echo "python asr_with_diarization.py --file meeting.mp3 --max_speakers 3"
