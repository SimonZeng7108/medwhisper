#!/usr/bin/env python3
"""
Expert ASR + Diarization Pipeline with Exact Output Format
=========================================================

This script provides the integrated ASR + Expert Diarization pipeline 
with the exact JSON output structure as specified.

Features:
- FireRedASR speech-to-text
- Expert diarization annotation following professional guidelines
- Text analysis for boundary refinement (discourse markers, punctuation)
- Stable SPEAKER_1..N labeling
- Exact demanded JSON output format

Usage:
    python expert_asr_diarization.py --file audio.mp3
    python expert_asr_diarization.py --files *.mp3 --min_speakers 2
"""

import os
import sys
from pathlib import Path

# Setup environment
current_dir = Path(__file__).parent
firered_dir = current_dir / "FireRedASR"
sys.path.insert(0, str(firered_dir))
os.environ['PATH'] = f"{firered_dir}/fireredasr/:{firered_dir}/fireredasr/utils/:{os.environ.get('PATH', '')}"
os.environ['PYTHONPATH'] = f"{firered_dir}:{os.environ.get('PYTHONPATH', '')}"

# Import the main processor
from asr_with_diarization import ASRWithDiarization, main

if __name__ == "__main__":
    print("🎯 Expert ASR + Diarization Pipeline")
    print("====================================")
    print("📋 Output format: Professional annotation standard")
    print("🎭 Features: Discourse markers, stable labeling, text analysis")
    print("🌍 Languages: Chinese, dialects, English")
    print("")
    
    # Run the main pipeline with expert annotation
    main()
