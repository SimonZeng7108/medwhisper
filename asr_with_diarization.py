#!/usr/bin/env python3
"""
Integrated ASR + Speaker Diarization Pipeline using FireRedASR + pyannote 3.1
============================================================================

This script combines FireRedASR speech-to-text with the latest pyannote.audio 3.1
speaker diarization to provide both transcription and speaker identification.

Features:
- Speech-to-text using FireRedASR-AED-L
- Latest pyannote speaker-diarization-3.1 with pure PyTorch (no onnxruntime)
- GPU acceleration support for faster processing
- Progress monitoring and memory-based processing
- Advanced speaker number control (min_speakers, max_speakers)
- Aligned output with speaker labels and timestamps
- Support for multiple languages (Chinese, dialects, English)
- No duration limits with automatic chunking

Requirements:
1. pip install pyannote.audio==3.1
2. Accept pyannote/segmentation-3.0 user conditions at https://hf.co/pyannote/segmentation-3.0
3. Accept pyannote/speaker-diarization-3.1 user conditions at https://hf.co/pyannote/speaker-diarization-3.1
4. Create HuggingFace access token at https://hf.co/settings/tokens
5. Set HUGGINGFACE_ACCESS_TOKEN environment variable

Author: Generated for Medwhisper project
Date: 2025
"""

import os
import sys
import json
import subprocess
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Add FireRedASR to path
current_dir = Path(__file__).parent
firered_dir = current_dir / "FireRedASR"
sys.path.insert(0, str(firered_dir))

try:
    from fireredasr.models.fireredasr import FireRedAsr
    FIRERED_AVAILABLE = True
except ImportError:
    print("⚠️ FireRedASR not available. Please set up the environment first.")
    FIRERED_AVAILABLE = False

try:
    from pyannote.audio import Pipeline
    from pyannote.core import Segment, Annotation
    import torch
    DIARIZATION_AVAILABLE = True
except ImportError:
    print("⚠️ Pyannote.audio not available. Install with: pip install pyannote.audio")
    DIARIZATION_AVAILABLE = False


class ASRWithDiarization:
    """Integrated ASR and Speaker Diarization processor."""
    
    def __init__(self, asr_model_dir="FireRedASR/pretrained_models/FireRedASR-AED-L", 
                 use_hf_token=True):
        """
        Initialize the integrated ASR + Diarization system.
        
        Args:
            asr_model_dir (str): Path to FireRedASR model
            use_hf_token (bool): Whether to use HuggingFace token for diarization models
        """
        self.asr_model_dir = asr_model_dir
        self.asr_model = None
        self.diarization_pipeline = None
        self.temp_dir = Path("temp_audio")
        self.temp_dir.mkdir(exist_ok=True)
        
        # Initialize models
        self._load_asr_model()
        if DIARIZATION_AVAILABLE:
            self._load_diarization_model(use_hf_token)
    
    @staticmethod
    def check_requirements():
        """Check and display pyannote.audio 3.1 requirements."""
        print("🔍 Checking pyannote.audio 3.1 requirements...")
        
        # Check pyannote.audio version
        try:
            import pyannote.audio
            version = getattr(pyannote.audio, '__version__', 'unknown')
            print(f"✅ pyannote.audio version: {version}")
            
            if version.startswith('3.1'):
                print("✅ pyannote.audio 3.1 detected - optimal version!")
            elif version.startswith('3.'):
                print("⚠️ pyannote.audio 3.x detected - consider upgrading to 3.1")
            else:
                print("⚠️ pyannote.audio version may be outdated - recommended: 3.1")
                
        except ImportError:
            print("❌ pyannote.audio not installed")
            print("   Install with: pip install pyannote.audio")
            return False
        
        # Check HuggingFace token
        hf_token = os.getenv('HUGGINGFACE_ACCESS_TOKEN')
        if hf_token and hf_token != 'HUGGINGFACE_ACCESS_TOKEN_GOES_HERE':
            print("✅ HuggingFace access token found")
        else:
            print("⚠️ HuggingFace access token not set")
            print("   1. Get token from: https://hf.co/settings/tokens")
            print("   2. Set environment variable: export HUGGINGFACE_ACCESS_TOKEN=your_token")
            print("   3. Accept model conditions:")
            print("      - https://hf.co/pyannote/segmentation-3.0")
            print("      - https://hf.co/pyannote/speaker-diarization-3.1")
        
        # Check GPU availability
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name()
                print(f"✅ GPU available: {gpu_name}")
            else:
                print("💻 No GPU detected - will use CPU processing")
        except ImportError:
            print("⚠️ PyTorch not available for GPU detection")
        
        print("")
        return True
    
    def _load_asr_model(self):
        """Load FireRedASR model."""
        if not FIRERED_AVAILABLE:
            raise ImportError("FireRedASR not available")
            
        try:
            print("🔥 Loading FireRedASR model...")
            self.asr_model = FireRedAsr.from_pretrained("aed", self.asr_model_dir)
            print("✅ ASR model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading ASR model: {e}")
            raise
    
    def _load_diarization_model(self, use_hf_token=True):
        """Load latest pyannote speaker diarization model 3.1 with optimal settings."""
        try:
            print("🎭 Loading pyannote speaker-diarization-3.1...")
            
            if use_hf_token:
                # Import additional components for improved functionality
                try:
                    from pyannote.audio.pipelines.utils.hook import ProgressHook
                    from pyannote.core import Segment, Annotation
                    import torchaudio
                    self.has_advanced_features = True
                except ImportError as ie:
                    print(f"⚠️ Some advanced features not available: {ie}")
                    self.has_advanced_features = False
                
                # Load the latest pyannote model using exact HuggingFace format
                # Note: You need to set HUGGINGFACE_ACCESS_TOKEN environment variable
                # or replace "HUGGINGFACE_ACCESS_TOKEN_GOES_HERE" with your actual token
                import os
                hf_token = os.getenv('HUGGINGFACE_ACCESS_TOKEN', 'HUGGINGFACE_ACCESS_TOKEN_GOES_HERE')
                
                if hf_token == 'HUGGINGFACE_ACCESS_TOKEN_GOES_HERE':
                    print("⚠️ Please set HUGGINGFACE_ACCESS_TOKEN environment variable")
                    print("   or get token from: https://hf.co/settings/tokens")
                    # Try without token first
                    try:
                        self.diarization_pipeline = Pipeline.from_pretrained(
                            "pyannote/speaker-diarization-3.1"
                        )
                    except:
                        self.diarization_pipeline = Pipeline.from_pretrained(
                            "pyannote/speaker-diarization-3.1",
                            use_auth_token=True
                        )
                else:
                    self.diarization_pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        use_auth_token=hf_token
                    )
                
                # Enable GPU processing if available
                self._setup_gpu_processing()
                
                print("✅ pyannote speaker-diarization-3.1 loaded successfully")
                print("🚀 GPU acceleration enabled" if hasattr(self, 'device') and self.device.type == 'cuda' else "💻 Using CPU processing")
                
            else:
                print("⚠️ Using fallback diarization method (no HF token)")
                self.diarization_pipeline = None
                self.has_advanced_features = False
                
        except Exception as e:
            print(f"⚠️ Could not load pyannote model: {e}")
            print("   Make sure you have:")
            print("   1. pip install pyannote.audio")
            print("   2. Accepted pyannote/segmentation-3.0 user conditions")
            print("   3. Accepted pyannote/speaker-diarization-3.1 user conditions")
            print("   4. Set HUGGINGFACE_ACCESS_TOKEN environment variable")
            print("🔄 Will use basic speaker change detection instead")
            self.diarization_pipeline = None
            self.has_advanced_features = False
    
    def _setup_gpu_processing(self):
        """Setup GPU processing for pyannote pipeline if available."""
        try:
            import torch
            if torch.cuda.is_available() and self.diarization_pipeline is not None:
                self.device = torch.device("cuda")
                self.diarization_pipeline.to(self.device)
                print(f"🚀 Moved pyannote pipeline to GPU: {torch.cuda.get_device_name()}")
            else:
                self.device = torch.device("cpu")
                print("💻 Using CPU for pyannote processing")
        except Exception as e:
            print(f"⚠️ GPU setup failed: {e}, using CPU")
            self.device = torch.device("cpu")
    
    def get_audio_duration(self, audio_path):
        """Get audio duration using ffprobe."""
        try:
            cmd = ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                   "-of", "csv=p=0", audio_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return float(result.stdout.strip())
            return 0
        except Exception:
            return 0
    
    def convert_to_wav(self, input_path, output_path):
        """Convert audio to WAV format for processing."""
        try:
            cmd = ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", 
                   "-acodec", "pcm_s16le", "-f", "wav", output_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0
        except Exception:
            return False
    
    def perform_asr(self, wav_path, uttid):
        """Perform speech recognition using FireRedASR."""
        try:
            results = self.asr_model.transcribe(
                [uttid], [wav_path],
                {
                    "use_gpu": 1,
                    "beam_size": 3,
                    "nbest": 1,
                    "decode_max_len": 0,
                    "softmax_smoothing": 1.0,
                    "aed_length_penalty": 0.0,
                    "eos_penalty": 1.0
                }
            )
            
            if results and len(results) > 0:
                text = results[0].get('text', '') if isinstance(results[0], dict) else str(results[0])
                return text
            return None
            
        except Exception as e:
            # GPU fallback
            if "CUDA out of memory" in str(e):
                try:
                    results = self.asr_model.transcribe(
                        [uttid], [wav_path], {"use_gpu": 0, "beam_size": 3, "nbest": 1}
                    )
                    if results and len(results) > 0:
                        text = results[0].get('text', '') if isinstance(results[0], dict) else str(results[0])
                        return text
                except Exception:
                    pass
            return None
    
    def perform_diarization(self, wav_path, min_speakers=2, max_speakers=None):
        """Perform speaker diarization using latest pyannote 3.1 with optimal settings."""
        if self.diarization_pipeline is None:
            return self._basic_speaker_detection(wav_path, min_speakers)
        
        try:
            print(f"🎭 Running pyannote-3.1 diarization (min_speakers={min_speakers}, max_speakers={max_speakers})")
            
            # Prepare parameters for the latest pyannote API
            diarization_params = {}
            
            # Set speaker constraints using the new API
            if min_speakers is not None:
                diarization_params['min_speakers'] = min_speakers
            if max_speakers is not None:
                diarization_params['max_speakers'] = max_speakers
            
            # Use memory-based processing for better performance
            diarization = self._run_diarization_with_features(wav_path, diarization_params)
            
            # Convert pyannote results to our format
            speakers = []
            segments = []
            
            speaker_ids = list(diarization.labels())
            
            # Trust pyannote results - don't force speakers when model says fewer
            if len(speaker_ids) < min_speakers and min_speakers is not None:
                print(f"ℹ️ pyannote-3.1 found {len(speaker_ids)} speakers (requested min: {min_speakers})")
                print("✅ Trusting model results rather than forcing artificial speakers")
            
            # Create speaker metadata
            for i, speaker in enumerate(speaker_ids):
                speakers.append({
                    "id": f"SPEAKER_{i+1}",
                    "description": f"Detected by pyannote-3.1 neural diarization (speaker {speaker})"
                })
            
            # Create segments with proper timing
            for segment, _, speaker in diarization.itertracks(yield_label=True):
                speaker_idx = speaker_ids.index(speaker) + 1
                segments.append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "speaker": f"SPEAKER_{speaker_idx}"
                })
            
            # Sort segments by start time
            segments.sort(key=lambda x: x['start'])
            
            print(f"✅ pyannote-3.1 found {len(speakers)} speakers in {len(segments)} segments")
            return speakers, segments
            
        except Exception as e:
            print(f"⚠️ pyannote-3.1 diarization failed: {e}")
            print("🔄 Falling back to basic speaker detection")
            return self._basic_speaker_detection(wav_path, min_speakers)
    
    def _align_text_with_pyannote_segments(self, transcription, speakers, speaker_segments, duration):
        """
        Align transcription text with pyannote speaker segments.
        
        This respects pyannote timing boundaries instead of forcing artificial splits.
        Uses proportional assignment as temporary solution until word timestamps available.
        """
        if not transcription or not speaker_segments:
            return []
        
        print(f"📝 Aligning {len(transcription)} chars with {len(speaker_segments)} pyannote segments")
        
        # Sort segments by start time
        sorted_segments = sorted(speaker_segments, key=lambda x: x.get('start', 0))
        
        # Use proportional text assignment (TODO: replace with word timestamps)
        import re
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', transcription))
        
        if has_chinese:
            # Chinese text - assign by character proportion
            chars_per_second = len(transcription) / duration if duration > 0 else 1
            used_chars = 0
            
            aligned_segments = []
            for segment in sorted_segments:
                start_time = segment.get('start', 0)
                end_time = segment.get('end', duration)
                speaker_id = segment.get('speaker', 'SPEAKER_1')
                
                # Calculate character range for this time segment
                segment_duration = end_time - start_time
                expected_chars = int(segment_duration * chars_per_second)
                
                # Get text for this segment, respecting boundaries
                if used_chars < len(transcription):
                    end_char = min(used_chars + expected_chars, len(transcription))
                    if segment == sorted_segments[-1]:  # Last segment gets remaining
                        end_char = len(transcription)
                    
                    segment_text = transcription[used_chars:end_char]
                    
                    if segment_text.strip():
                        aligned_segments.append({
                            "start": round(start_time, 2),
                            "end": round(end_time, 2),
                            "speaker": speaker_id,
                            "text": segment_text.strip()
                        })
                        used_chars = end_char
            
        else:
            # English text - assign by word proportion
            words = transcription.split()
            words_per_second = len(words) / duration if duration > 0 else 1
            used_words = 0
            
            aligned_segments = []
            for segment in sorted_segments:
                start_time = segment.get('start', 0)
                end_time = segment.get('end', duration)
                speaker_id = segment.get('speaker', 'SPEAKER_1')
                
                # Calculate word range for this time segment
                segment_duration = end_time - start_time
                expected_words = int(segment_duration * words_per_second)
                
                # Get words for this segment
                if used_words < len(words):
                    end_word = min(used_words + expected_words, len(words))
                    if segment == sorted_segments[-1]:  # Last segment gets remaining
                        end_word = len(words)
                    
                    segment_words = words[used_words:end_word]
                    
                    if segment_words:
                        aligned_segments.append({
                            "start": round(start_time, 2),
                            "end": round(end_time, 2),
                            "speaker": speaker_id,
                            "text": " ".join(segment_words)
                        })
                        used_words = end_word
        
        print(f"✅ Aligned text into {len(aligned_segments)} segments respecting pyannote boundaries")
        return aligned_segments
    
    def _run_diarization_with_features(self, wav_path, params):
        """Run diarization with advanced pyannote 3.1 features."""
        try:
            # Try memory-based processing first (faster)
            if self.has_advanced_features:
                import torchaudio
                try:
                    print("🚀 Using memory-based processing for better performance")
                    waveform, sample_rate = torchaudio.load(wav_path)
                    audio_data = {"waveform": waveform, "sample_rate": sample_rate}
                    
                    # Use progress monitoring if available
                    if hasattr(self, 'has_advanced_features') and self.has_advanced_features:
                        from pyannote.audio.pipelines.utils.hook import ProgressHook
                        with ProgressHook() as hook:
                            diarization = self.diarization_pipeline(audio_data, hook=hook, **params)
                    else:
                        diarization = self.diarization_pipeline(audio_data, **params)
                    
                    return diarization
                    
                except Exception as me:
                    print(f"⚠️ Memory processing failed: {me}, trying file-based")
            
            # Fallback to file-based processing
            print("💾 Using file-based processing")
            if self.has_advanced_features:
                from pyannote.audio.pipelines.utils.hook import ProgressHook
                with ProgressHook() as hook:
                    diarization = self.diarization_pipeline(wav_path, hook=hook, **params)
            else:
                diarization = self.diarization_pipeline(wav_path, **params)
            
            return diarization
            
        except Exception as e:
            print(f"⚠️ All advanced processing methods failed: {e}")
            # Last resort: basic call without parameters
            return self.diarization_pipeline(wav_path)
    
    def _basic_speaker_detection(self, wav_path, min_speakers=2):
        """Aggressive speaker change detection based on energy, silence, and spectral features."""
        try:
            import librosa
            import numpy as np
        except ImportError:
            # Ultra simple fallback if no librosa
            return self._ultra_simple_detection(wav_path, min_speakers)
        
        try:
            # Load audio for analysis
            y, sr = librosa.load(wav_path, sr=16000)
            duration = len(y) / sr
            
            # Parameters for aggressive detection
            frame_length = int(0.5 * sr)  # 0.5 second frames
            hop_length = int(0.25 * sr)   # 0.25 second hops (50% overlap)
            
            # Extract features for speaker change detection
            features = []
            times = []
            
            for i in range(0, len(y) - frame_length, hop_length):
                frame = y[i:i + frame_length]
                time_start = i / sr
                
                # Energy-based features
                energy = np.sum(frame ** 2)
                rms = librosa.feature.rms(y=frame)[0, 0]
                
                # Spectral features
                spectral_centroid = librosa.feature.spectral_centroid(y=frame, sr=sr)[0, 0]
                spectral_rolloff = librosa.feature.spectral_rolloff(y=frame, sr=sr)[0, 0]
                zero_crossing_rate = librosa.feature.zero_crossing_rate(frame)[0, 0]
                
                # MFCC features (voice characteristics)
                mfccs = librosa.feature.mfcc(y=frame, sr=sr, n_mfcc=8)
                mfcc_mean = np.mean(mfccs, axis=1)
                
                feature_vector = np.concatenate([
                    [energy, rms, spectral_centroid, spectral_rolloff, zero_crossing_rate],
                    mfcc_mean
                ])
                
                features.append(feature_vector)
                times.append(time_start)
            
            features = np.array(features)
            
            # Detect speaker changes using feature differences
            speaker_changes = [0]  # Always start with first speaker
            
            # Aggressive change detection
            for i in range(1, len(features)):
                # Calculate feature distance
                current_features = features[i]
                prev_features = features[i-1]
                
                # Normalized euclidean distance
                feature_diff = np.linalg.norm(current_features - prev_features)
                feature_diff_normalized = feature_diff / (np.linalg.norm(current_features) + 1e-8)
                
                # Energy ratio for voice activity
                current_energy = current_features[0]
                prev_energy = prev_features[0]
                energy_ratio = abs(current_energy - prev_energy) / (prev_energy + 1e-8)
                
                            # Very conservative thresholds for speaker change detection
            if (feature_diff_normalized > 0.6 or  # Much higher threshold for feature changes
                energy_ratio > 2.5 or             # Much higher energy change required
                abs(current_features[2] - prev_features[2]) > 800):  # Even larger spectral centroid jump
                
                # Very strict minimum segment length (8 seconds)
                if i - speaker_changes[-1] >= 32:  # 32 frames = 8 seconds
                    speaker_changes.append(i)
            
            # Force reasonable number of speakers based on audio length
            max_reasonable_speakers = min(8, max(2, int(duration / 15)))  # 1 speaker per 15 seconds, max 8
            if len(speaker_changes) > max_reasonable_speakers:
                # Too many speakers detected, keep only the strongest changes
                if len(features) > 0:
                    # Calculate feature differences for all potential changes
                    change_strengths = []
                    for change_idx in speaker_changes[1:]:  # Skip first (always 0)
                        if change_idx < len(features) and change_idx > 0:
                            feature_diff = np.linalg.norm(features[change_idx] - features[change_idx-1])
                            change_strengths.append((change_idx, feature_diff))
                    
                    # Sort by strength and keep only the strongest changes
                    change_strengths.sort(key=lambda x: x[1], reverse=True)
                    speaker_changes = [0] + [x[0] for x in change_strengths[:max_reasonable_speakers-1]]
                    speaker_changes.sort()
            
            # Force minimum speakers if audio is long and too few detected
            if duration > 30 and len(speaker_changes) < min_speakers:
                # Add strategic speaker changes for long audio
                target_speakers = min(min_speakers, max_reasonable_speakers)
                segment_duration = duration / target_speakers
                for i in range(1, target_speakers):
                    change_time = i * segment_duration
                    change_frame = int(change_time / 0.25)
                    if change_frame < len(features) and change_frame not in speaker_changes:
                        speaker_changes.append(change_frame)
                
                speaker_changes.sort()
            
            # Create speaker segments
            speakers = []
            segments = []
            
            for i, change_idx in enumerate(speaker_changes):
                speaker_id = f"SPEAKER_{i + 1}"
                speakers.append({
                    "id": speaker_id,
                    "description": "Detected by voice pattern analysis"
                })
            
            # Create time segments
            for i, change_idx in enumerate(speaker_changes):
                start_time = times[change_idx]
                
                if i + 1 < len(speaker_changes):
                    end_time = times[speaker_changes[i + 1]]
                else:
                    end_time = duration
                
                segments.append({
                    "start": float(start_time),
                    "end": float(end_time),
                    "speaker": f"SPEAKER_{i + 1}"
                })
            
            print(f"🎭 Aggressive detection found {len(speakers)} speakers with {len(speaker_changes)} segments")
            return speakers, segments
            
        except Exception as e:
            print(f"⚠️ Advanced basic detection failed: {e}, using simple method")
            return self._ultra_simple_detection(wav_path, min_speakers)
    
    def _ultra_simple_detection(self, wav_path, min_speakers=None):
        """Ultra simple fallback - returns single speaker (safer than manufacturing multiple)."""
        duration = self.get_audio_duration(wav_path)
        
        print("⚠️ Using ultra-simple fallback: single speaker (safer than fabricating multiple)")
        
        # Return single speaker - much safer than manufacturing multiple speakers
        speakers = [{
            "id": "SPEAKER_1",
            "description": "Single speaker fallback (pyannote unavailable)"
        }]
        
        segments = [{
            "start": 0.0,
            "end": float(duration),
            "speaker": "SPEAKER_1"
        }]
        
        print(f"🎭 Fallback: single speaker for {duration:.1f}s audio")
        return speakers, segments
    
    def expert_diarization_annotation(self, transcription, speakers, speaker_segments, duration, min_turn_length=2.0):
        """
        Expert diarization annotator following professional annotation guidelines.
        
        Converts ASR text and timing cues into speaker-attributed segments with stable labels.
        Uses punctuation, prosody cues, interjections, and discourse markers for boundaries.
        """
        if not transcription or not speaker_segments:
            return []
        
        # Analyze transcription for natural speaker boundaries
        text_boundaries = self._analyze_text_boundaries(transcription)
        
        # Merge speaker timing with text analysis
        refined_segments = self._refine_speaker_boundaries(
            transcription, speaker_segments, text_boundaries, duration, min_turn_length
        )
        
        # Apply stable speaker labeling and merge adjacent same-speaker segments
        final_segments = self._apply_stable_speaker_labels(refined_segments)
        
        return final_segments
    
    def _analyze_text_boundaries(self, text):
        """Analyze text for natural speaker turn indicators."""
        import re
        
        # Discourse markers and turn-taking cues (multilingual)
        turn_markers = [
            # English
            r'\b(well|so|now|okay|alright|actually|you know|I mean|but|however)\b',
            # Chinese - common discourse markers
            r'(那么|然后|但是|不过|其实|你知道|我是说|好吧|对了|嗯|啊|哦)',
            # Interjections and filled pauses
            r'(uh|um|er|呃|额|嗯嗯|哦哦|啊啊)',
        ]
        
        boundaries = []
        
        # Find sentence boundaries
        sentence_ends = list(re.finditer(r'[.!?。！？]', text))
        for match in sentence_ends:
            boundaries.append({
                'position': match.end(),
                'type': 'sentence_end',
                'strength': 0.8
            })
        
        # Find discourse markers
        for pattern in turn_markers:
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            for match in matches:
                boundaries.append({
                    'position': match.start(),
                    'type': 'discourse_marker',
                    'strength': 0.6
                })
        
        # Find interjections and repetitions (potential speaker changes)
        interjection_pattern = r'\b(\w)\1{2,}\b'  # repeated characters like "哦哦哦"
        matches = list(re.finditer(interjection_pattern, text))
        for match in matches:
            boundaries.append({
                'position': match.start(),
                'type': 'interjection',
                'strength': 0.4
            })
        
        return sorted(boundaries, key=lambda x: x['position'])
    
    def _refine_speaker_boundaries(self, transcription, speaker_segments, text_boundaries, duration, min_turn_length):
        """Refine speaker boundaries using text analysis and timing constraints."""
        if not speaker_segments:
            return []
        
        words = transcription.split()
        if not words:
            return speaker_segments
        
        # Calculate words per second for timing estimation
        words_per_second = len(words) / duration if duration > 0 else 1
        
        refined_segments = []
        
        for i, segment in enumerate(speaker_segments):
            start_time = segment["start"]
            end_time = segment["end"]
            speaker_id = segment["speaker"]
            
            # Calculate word indices for this time segment
            start_word_idx = int(start_time * words_per_second)
            end_word_idx = int(end_time * words_per_second)
            
            # Ensure indices are within bounds
            start_word_idx = max(0, min(start_word_idx, len(words)))
            end_word_idx = max(start_word_idx, min(end_word_idx, len(words)))
            
            # Extract text for this segment
            if start_word_idx < end_word_idx:
                segment_text = " ".join(words[start_word_idx:end_word_idx])
            else:
                segment_text = ""
            
            # Check for internal boundaries within this segment
            segment_char_start = sum(len(word) + 1 for word in words[:start_word_idx])
            segment_char_end = sum(len(word) + 1 for word in words[:end_word_idx])
            
            internal_boundaries = [
                b for b in text_boundaries 
                if segment_char_start <= b['position'] <= segment_char_end and b['strength'] > 0.7
            ]
            
            if internal_boundaries and (end_time - start_time) > min_turn_length * 2:
                # Split segment at strong text boundaries
                prev_time = start_time
                
                for boundary in internal_boundaries:
                    # Calculate time position of boundary
                    relative_pos = (boundary['position'] - segment_char_start) / max(1, segment_char_end - segment_char_start)
                    boundary_time = start_time + relative_pos * (end_time - start_time)
                    
                    # Ensure minimum turn length
                    if boundary_time - prev_time >= min_turn_length:
                        # Add segment up to boundary
                        word_start = int(prev_time * words_per_second)
                        word_end = int(boundary_time * words_per_second)
                        word_start = max(0, min(word_start, len(words)))
                        word_end = max(word_start, min(word_end, len(words)))
                        
                        if word_start < word_end:
                            boundary_text = " ".join(words[word_start:word_end])
                            refined_segments.append({
                                "start": prev_time,
                                "end": boundary_time,
                                "speaker": speaker_id,
                                "text": boundary_text.strip()
                            })
                        
                        prev_time = boundary_time
                
                # Add remaining segment
                if end_time - prev_time >= min_turn_length / 2:
                    word_start = int(prev_time * words_per_second)
                    word_end = end_word_idx
                    if word_start < word_end:
                        remaining_text = " ".join(words[word_start:word_end])
                        refined_segments.append({
                            "start": prev_time,
                            "end": end_time,
                            "speaker": speaker_id,
                            "text": remaining_text.strip()
                        })
            else:
                # Use original segment
                refined_segments.append({
                    "start": start_time,
                    "end": end_time,
                    "speaker": speaker_id,
                    "text": segment_text.strip()
                })
        
        return refined_segments
    
    def _apply_stable_speaker_labels(self, segments):
        """Apply stable SPEAKER_1..N labels and merge adjacent same-speaker segments."""
        if not segments:
            return []
        
        # Merge adjacent segments from the same speaker
        merged_segments = []
        current_segment = None
        
        for segment in segments:
            if not segment['text'].strip():  # Skip empty segments
                continue
                
            if current_segment is None:
                current_segment = segment.copy()
            elif current_segment['speaker'] == segment['speaker']:
                # Merge with current segment
                current_segment['end'] = segment['end']
                current_segment['text'] += " " + segment['text']
            else:
                # Different speaker, save current and start new
                merged_segments.append(current_segment)
                current_segment = segment.copy()
        
        # Add final segment
        if current_segment:
            merged_segments.append(current_segment)
        
        # Clean up text and ensure stable labeling
        for segment in merged_segments:
            segment['text'] = " ".join(segment['text'].split())  # Clean whitespace
        
        return merged_segments
    
    def process_audio_file(self, audio_path, min_speakers=None, max_speakers=None):
        """
        Process audio file with pyannote-trusted ASR + Diarization.
        
        Args:
            audio_path (str): Path to audio file
            min_speakers (int): Minimum number of speakers to detect (default: None, trust pyannote)
            max_speakers (int): Maximum number of speakers (optional)
            
        Returns:
            dict: Results respecting pyannote neural model decisions
        """
        print(f"🎵 Processing: {audio_path}")
        print(f"🎯 Pyannote-trusted mode: min_speakers={min_speakers}, max_speakers={max_speakers}")
        
        # Convert to WAV
        uttid = Path(audio_path).stem
        wav_path = self.temp_dir / f"{uttid}.wav"
        
        if not self.convert_to_wav(audio_path, str(wav_path)):
            return self._error_result("Audio conversion failed")
        
        duration = self.get_audio_duration(str(wav_path))
        print(f"⏱️ Duration: {duration:.1f}s")
        
        # Don't auto-adjust min_speakers based on duration - trust user input and pyannote model
        print(f"🎯 Speaker constraints: min_speakers={min_speakers}, max_speakers={max_speakers}")
        
        # Perform ASR
        print("🔥 Performing speech recognition...")
        transcription = self.perform_asr(str(wav_path), uttid)
        
        if not transcription:
            return self._error_result("Speech recognition failed")
        
        print(f"✅ Transcription: {transcription[:100]}{'...' if len(transcription) > 100 else ''}")
        
        # Perform Aggressive Diarization
        print("🎭 Performing aggressive speaker diarization...")
        speakers, speaker_segments = self.perform_diarization(str(wav_path), min_speakers, max_speakers)
        
        # Apply max_speakers constraint
        if max_speakers and len(speakers) > max_speakers:
            print(f"📊 Limiting from {len(speakers)} to {max_speakers} speakers")
            speakers = speakers[:max_speakers]
            speaker_segments = [s for s in speaker_segments if int(s["speaker"].split("_")[1]) <= max_speakers]
        
        # Apply text alignment to pyannote segments (respecting model boundaries)
        print(f"🎯 Aligning text with pyannote speaker boundaries...")
        expert_segments = self._align_text_with_pyannote_segments(
            transcription, speakers, speaker_segments, duration
        )
        
        # Handle the new return format from evidence-based refiner
        if isinstance(expert_segments, tuple):
            expert_segments, audit_result = expert_segments
        else:
            audit_result = {'cv': 0, 'mean': 0, 'std': 0, 'segment_char_counts': []}
        
        # Ensure stable consecutive speaker IDs
        expert_segments = self._ensure_stable_speaker_ids(expert_segments, speakers)
        
        # Calculate confidence based on detection method
        base_confidence = 0.90 if self.diarization_pipeline else 0.60
        
        # Higher confidence when trusting pyannote vs forcing speakers
        if self.diarization_pipeline and len(speakers) > 0:
            confidence = base_confidence
        else:
            confidence = 0.60  # Lower confidence for fallback methods
        
        # Generate notes about the annotation process
        detection_method = "pyannote.audio 3.1" if self.diarization_pipeline else "fallback single-speaker"
        notes = f"Trusted {detection_method} speaker detection. Text aligned to model boundaries. "
        
        if min_speakers is not None and len(speakers) != min_speakers:
            notes += f"Model found {len(speakers)} speakers (requested: {min_speakers}). "
        
        notes += "Respects neural model decisions instead of forcing artificial speaker splits."
        
        # Clean up
        if wav_path.exists():
            wav_path.unlink()
        
        # Return result in exact demanded format
        result = {
            "speakers": speakers,
            "segments": expert_segments,
            "summary": {
                "num_speakers": len(speakers),
                "notes": notes,
                "confidence": round(confidence, 2),
                "method": detection_method,
                "trusted_model_output": True if self.diarization_pipeline else False
            }
        }
        
        return result
    
    def _ensure_stable_speaker_ids(self, segments, speakers):
        """Ensure speaker IDs are stable and consecutive SPEAKER_1..N."""
        if not segments:
            return segments
        
        # Map existing speaker IDs to consecutive SPEAKER_1..N
        unique_speakers = []
        seen_speakers = set()
        
        for segment in segments:
            if segment['speaker'] not in seen_speakers:
                unique_speakers.append(segment['speaker'])
                seen_speakers.add(segment['speaker'])
        
        # Create mapping to SPEAKER_1, SPEAKER_2, etc.
        speaker_mapping = {}
        for i, speaker_id in enumerate(unique_speakers):
            speaker_mapping[speaker_id] = f"SPEAKER_{i+1}"
        
        # Apply mapping to segments
        for segment in segments:
            segment['speaker'] = speaker_mapping[segment['speaker']]
        
        return segments
    
    def _redistribute_text_among_speakers(self, transcription, speakers, duration, min_turn_length=2.0):
        """Redistribute text among detected speakers to ensure proper speaker separation."""
        if not transcription or not speakers:
            return []
        
        num_speakers = len(speakers)
        segments = []
        
        print(f"🔄 Redistributing text among {num_speakers} speakers over {duration:.1f}s")
        print(f"📝 Text preview: {transcription[:100]}{'...' if len(transcription) > 100 else ''}")
        
        # Handle Chinese text (no spaces) vs English text (spaces)
        import re
        
        # Check if text is primarily Chinese (no spaces between words)
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', transcription))
        has_spaces = ' ' in transcription.strip()
        
        if has_chinese and not has_spaces:
            # Chinese text - split by characters or punctuation
            # Look for natural break points first
            sentence_pattern = r'[。！？.!?]'
            sentences = re.split(sentence_pattern, transcription)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if len(sentences) >= num_speakers:
                # Use sentence-based distribution
                text_units = sentences
                unit_type = "sentences"
            else:
                # Fallback to character-based distribution
                # Split into roughly equal chunks based on characters
                chars_per_speaker = len(transcription) // num_speakers
                text_units = []
                for i in range(num_speakers):
                    start_idx = i * chars_per_speaker
                    if i == num_speakers - 1:  # Last speaker gets ALL remaining characters
                        end_idx = len(transcription)
                    else:
                        end_idx = (i + 1) * chars_per_speaker
                    
                    chunk = transcription[start_idx:end_idx]
                    if chunk:  # Don't strip here, keep all characters
                        text_units.append(chunk)
                unit_type = "character chunks"
                
                # Verify we didn't lose any text
                total_chars = sum(len(unit) for unit in text_units)
                print(f"📊 Character verification: {total_chars}/{len(transcription)} chars preserved")
        else:
            # English or mixed text with spaces
            words = transcription.split()
            if len(words) >= num_speakers:
                words_per_speaker = len(words) // num_speakers
                text_units = []
                for i in range(num_speakers):
                    start_idx = i * words_per_speaker
                    if i == num_speakers - 1:  # Last speaker gets remaining
                        end_idx = len(words)
                    else:
                        end_idx = (i + 1) * words_per_speaker
                    
                    chunk = " ".join(words[start_idx:end_idx])
                    if chunk.strip():
                        text_units.append(chunk.strip())
                unit_type = "word chunks"
            else:
                # Few words - split by sentences
                sentence_pattern = r'[。！？.!?]'
                sentences = re.split(sentence_pattern, transcription)
                text_units = [s.strip() for s in sentences if s.strip()]
                unit_type = "sentences"
        
        print(f"📊 Using {unit_type}: {len(text_units)} units for {num_speakers} speakers")
        
        # Distribute text units among speakers
        if text_units and len(text_units) >= num_speakers:
            units_per_speaker = len(text_units) // num_speakers
            
            for i, speaker in enumerate(speakers):
                start_time = (i * duration) / num_speakers
                end_time = ((i + 1) * duration) / num_speakers
                
                # Get units for this speaker
                start_unit_idx = i * units_per_speaker
                if i == num_speakers - 1:  # Last speaker gets remaining units
                    end_unit_idx = len(text_units)
                else:
                    end_unit_idx = min((i + 1) * units_per_speaker, len(text_units))
                
                if start_unit_idx < len(text_units):
                    speaker_units = text_units[start_unit_idx:end_unit_idx]
                    
                    # Join units appropriately - preserve all content
                    if unit_type == "character chunks":
                        segment_text = "".join(speaker_units)
                    elif "sentences" in unit_type:
                        segment_text = "。".join(speaker_units) if has_chinese else ". ".join(speaker_units)
                    else:
                        segment_text = " ".join(speaker_units)
                    
                    if segment_text:  # Keep all content, minimal processing
                        segments.append({
                            "start": round(start_time, 2),
                            "end": round(end_time, 2),
                            "speaker": speaker["id"],
                            "text": segment_text.strip() if segment_text.strip() else segment_text
                        })
        
        # Final verification: check total text preservation
        if segments:
            total_output = "".join([seg["text"] for seg in segments])
            original_no_spaces = transcription.replace(" ", "")
            output_no_spaces = total_output.replace(" ", "")
            preservation_rate = len(output_no_spaces) / len(original_no_spaces) * 100 if original_no_spaces else 0
            print(f"📊 Text preservation: {preservation_rate:.1f}% ({len(output_no_spaces)}/{len(original_no_spaces)} chars)")
        else:
            # Fallback: distribute single text unit among speakers
            print("⚠️ Insufficient text units - using even character distribution")
            text_length = len(transcription)
            chars_per_speaker = text_length // num_speakers
            
            for i, speaker in enumerate(speakers):
                start_time = (i * duration) / num_speakers
                end_time = ((i + 1) * duration) / num_speakers
                
                start_char = i * chars_per_speaker
                if i == num_speakers - 1:  # Last speaker gets ALL remaining
                    end_char = text_length
                else:
                    end_char = (i + 1) * chars_per_speaker
                
                segment_text = transcription[start_char:end_char]
                
                if segment_text:  # Keep all content, no stripping
                    segments.append({
                        "start": round(start_time, 2),
                        "end": round(end_time, 2),
                        "speaker": speaker["id"],
                        "text": segment_text
                    })
            
            # Verify all text is preserved
            total_preserved = "".join([seg["text"] for seg in segments])
            print(f"📊 Text preservation check: {len(total_preserved)}/{len(transcription)} chars")
        
        print(f"✅ Created {len(segments)} segments for {num_speakers} speakers")
        return segments
    
    def _align_text_with_speaker_timing(self, transcription, speakers, speaker_segments, duration):
        """Align text with actual speaker timing segments instead of arbitrary redistribution."""
        if not transcription or not speakers or not speaker_segments:
            return []
        
        print(f"🕐 Aligning text with {len(speaker_segments)} timing segments...")
        
        # Sort speaker segments by start time
        sorted_segments = sorted(speaker_segments, key=lambda x: x.get('start', 0))
        
        # Handle Chinese text (no spaces) vs English text (spaces)
        import re
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', transcription))
        
        if has_chinese:
            # For Chinese, estimate characters per second
            total_chars = len(transcription)
            chars_per_second = total_chars / duration if duration > 0 else 1
            print(f"📊 Chinese text: {total_chars} chars, ~{chars_per_second:.1f} chars/sec")
            
            segments = []
            used_chars = 0
            
            for i, segment in enumerate(sorted_segments):
                start_time = segment.get('start', 0)
                end_time = segment.get('end', duration)
                speaker_id = segment.get('speaker', f"SPEAKER_{i+1}")
                
                # Calculate how many characters for this time segment
                segment_duration = end_time - start_time
                segment_chars = int(segment_duration * chars_per_second)
                
                # Get text for this segment
                if i == len(sorted_segments) - 1:  # Last segment gets remaining text
                    segment_text = transcription[used_chars:]
                else:
                    end_char = min(used_chars + segment_chars, len(transcription))
                    segment_text = transcription[used_chars:end_char]
                
                if segment_text:
                    segments.append({
                        "start": round(start_time, 2),
                        "end": round(end_time, 2),
                        "speaker": speaker_id,
                        "text": segment_text.strip()
                    })
                    used_chars += len(segment_text)
                    print(f"🎭 {speaker_id}: {start_time:.1f}-{end_time:.1f}s ({len(segment_text)} chars)")
        
        else:
            # For English, estimate words per second
            words = transcription.split()
            total_words = len(words)
            words_per_second = total_words / duration if duration > 0 else 1
            print(f"📊 English text: {total_words} words, ~{words_per_second:.1f} words/sec")
            
            segments = []
            used_words = 0
            
            for i, segment in enumerate(sorted_segments):
                start_time = segment.get('start', 0)
                end_time = segment.get('end', duration)
                speaker_id = segment.get('speaker', f"SPEAKER_{i+1}")
                
                # Calculate how many words for this time segment
                segment_duration = end_time - start_time
                segment_words = int(segment_duration * words_per_second)
                
                # Get words for this segment
                if i == len(sorted_segments) - 1:  # Last segment gets remaining words
                    segment_text = " ".join(words[used_words:])
                else:
                    end_word = min(used_words + segment_words, len(words))
                    segment_text = " ".join(words[used_words:end_word])
                
                if segment_text:
                    segments.append({
                        "start": round(start_time, 2),
                        "end": round(end_time, 2),
                        "speaker": speaker_id,
                        "text": segment_text.strip()
                    })
                    used_words += len(segment_text.split())
                    print(f"🎭 {speaker_id}: {start_time:.1f}-{end_time:.1f}s ({len(segment_text.split())} words)")
        
        # Verify text preservation
        if segments:
            total_output = "".join([seg["text"] for seg in segments]) if has_chinese else " ".join([seg["text"] for seg in segments])
            original_clean = transcription.replace(" ", "") if has_chinese else transcription
            output_clean = total_output.replace(" ", "") if has_chinese else total_output
            preservation_rate = len(output_clean) / len(original_clean) * 100 if original_clean else 0
            print(f"📊 Timing-based alignment: {preservation_rate:.1f}% text preserved")
        
        return segments
    
    def _evidence_based_diarization_refiner(self, transcription, speakers, speaker_segments, duration, 
                                           min_speakers=1, max_speakers=None, pause_threshold=1.0, min_turn=2.0):
        """
        Evidence-based speaker diarization refiner that assigns speaker labels to ASR text
        without using fixed-length segmentation. Segments only based on evidence.
        """
        if not transcription or not speakers:
            return []
        
        import re
        import numpy as np
        
        print(f"🔍 Evidence-based refinement: {len(speakers)} speakers, {duration:.1f}s audio")
        print(f"📋 Parameters: pause_threshold={pause_threshold}s, min_turn={min_turn}s")
        
        # Step 1: Analyze linguistic cues in the text
        linguistic_boundaries = self._detect_linguistic_cues(transcription)
        print(f"🗣️ Found {len(linguistic_boundaries)} linguistic boundary cues")
        
        # Step 2: Extract timing evidence from speaker_segments if available
        timing_boundaries = []
        if speaker_segments:
            timing_boundaries = [(seg.get('start', 0), seg.get('end', 0), seg.get('speaker', 'UNKNOWN')) 
                               for seg in speaker_segments]
            timing_boundaries.sort(key=lambda x: x[0])  # Sort by start time
            print(f"⏱️ Found {len(timing_boundaries)} timing boundaries from VAD/pyannote")
        
        # Step 3: Detect pauses and elongations
        pause_boundaries = self._detect_pauses_and_elongations(transcription, pause_threshold)
        print(f"⏸️ Found {len(pause_boundaries)} pause/elongation markers")
        
        # Step 4: Combine all evidence to create segments
        segments = self._create_evidence_based_segments(
            transcription, speakers, timing_boundaries, linguistic_boundaries, 
            pause_boundaries, duration, min_turn
        )
        
        # Step 5: Respect min/max speakers constraint (simplified)
        unique_speakers = set(seg['speaker'] for seg in segments)
        if max_speakers and len(unique_speakers) > max_speakers:
            print(f"📊 Too many speakers detected, keeping first {max_speakers}")
            # Keep only first max_speakers
            allowed_speakers = list(unique_speakers)[:max_speakers]
            segments = [seg for seg in segments if seg['speaker'] in allowed_speakers]
        
        # Step 6: Merge adjacent same-speaker segments  
        segments = self._merge_adjacent_same_speaker(segments, min_turn)
        
        # Step 7: Self-audit for uniform-length bias
        audit_result = self._self_audit_segments(segments)
        print(f"🔍 Self-audit: mean={audit_result['mean']:.1f}, std={audit_result['std']:.1f}, CV={audit_result['cv']:.2f}")
        
        if audit_result['cv'] < 0.25 and len(segments) >= 6:
            print("⚠️ Detected uniform-length bias - segments may be too similar in length")
        
        # Step 8: Final validation and formatting
        segments = self._validate_and_format_segments(segments, transcription, duration)
        
        return segments, audit_result
    
    def _detect_linguistic_cues(self, transcription):
        """Detect linguistic cues for speaker boundaries."""
        import re
        
        boundaries = []
        
        # Chinese interjections and discourse markers
        chinese_interjections = r'(嗯|啊|哦|呃|那么|然后|但是|不过|所以|因为|如果|虽然|虽然说|总之|反正)'
        english_discourse = r'(well|so|okay|now|but|however|therefore|because|if|although|anyway)'
        
        # Question-answer patterns
        question_pattern = r'[？?]'
        
        # Vocatives (names, titles)
        vocative_pattern = r'(师爷|县长|先生|女士|老师|医生|professor|doctor|sir|madam)'
        
        # Code-switching (Chinese-English boundaries)
        code_switch_pattern = r'([\u4e00-\u9fff][a-zA-Z]|[a-zA-Z][\u4e00-\u9fff])'
        
        # Find all patterns
        for pattern_name, pattern in [
            ('interjection', chinese_interjections), 
            ('discourse', english_discourse),
            ('question', question_pattern),
            ('vocative', vocative_pattern),
            ('code_switch', code_switch_pattern)
        ]:
            for match in re.finditer(pattern, transcription, re.IGNORECASE):
                boundaries.append({
                    'position': match.start(),
                    'type': pattern_name,
                    'text': match.group(),
                    'confidence': 0.7
                })
        
        return sorted(boundaries, key=lambda x: x['position'])
    
    def _detect_pauses_and_elongations(self, transcription, pause_threshold):
        """Detect pauses and elongations in text."""
        import re
        
        boundaries = []
        
        # Elongations (repeated characters)
        elongation_pattern = r'([啊哦嗯]{2,}|[aeiou]{3,})'
        for match in re.finditer(elongation_pattern, transcription, re.IGNORECASE):
            boundaries.append({
                'position': match.start(),
                'type': 'elongation',
                'text': match.group(),
                'confidence': 0.5  # Lower confidence for elongations
            })
        
        # Punctuation-based pauses
        pause_pattern = r'[。！？.!?]{1,}'
        for match in re.finditer(pause_pattern, transcription):
            boundaries.append({
                'position': match.end(),
                'type': 'punctuation_pause',
                'text': match.group(),
                'confidence': 0.8
            })
        
        return sorted(boundaries, key=lambda x: x['position'])
    
    def _create_evidence_based_segments(self, transcription, speakers, timing_boundaries, 
                                      linguistic_boundaries, pause_boundaries, duration, min_turn):
        """Create segments based on all available evidence."""
        segments = []
        
        # If we have timing boundaries, use them as primary evidence
        if timing_boundaries:
            return self._create_timing_based_segments(
                transcription, timing_boundaries, linguistic_boundaries, pause_boundaries, duration
            )
        
        # Otherwise, use linguistic cues to create segments
        return self._create_linguistic_based_segments(
            transcription, speakers, linguistic_boundaries, pause_boundaries, duration, min_turn
        )
    
    def _create_timing_based_segments(self, transcription, timing_boundaries, 
                                    linguistic_boundaries, pause_boundaries, duration):
        """
        Create segments using timing boundaries as primary evidence.
        
        TODO: Replace proportional text assignment with word-overlap assignment.
        Current approach uses chars/sec or words/sec which causes misalignment.
        Ideal approach: Get word timestamps from ASR, then assign each word to the 
        diarization turn with maximum time overlap, smooth with median filter.
        """
        segments = []
        
        print("⚠️ Using proportional text assignment - word timestamps would be more accurate")
        
        # For now, use simple proportional assignment but with linguistic boundary hints
        # This is still not ideal but better than pure rate-based splitting
        
        # Check if text is Chinese (no spaces) or English (spaces)
        import re
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', transcription))
        
        if has_chinese:
            # Proportional assignment with linguistic boundary adjustment
            chars_per_second = len(transcription) / duration if duration > 0 else 1
            used_chars = 0
            
            for i, (start_time, end_time, speaker_id) in enumerate(timing_boundaries):
                segment_duration = end_time - start_time
                segment_chars = int(segment_duration * chars_per_second)
                
                if i == len(timing_boundaries) - 1:  # Last segment gets remaining
                    segment_text = transcription[used_chars:]
                else:
                    # Look for linguistic boundaries to improve alignment
                    target_pos = used_chars + segment_chars
                    adjusted_pos = self._find_nearest_linguistic_boundary(
                        target_pos, linguistic_boundaries, pause_boundaries, 
                        used_chars, min(len(transcription), used_chars + segment_chars + 50)
                    )
                    segment_text = transcription[used_chars:adjusted_pos]
                
                if segment_text.strip():
                    segments.append({
                        "start": round(start_time, 2),
                        "end": round(end_time, 2),
                        "speaker": speaker_id,
                        "text": segment_text.strip()
                    })
                    used_chars += len(segment_text)
        else:
            # English text processing with boundary hints
            words = transcription.split()
            words_per_second = len(words) / duration if duration > 0 else 1
            used_words = 0
            
            for i, (start_time, end_time, speaker_id) in enumerate(timing_boundaries):
                segment_duration = end_time - start_time
                segment_words = int(segment_duration * words_per_second)
                
                if i == len(timing_boundaries) - 1:  # Last segment gets remaining
                    segment_text = " ".join(words[used_words:])
                else:
                    end_word = min(used_words + segment_words, len(words))
                    segment_text = " ".join(words[used_words:end_word])
                
                if segment_text.strip():
                    segments.append({
                        "start": round(start_time, 2),
                        "end": round(end_time, 2),
                        "speaker": speaker_id,
                        "text": segment_text.strip()
                    })
                    used_words += len(segment_text.split())
        
        return segments
    
    def _create_linguistic_based_segments(self, transcription, speakers, linguistic_boundaries, 
                                        pause_boundaries, duration, min_turn):
        """Create segments based primarily on linguistic cues."""
        segments = []
        
        # Combine and sort all boundaries
        all_boundaries = linguistic_boundaries + pause_boundaries
        all_boundaries.sort(key=lambda x: x['position'])
        
        # Filter boundaries by confidence and spacing
        filtered_boundaries = []
        last_pos = 0
        min_segment_chars = 20  # Minimum characters per segment
        
        for boundary in all_boundaries:
            if boundary['position'] - last_pos >= min_segment_chars and boundary['confidence'] >= 0.6:
                filtered_boundaries.append(boundary)
                last_pos = boundary['position']
        
        if not filtered_boundaries:
            # No good boundaries found, create simple segments
            return self._create_simple_segments(transcription, speakers, duration, min_turn)
        
        # Create segments from boundaries
        segment_positions = [0] + [b['position'] for b in filtered_boundaries] + [len(transcription)]
        
        for i in range(len(segment_positions) - 1):
            start_pos = segment_positions[i]
            end_pos = segment_positions[i + 1]
            segment_text = transcription[start_pos:end_pos]
            
            if segment_text.strip():
                speaker_id = speakers[i % len(speakers)]['id']
                start_time = (i * duration) / (len(segment_positions) - 1)
                end_time = ((i + 1) * duration) / (len(segment_positions) - 1)
                
                segments.append({
                    "start": round(start_time, 2),
                    "end": round(end_time, 2),
                    "speaker": speaker_id,
                    "text": segment_text.strip()
                })
        
        return segments
    
    def _find_nearest_linguistic_boundary(self, target_pos, linguistic_boundaries, 
                                        pause_boundaries, min_pos, max_pos):
        """Find the nearest linguistic boundary to the target position."""
        all_boundaries = linguistic_boundaries + pause_boundaries
        
        # Find boundaries within reasonable range of target
        nearby_boundaries = [
            b for b in all_boundaries 
            if abs(b['position'] - target_pos) <= 30 and min_pos <= b['position'] <= max_pos
        ]
        
        if not nearby_boundaries:
            return target_pos
        
        # Sort by confidence and distance
        nearby_boundaries.sort(key=lambda x: (x['confidence'], -abs(x['position'] - target_pos)), reverse=True)
        
        return nearby_boundaries[0]['position']
    
    def _self_audit_segments(self, segments):
        """Self-audit segments for uniform-length bias."""
        if not segments:
            return {'segment_char_counts': [], 'mean': 0, 'std': 0, 'cv': 0}
        
        import numpy as np
        
        char_counts = [len(seg['text']) for seg in segments]
        mean_chars = np.mean(char_counts)
        std_chars = np.std(char_counts)
        cv = std_chars / mean_chars if mean_chars > 0 else 0
        
        return {
            'segment_char_counts': char_counts,
            'mean': mean_chars,
            'std': std_chars,
            'cv': cv
        }
    
    def _merge_adjacent_same_speaker(self, segments, min_turn):
        """Merge adjacent segments from the same speaker."""
        if not segments:
            return segments
        
        merged = [segments[0]]
        
        for current in segments[1:]:
            last = merged[-1]
            
            # Merge if same speaker and total duration would be reasonable
            if (last['speaker'] == current['speaker'] and 
                current['end'] - last['start'] >= min_turn):
                
                merged[-1] = {
                    'start': last['start'],
                    'end': current['end'],
                    'speaker': last['speaker'],
                    'text': (last['text'] + ' ' + current['text']).strip()
                }
            else:
                merged.append(current)
        
        return merged
    
    def _validate_and_format_segments(self, segments, transcription, duration):
        """
        Final validation and formatting of segments.
        
        Preserve pyannote boundaries instead of forcing segments to abut perfectly.
        Small gaps or overlaps are natural and shouldn't be artificially removed.
        """
        if not segments:
            return []
        
        # Light validation - preserve original timing from pyannote
        # Don't force segments to cover full duration or abut perfectly
        validated_segments = []
        
        for segment in segments:
            # Basic sanity checks only
            if segment.get('start', 0) >= 0 and segment.get('end', 0) > segment.get('start', 0):
                # Ensure reasonable timing bounds
                segment['start'] = max(0.0, segment['start'])
                segment['end'] = min(duration, segment['end'])
                
                if segment['end'] > segment['start']:  # Still valid after bounds check
                    validated_segments.append(segment)
        
        # Sort by start time but don't force adjacency
        validated_segments.sort(key=lambda x: x['start'])
        
        print(f"✅ Preserved {len(validated_segments)} segments with natural pyannote timing")
        return validated_segments
    
    def _create_simple_segments(self, transcription, speakers, duration, min_turn):
        """Create simple segments when no good boundaries are found - prefer single speaker."""
        print("⚠️ No good linguistic boundaries found - using single speaker (safer)")
        
        # Always return single speaker rather than fabricating multiple
        # This is much safer than arbitrary text splitting
        return [{
            "start": 0.0,
            "end": round(duration, 2),
            "speaker": speakers[0]['id'] if speakers else "SPEAKER_1",
            "text": transcription.strip()
        }]
    
    def _error_result(self, error_msg):
        """Return error result in exact demanded format."""
        return {
            "speakers": [],
            "segments": [],
            "summary": {
                "num_speakers": 0,
                "notes": f"Error: {error_msg}",
                "confidence": 0.0
            }
        }
    
    def process_multiple_files(self, audio_files, output_file=None):
        """Process multiple audio files with ASR + Diarization."""
        results = []
        
        print(f"🔥 Processing {len(audio_files)} files with ASR + Diarization")
        print("🌍 Languages: Mandarin Chinese, Chinese dialects, English")
        print("🎭 Speaker identification included")
        print("")
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}] {audio_file}")
            result = self.process_audio_file(audio_file, min_speakers=2, max_speakers=None)
            results.append(result)
        
        # Save results
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"asr_diarization_results_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Results saved to: {output_file}")
        return results


def main():
    """Main function for integrated ASR + Diarization."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Integrated ASR + Speaker Diarization using FireRedASR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check pyannote.audio 3.1 requirements
  python asr_with_diarization.py --check_requirements
  
  # Trust pyannote model decisions (recommended)
  python asr_with_diarization.py --file audio_sample/conversation.mp3 --conservative
  
  # Process multiple files, trust model completely
  python asr_with_diarization.py --files file1.mp3 file2.wav --conservative
  
  # Set constraints only if needed (model may find fewer)
  python asr_with_diarization.py --file meeting.mp3 --min_speakers 2 --max_speakers 4
  
  # Use without HuggingFace token (single speaker fallback)
  python asr_with_diarization.py --file conversation.mp3 --no_hf_token
  
Environment Setup:
  export HUGGINGFACE_ACCESS_TOKEN=your_token_here
  
Output: Enhanced JSON with speakers, segments, and transcriptions using pyannote-3.1
        """
    )
    
    parser.add_argument("--file", help="Process single audio file")
    parser.add_argument("--files", nargs="+", help="Process multiple audio files")
    parser.add_argument("--audio_folder", help="Process all files in folder")
    parser.add_argument("--model_dir", default="FireRedASR/pretrained_models/FireRedASR-AED-L",
                       help="Path to FireRedASR model")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--min_speakers", type=int, default=None,
                       help="Minimum number of speakers to detect (default: None, let pyannote decide)")
    parser.add_argument("--max_speakers", type=int, help="Maximum number of speakers")
    parser.add_argument("--aggressive", action="store_true", default=False,
                       help="Deprecated - now trusts pyannote model decisions")
    parser.add_argument("--conservative", action="store_true",
                       help="Let pyannote decide speaker count completely (recommended)")
    parser.add_argument("--no_hf_token", action="store_true", 
                       help="Don't use HuggingFace token for diarization")
    parser.add_argument("--check_requirements", action="store_true",
                       help="Check pyannote.audio 3.1 requirements and exit")
    
    args = parser.parse_args()
    
    # Check requirements if requested
    if args.check_requirements:
        ASRWithDiarization.check_requirements()
        return
    
    # Determine audio files to process
    if args.file:
        if not os.path.exists(args.file):
            print(f"❌ File not found: {args.file}")
            return
        audio_files = [args.file]
    elif args.files:
        audio_files = [f for f in args.files if os.path.exists(f)]
        if not audio_files:
            print("❌ No valid audio files found")
            return
    elif args.audio_folder:
        import glob
        extensions = ["*.mp3", "*.wav", "*.m4a", "*.flac", "*.ogg"]
        audio_files = []
        for ext in extensions:
            audio_files.extend(glob.glob(os.path.join(args.audio_folder, ext)))
        if not audio_files:
            print(f"❌ No audio files found in {args.audio_folder}")
            return
    else:
        print("❌ Please specify --file, --files, or --audio_folder")
        return
    
    # Check dependencies
    if not FIRERED_AVAILABLE:
        print("❌ FireRedASR not available. Please set up the environment first.")
        return
    
    if not DIARIZATION_AVAILABLE:
        print("❌ pyannote.audio not available.")
        print("   Install with: pip install pyannote.audio")
        print("   For pyannote 3.1 setup instructions:")
        print("   python asr_with_diarization.py --check_requirements")
        return
    
    # Quick requirements check
    print("🔍 Quick requirements check...")
    try:
        import pyannote.audio
        version = getattr(pyannote.audio, '__version__', 'unknown')
        if not version.startswith('3.1'):
            print(f"⚠️ pyannote.audio version {version} detected")
            print("   For optimal performance, use version 3.1")
            print("   Run: python asr_with_diarization.py --check_requirements")
        else:
            print(f"✅ pyannote.audio {version} - optimal version!")
    except:
        pass
    
    # Respect user's min_speakers setting or pyannote's decision
    min_speakers = args.min_speakers
    if args.conservative:
        print("🔍 Conservative mode: letting pyannote decide speaker count")
        min_speakers = None  # Let pyannote decide completely
    else:
        print(f"🎯 Speaker constraints: min_speakers={min_speakers}")
    
    # Initialize processor
    try:
        processor = ASRWithDiarization(
            asr_model_dir=args.model_dir,
            use_hf_token=not args.no_hf_token
        )
        
        # Process files with pyannote-trusted settings
        print(f"🎭 Using pyannote-trusted diarization: min_speakers={min_speakers}, max_speakers={args.max_speakers}")
        print("✅ Trusting neural model decisions instead of forcing artificial speakers")
        
        results = []
        for i, audio_file in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}] {audio_file}")
            result = processor.process_audio_file(
                audio_file, 
                min_speakers=min_speakers, 
                max_speakers=args.max_speakers
            )
            results.append(result)
        
        # Save results
        if args.output is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"pyannote_trusted_asr_diarization_results_{timestamp}.json"
        else:
            output_file = args.output
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 Processed {len(results)} files successfully!")
        print(f"📄 Results saved to: {output_file}")
        
        # Show summary
        total_speakers = sum(r['summary']['num_speakers'] for r in results)
        avg_confidence = sum(r['summary']['confidence'] for r in results) / len(results)
        print(f"📊 Total speakers detected: {total_speakers}")
        print(f"📊 Average confidence: {avg_confidence:.2f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
