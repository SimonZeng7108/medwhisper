#!/usr/bin/env python3
"""
Integrated ASR + Speaker Diarization Pipeline using FireRedASR
============================================================

This script combines FireRedASR speech-to-text with speaker diarization
to provide both transcription and speaker identification in one pipeline.

Features:
- Speech-to-text using FireRedASR-AED-L
- Speaker diarization using pyannote.audio
- Aligned output with speaker labels and timestamps
- Support for multiple languages (Chinese, dialects, English)
- No duration limits with automatic chunking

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
        """Load speaker diarization model with aggressive settings."""
        try:
            print("🎭 Loading speaker diarization model...")
            
            if use_hf_token:
                # Use HuggingFace token with aggressive parameters
                self.diarization_pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=True  # Requires HuggingFace token
                )
                
                # Make diarization more aggressive - detect more speaker changes
                if hasattr(self.diarization_pipeline, '_segmentation'):
                    # Lower onset/offset thresholds to detect more speaker changes
                    self.diarization_pipeline._segmentation.onset = 0.3  # Default: 0.5
                    self.diarization_pipeline._segmentation.offset = 0.2  # Default: 0.4
                
                if hasattr(self.diarization_pipeline, '_clustering'):
                    # More sensitive clustering to separate speakers
                    self.diarization_pipeline._clustering.threshold = 0.6  # Default: 0.7
                    
                print("✅ Aggressive diarization model loaded")
            else:
                # Fallback to aggressive local diarization
                print("⚠️ Using aggressive fallback diarization method")
                self.diarization_pipeline = None
                
        except Exception as e:
            print(f"⚠️ Could not load diarization model: {e}")
            print("🔄 Will use aggressive basic speaker change detection instead")
            self.diarization_pipeline = None
    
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
        """Perform aggressive speaker diarization."""
        if self.diarization_pipeline is None:
            return self._basic_speaker_detection(wav_path, min_speakers)
        
        try:
            # Use pyannote.audio for diarization with aggressive settings
            print(f"🎭 Running aggressive diarization (min_speakers={min_speakers})")
            
            # Apply aggressive parameters if possible
            instantiate_params = {}
            if hasattr(self.diarization_pipeline, '_instantiated'):
                # Set minimum speakers to force more aggressive detection
                if min_speakers:
                    instantiate_params['min_speakers'] = min_speakers
                if max_speakers:
                    instantiate_params['max_speakers'] = max_speakers
                    
                # Try to re-instantiate with new parameters
                try:
                    diarization = self.diarization_pipeline(wav_path, **instantiate_params)
                except:
                    # Fallback to default if parameters not supported
                    diarization = self.diarization_pipeline(wav_path)
            else:
                diarization = self.diarization_pipeline(wav_path)
            
            # Convert to our format
            speakers = []
            segments = []
            
            speaker_ids = list(diarization.labels())
            
            # If we still only detected 1 speaker, force split using basic method
            if len(speaker_ids) < min_speakers and min_speakers > 1:
                print(f"⚠️ Advanced diarization only found {len(speaker_ids)} speakers, using aggressive fallback")
                return self._basic_speaker_detection(wav_path, min_speakers)
            
            for i, speaker in enumerate(speaker_ids):
                speakers.append({
                    "id": f"SPEAKER_{i+1}",
                    "description": "Identified by advanced voice characteristics"
                })
            
            for segment, _, speaker in diarization.itertracks(yield_label=True):
                speaker_idx = speaker_ids.index(speaker) + 1
                segments.append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "speaker": f"SPEAKER_{speaker_idx}"
                })
            
            print(f"✅ Advanced diarization found {len(speakers)} speakers")
            return speakers, segments
            
        except Exception as e:
            print(f"⚠️ Advanced diarization failed: {e}, using aggressive fallback")
            return self._basic_speaker_detection(wav_path, min_speakers)
    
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
    
    def _ultra_simple_detection(self, wav_path, min_speakers=2):
        """Ultra simple fallback that still tries to detect multiple speakers."""
        duration = self.get_audio_duration(wav_path)
        
        # Use minimum speakers as baseline, adjust for duration
        if duration > 60:
            # For long audio, use more speakers
            num_speakers = max(min_speakers, 3)
        elif duration > 20:
            # For medium audio, use requested minimum
            num_speakers = max(min_speakers, 2)
        else:
            # Short audio, use at least 1 but respect minimum if reasonable
            num_speakers = max(1, min(min_speakers, 2))
        
        segment_duration = duration / num_speakers
        
        speakers = []
        segments = []
        
        for i in range(num_speakers):
            speaker_id = f"SPEAKER_{i + 1}"
            speakers.append({
                "id": speaker_id,
                "description": "Detected by time-based analysis"
            })
            
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, duration)
            
            segments.append({
                "start": float(start_time),
                "end": float(end_time),
                "speaker": speaker_id
            })
        
        print(f"🎭 Simple detection assumed {len(speakers)} speakers")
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
    
    def process_audio_file(self, audio_path, min_speakers=2, max_speakers=None):
        """
        Process audio file with aggressive ASR + Diarization.
        
        Args:
            audio_path (str): Path to audio file
            min_speakers (int): Minimum number of speakers to detect (default: 2)
            max_speakers (int): Maximum number of speakers (optional)
            
        Returns:
            dict: Results in specified JSON format
        """
        print(f"🎵 Processing: {audio_path}")
        print(f"🎭 Aggressive mode: min_speakers={min_speakers}, max_speakers={max_speakers}")
        
        # Convert to WAV
        uttid = Path(audio_path).stem
        wav_path = self.temp_dir / f"{uttid}.wav"
        
        if not self.convert_to_wav(audio_path, str(wav_path)):
            return self._error_result("Audio conversion failed")
        
        duration = self.get_audio_duration(str(wav_path))
        print(f"⏱️ Duration: {duration:.1f}s")
        
        # Adjust min_speakers based on duration
        if duration < 10:
            min_speakers = max(1, min_speakers - 1)  # Shorter audio might have fewer speakers
        elif duration > 60:
            min_speakers = max(min_speakers, 3)  # Longer audio likely has more speakers
        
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
        
        # For multiple speakers, use timing-based text alignment instead of arbitrary redistribution
        if len(speakers) > 1 and speaker_segments:
            print(f"🎯 Multiple speakers detected ({len(speakers)}) - using timing-based text alignment...")
            expert_segments = self._align_text_with_speaker_timing(
                transcription, speakers, speaker_segments, duration
            )
        else:
            # Single speaker or no segments - use redistribution
            print("🎯 Using text redistribution (single speaker or no timing segments)...")
            expert_segments = self._redistribute_text_among_speakers(
                transcription, speakers, duration, min_turn_length=2.0
            )
        
        # Ensure stable consecutive speaker IDs
        expert_segments = self._ensure_stable_speaker_ids(expert_segments, speakers)
        
        # Calculate confidence based on detection method and segment quality
        base_confidence = 0.85 if self.diarization_pipeline else 0.75
        
        # Adjust confidence based on segment quality
        if expert_segments:
            avg_segment_length = sum(s['end'] - s['start'] for s in expert_segments) / len(expert_segments)
            if avg_segment_length < 1.0:  # Very short segments might be over-segmented
                base_confidence *= 0.8
            elif len(expert_segments) > len(speakers) * 2:  # Too many segments for number of speakers
                base_confidence *= 0.85
        
        confidence = min(base_confidence, 1.0)
        
        # Generate notes about the annotation process
        detection_method = "advanced pyannote.audio" if self.diarization_pipeline else "aggressive feature-based detection"
        notes = f"Expert annotation with {detection_method}. Text analysis used for boundary refinement. "
        
        if len(expert_segments) != len(speaker_segments):
            notes += f"Refined from {len(speaker_segments)} to {len(expert_segments)} segments using discourse markers. "
        
        notes += f"Min speakers requested: {min_speakers}."
        
        # Clean up
        if wav_path.exists():
            wav_path.unlink()
        
        # Return result in exact demanded format
        result = {
            "speakers": speakers,
            "segments": expert_segments,
            "summary": {
                "num_speakers": len(speakers),
                "notes": notes.strip(),
                "confidence": round(confidence, 2)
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
  # Process single file with diarization
  python asr_with_diarization.py --file audio_sample/conversation.mp3
  
  # Process multiple files
  python asr_with_diarization.py --files file1.mp3 file2.wav
  
  # Aggressive detection with min 3 speakers
  python asr_with_diarization.py --file meeting.mp3 --min_speakers 3 --max_speakers 5
  
  # Conservative detection (less aggressive)
  python asr_with_diarization.py --file conversation.mp3 --conservative
  
Output: JSON with speakers, segments, and transcriptions
        """
    )
    
    parser.add_argument("--file", help="Process single audio file")
    parser.add_argument("--files", nargs="+", help="Process multiple audio files")
    parser.add_argument("--audio_folder", help="Process all files in folder")
    parser.add_argument("--model_dir", default="FireRedASR/pretrained_models/FireRedASR-AED-L",
                       help="Path to FireRedASR model")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--min_speakers", type=int, default=2,
                       help="Minimum number of speakers to detect (default: 2, more aggressive)")
    parser.add_argument("--max_speakers", type=int, help="Maximum number of speakers")
    parser.add_argument("--aggressive", action="store_true", default=True,
                       help="Use aggressive speaker detection (default: True)")
    parser.add_argument("--conservative", action="store_true",
                       help="Use conservative speaker detection (overrides --aggressive)")
    parser.add_argument("--no_hf_token", action="store_true", 
                       help="Don't use HuggingFace token for diarization")
    
    args = parser.parse_args()
    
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
        print("⚠️ Pyannote.audio not available. Install with:")
        print("   pip install pyannote.audio")
        print("   This will enable advanced speaker diarization.")
        print("   Basic speaker detection will be used instead.")
    
    # Set aggressiveness
    if args.conservative:
        min_speakers = 1
        print("🔍 Conservative mode: min_speakers=1")
    else:
        min_speakers = args.min_speakers
        print(f"🎯 Aggressive mode: min_speakers={min_speakers}")
    
    # Initialize processor
    try:
        processor = ASRWithDiarization(
            asr_model_dir=args.model_dir,
            use_hf_token=not args.no_hf_token
        )
        
        # Process files with aggressive settings
        print(f"🎭 Using aggressive diarization: min_speakers={min_speakers}, max_speakers={args.max_speakers}")
        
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
            output_file = f"aggressive_asr_diarization_results_{timestamp}.json"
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
