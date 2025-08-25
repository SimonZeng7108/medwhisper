#!/usr/bin/env python3
"""
End-to-End Audio Processing Pipeline
===================================

This script combines ASR+Diarization with AI-powered conversation summarization
into a single comprehensive pipeline that outputs everything to one JSON file.

Pipeline:
Audio File → ASR + Diarization → Conversation Summarization → Unified JSON

Features:
- 🎯 FireRedASR speech recognition with speaker diarization
- 🤖 Qwen3-0.6B AI conversation summarization (with fallback models)
- 📄 Single comprehensive JSON output with all information
- 🔄 Batch processing support
- 🛡️ Error handling and graceful fallbacks
- 💭 Thinking vs non-thinking modes for summarization

Author: Generated for Medwhisper project
Date: 2025
"""

import os
import sys
import json
import glob
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

# Import our modules
try:
    from asr_with_diarization import ASRWithDiarization
    ASR_AVAILABLE = True
except ImportError:
    print("⚠️ ASR module not available")
    ASR_AVAILABLE = False

try:
    from conversation_summarizer import ConversationSummarizer
    SUMMARIZER_AVAILABLE = True
except ImportError:
    print("⚠️ Conversation summarizer not available")
    SUMMARIZER_AVAILABLE = False


class EndToEndPipeline:
    """Complete audio processing pipeline with ASR, diarization, and summarization."""
    
    def __init__(self, 
                 asr_model_dir="FireRedASR/pretrained_models/FireRedASR-AED-L",
                 summarizer_model="Qwen/Qwen3-0.6B",
                 enable_thinking=True,
                 use_hf_token=True,
                 fallback_summarizer=True):
        """
        Initialize the end-to-end pipeline.
        
        Args:
            asr_model_dir (str): Path to FireRedASR model
            summarizer_model (str): HuggingFace model name for summarization
            enable_thinking (bool): Enable thinking mode for complex conversations
            use_hf_token (bool): Use HuggingFace token for model access
            fallback_summarizer (bool): Use fallback model if main model fails
        """
        self.asr_model_dir = asr_model_dir
        self.summarizer_model = summarizer_model
        self.enable_thinking = enable_thinking
        self.use_hf_token = use_hf_token
        self.fallback_summarizer = fallback_summarizer
        
        # Initialize components
        self.asr_processor = None
        self.conversation_summarizer = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize ASR and summarization components."""
        print("🔥 Initializing End-to-End Pipeline")
        print("=" * 50)
        
        # Initialize ASR + Diarization
        if ASR_AVAILABLE:
            try:
                print("🎵 Loading ASR + Diarization...")
                self.asr_processor = ASRWithDiarization(
                    asr_model_dir=self.asr_model_dir,
                    use_hf_token=self.use_hf_token
                )
                print("✅ ASR + Diarization ready!")
            except Exception as e:
                print(f"❌ ASR initialization failed: {e}")
                self.asr_processor = None
        else:
            print("❌ ASR module not available")
        
        # Initialize Conversation Summarizer
        if SUMMARIZER_AVAILABLE:
            try:
                print(f"🤖 Loading conversation summarizer: {self.summarizer_model}")
                print(f"💭 Thinking mode: {'Enabled' if self.enable_thinking else 'Disabled'}")
                
                self.conversation_summarizer = ConversationSummarizer(
                    model_name=self.summarizer_model,
                    enable_thinking=self.enable_thinking
                )
                
                if self.conversation_summarizer.model is None and self.fallback_summarizer:
                    print("⚠️ Main model failed, trying fallback models...")
                    self._try_fallback_models()
                
                if self.conversation_summarizer.model is not None:
                    print("✅ Conversation summarizer ready!")
                else:
                    print("❌ Conversation summarizer failed to load")
                    
            except Exception as e:
                print(f"❌ Summarizer initialization failed: {e}")
                self.conversation_summarizer = None
        else:
            print("❌ Summarizer module not available")
        
        print("=" * 50)
    
    def _try_fallback_models(self):
        """Try fallback models if main model fails."""
        fallback_models = [
            "microsoft/DialoGPT-small",
            "distilgpt2",
            "gpt2"
        ]
        
        for model in fallback_models:
            try:
                print(f"🔄 Trying fallback: {model}")
                self.conversation_summarizer = ConversationSummarizer(
                    model_name=model,
                    enable_thinking=False  # Fallback models don't support thinking
                )
                
                if self.conversation_summarizer.model is not None:
                    print(f"✅ Fallback model {model} loaded!")
                    self.summarizer_model = model  # Update model name
                    self.enable_thinking = False   # Disable thinking for fallback
                    break
                    
            except Exception as e:
                print(f"❌ Fallback {model} failed: {e}")
                continue
    
    def process_audio_file(self, 
                          audio_path: str, 
                          min_speakers: Optional[int] = None,
                          max_speakers: Optional[int] = None,
                          output_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a single audio file through the complete pipeline.
        
        Args:
            audio_path (str): Path to audio file
            min_speakers (int): Minimum number of speakers
            max_speakers (int): Maximum number of speakers
            output_file (str): Output JSON file path
            
        Returns:
            dict: Complete pipeline results
        """
        print(f"🎯 Processing: {audio_path}")
        print("-" * 50)
        
        pipeline_start_time = datetime.now()
        
        # Step 1: ASR + Diarization
        print("📝 Step 1: Speech Recognition + Speaker Diarization")
        
        if not self.asr_processor:
            return self._error_result("ASR processor not available", audio_path)
        
        asr_result = self.asr_processor.process_audio_file(
            audio_path, 
            min_speakers=min_speakers, 
            max_speakers=max_speakers
        )
        
        if not asr_result.get('segments'):
            return self._error_result("ASR processing failed", audio_path)
        
        print(f"✅ ASR completed: {len(asr_result['segments'])} segments, {asr_result['summary']['num_speakers']} speakers")
        
        # Step 2: Conversation Summarization
        print("\n🤖 Step 2: AI Conversation Summarization")
        
        summary_result = None
        if self.conversation_summarizer and self.conversation_summarizer.model:
            try:
                # Extract conversation text
                conversation_text = self.conversation_summarizer.extract_conversation_text(asr_result)
                
                if conversation_text.strip():
                    print("💭 Generating AI summary...")
                    summary = self.conversation_summarizer.generate_summary(conversation_text)
                    
                    summary_result = {
                        "model_used": self.summarizer_model,
                        "thinking_mode": self.enable_thinking,
                        "conversation_length": len(conversation_text),
                        "summary": summary,
                        "generated_at": datetime.now().isoformat()
                    }
                    print(f"✅ Summary generated: {len(summary)} characters")
                else:
                    summary_result = {
                        "error": "No conversation text to summarize",
                        "model_used": self.summarizer_model
                    }
                    
            except Exception as e:
                print(f"⚠️ Summarization failed: {e}")
                summary_result = {
                    "error": f"Summarization failed: {str(e)}",
                    "model_used": self.summarizer_model
                }
        else:
            print("⚠️ Summarizer not available")
            summary_result = {
                "error": "Conversation summarizer not available",
                "model_used": "none"
            }
        
        # Step 3: Combine Results
        print("\n📦 Step 3: Combining Results")
        
        pipeline_end_time = datetime.now()
        processing_time = (pipeline_end_time - pipeline_start_time).total_seconds()
        
        # Create unified result
        unified_result = {
            "pipeline_info": {
                "version": "1.0",
                "processed_at": pipeline_end_time.isoformat(),
                "processing_time_seconds": round(processing_time, 2),
                "pipeline_stages": ["asr_diarization", "conversation_summarization"]
            },
            "source_audio": {
                "file_path": audio_path,
                "file_name": Path(audio_path).name,
                "file_size_mb": round(Path(audio_path).stat().st_size / (1024*1024), 2) if Path(audio_path).exists() else 0
            },
            "asr_diarization": asr_result,
            "conversation_summary": summary_result,
            "metadata": {
                "total_speakers": asr_result['summary']['num_speakers'],
                "total_segments": len(asr_result['segments']),
                "asr_confidence": asr_result['summary']['confidence'],
                "has_summary": summary_result.get('summary') is not None,
                "summary_model": self.summarizer_model,
                "thinking_mode_used": self.enable_thinking
            }
        }
        
        # Save results
        if output_file is None:
            # Use memory format: vqa_name_number_date
            timestamp = datetime.now().strftime("%Y%m%d")
            base_name = Path(audio_path).stem
            output_file = f"vqa_{base_name}_pipeline_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(unified_result, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Pipeline complete! Results saved to: {output_file}")
        print(f"⏱️ Total processing time: {processing_time:.1f} seconds")
        
        return unified_result
    
    def batch_process(self, 
                     audio_pattern: str = "audio_sample/*.mp3",
                     output_dir: str = "pipeline_results",
                     min_speakers: Optional[int] = None,
                     max_speakers: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Batch process multiple audio files.
        
        Args:
            audio_pattern (str): Glob pattern for audio files
            output_dir (str): Output directory for results
            min_speakers (int): Minimum number of speakers
            max_speakers (int): Maximum number of speakers
            
        Returns:
            list: List of pipeline results
        """
        print("🔥 Batch Processing Pipeline")
        print("=" * 60)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Find audio files
        audio_files = glob.glob(audio_pattern)
        
        if not audio_files:
            print(f"❌ No audio files found matching: {audio_pattern}")
            return []
        
        print(f"📁 Found {len(audio_files)} audio files:")
        for i, file in enumerate(audio_files, 1):
            print(f"  {i}. {file}")
        print("")
        
        results = []
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"\n[{i}/{len(audio_files)}] Processing: {audio_file}")
            
            # Generate output file path
            base_name = Path(audio_file).stem
            timestamp = datetime.now().strftime("%Y%m%d")
            output_file = os.path.join(output_dir, f"vqa_{base_name}_pipeline_{timestamp}.json")
            
            try:
                result = self.process_audio_file(
                    audio_file,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    output_file=output_file
                )
                results.append(result)
                
            except Exception as e:
                print(f"❌ Error processing {audio_file}: {e}")
                error_result = self._error_result(f"Processing failed: {str(e)}", audio_file)
                results.append(error_result)
        
        # Create batch summary
        batch_summary = {
            "batch_info": {
                "processed_at": datetime.now().isoformat(),
                "total_files": len(audio_files),
                "successful_files": len([r for r in results if not r.get('error')]),
                "failed_files": len([r for r in results if r.get('error')]),
                "output_directory": output_dir
            },
            "files_processed": [r.get('source_audio', {}).get('file_name', 'unknown') for r in results],
            "summary_statistics": {
                "total_speakers": sum(r.get('metadata', {}).get('total_speakers', 0) for r in results),
                "total_segments": sum(r.get('metadata', {}).get('total_segments', 0) for r in results),
                "avg_confidence": round(sum(r.get('metadata', {}).get('asr_confidence', 0) for r in results) / len(results), 3) if results else 0,
                "summaries_generated": len([r for r in results if r.get('metadata', {}).get('has_summary', False)])
            }
        }
        
        # Save batch summary
        batch_summary_file = os.path.join(output_dir, f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(batch_summary_file, 'w', encoding='utf-8') as f:
            json.dump(batch_summary, f, indent=2, ensure_ascii=False)
        
        print("\n" + "=" * 60)
        print("🎉 Batch Processing Complete!")
        print(f"📊 Processed: {batch_summary['batch_info']['successful_files']}/{batch_summary['batch_info']['total_files']} files")
        print(f"📄 Results saved to: {output_dir}")
        print(f"📋 Batch summary: {batch_summary_file}")
        
        return results
    
    def _error_result(self, error_msg: str, audio_path: str) -> Dict[str, Any]:
        """Create standardized error result."""
        return {
            "pipeline_info": {
                "version": "1.0",
                "processed_at": datetime.now().isoformat(),
                "processing_time_seconds": 0,
                "pipeline_stages": ["error"]
            },
            "source_audio": {
                "file_path": audio_path,
                "file_name": Path(audio_path).name if audio_path else "unknown"
            },
            "error": error_msg,
            "asr_diarization": {
                "speakers": [],
                "segments": [],
                "summary": {"num_speakers": 0, "notes": f"Error: {error_msg}", "confidence": 0.0}
            },
            "conversation_summary": {
                "error": f"Skipped due to ASR error: {error_msg}",
                "model_used": "none"
            },
            "metadata": {
                "total_speakers": 0,
                "total_segments": 0,
                "asr_confidence": 0.0,
                "has_summary": False,
                "summary_model": "none",
                "thinking_mode_used": False
            }
        }


def main():
    """Main function for end-to-end pipeline."""
    parser = argparse.ArgumentParser(description="End-to-End Audio Processing Pipeline")
    
    # Input/Output options
    parser.add_argument("--input", "-i", type=str, 
                       help="Single audio file to process")
    parser.add_argument("--batch-pattern", default="audio_sample/*.mp3",
                       help="Glob pattern for batch processing")
    parser.add_argument("--output-dir", default="pipeline_results",
                       help="Output directory for results")
    
    # ASR options
    parser.add_argument("--asr-model-dir", default="FireRedASR/pretrained_models/FireRedASR-AED-L",
                       help="Path to FireRedASR model")
    parser.add_argument("--min-speakers", type=int,
                       help="Minimum number of speakers")
    parser.add_argument("--max-speakers", type=int,
                       help="Maximum number of speakers")
    
    # Summarization options
    parser.add_argument("--summarizer-model", default="Qwen/Qwen3-0.6B",
                       help="HuggingFace model for summarization")
    parser.add_argument("--enable-thinking", action="store_true",
                       help="Enable thinking mode for complex conversations")
    parser.add_argument("--no-fallback", action="store_true",
                       help="Disable fallback models")
    parser.add_argument("--no-hf-token", action="store_true",
                       help="Don't use HuggingFace token")
    
    # Demo options
    parser.add_argument("--demo", action="store_true",
                       help="Run demo with existing files")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = EndToEndPipeline(
        asr_model_dir=args.asr_model_dir,
        summarizer_model=args.summarizer_model,
        enable_thinking=args.enable_thinking,
        use_hf_token=not args.no_hf_token,
        fallback_summarizer=not args.no_fallback
    )
    
    # Check if components are available
    if not pipeline.asr_processor:
        print("❌ ASR processor not available. Please check FireRedASR setup.")
        return
    
    if args.demo:
        # Demo mode - process existing files
        print("🎯 Demo Mode: Processing existing audio files")
        pipeline.batch_process(
            audio_pattern="audio_sample/*.mp3",
            output_dir="demo_pipeline_results",
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers
        )
    
    elif args.input:
        # Single file mode
        pipeline.process_audio_file(
            args.input,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers
        )
    
    else:
        # Batch mode
        pipeline.batch_process(
            audio_pattern=args.batch_pattern,
            output_dir=args.output_dir,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers
        )


if __name__ == "__main__":
    main()
