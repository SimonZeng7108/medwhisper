# FireRedASR Audio Transcription Setup

This project sets up [FireRedASR](https://huggingface.co/FireRedTeam/FireRedASR-AED-L) for local speech-to-text transcription. FireRedASR is an industrial-grade automatic speech recognition model supporting Mandarin, Chinese dialects, and English.

## Features

- 🎯 High-accuracy speech recognition using FireRedASR-AED-L model
- 🎭 **NEW: Integrated speaker diarization** - identify who spoke when
- 🔄 Automatic audio format conversion to required 16kHz WAV format
- 💾 GPU/CPU fallback handling for memory constraints
- 📁 Batch processing of multiple audio files
- 📄 JSON output with speaker labels, segments, and transcriptions
- ⏱️ No duration limits with automatic chunking for long audio
- 🛡️ Error handling and recovery mechanisms

## Requirements

- Python 3.10
- CUDA-capable GPU (optional, falls back to CPU)
- ffmpeg for audio conversion
- Conda for environment management

## Setup Instructions

### 1. Clone and Setup Environment

```bash
# Navigate to your project directory
cd /path/to/your/project

# Clone FireRedASR repository (already done)
git clone https://github.com/FireRedTeam/FireRedASR.git

# Create conda environment
conda create --name fireredasr python=3.10 -y
conda activate fireredasr

# Install dependencies
cd FireRedASR
pip install -r requirements.txt
```

### 2. Download the Model

```bash
# Download FireRedASR-AED-L model from Hugging Face
huggingface-cli download FireRedTeam/FireRedASR-AED-L --local-dir pretrained_models/FireRedASR-AED-L
```

### 3. Setup Environment Variables

```bash
# Set up PATH and PYTHONPATH (run these each time before using)
export PATH=$PWD/fireredasr/:$PWD/fireredasr/utils/:$PATH
export PYTHONPATH=$PWD/:$PYTHONPATH
```

### 4. Install ffmpeg (if not already installed)

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# Or check if already installed
which ffmpeg
```

### 5. Optional: Setup Speaker Diarization

For speaker identification capabilities:

```bash
# Run the diarization setup script
./setup_diarization.sh

# Optional: Setup HuggingFace token for advanced diarization
huggingface-cli login
```

## Usage

### Basic Usage

**Option 1: Speech-to-Text Only**
```bash
# Process audio files for transcription
python audio_processor.py --file audio_sample/example.mp3
```

**Option 2: Speech-to-Text + Speaker Diarization**
```bash
# Process audio with speaker identification
python asr_with_diarization.py --file audio_sample/conversation.mp3

# With speaker limit
python asr_with_diarization.py --file meeting.mp3 --max_speakers 3

# Basic diarization (no HuggingFace token needed)
python asr_with_diarization.py --file audio.mp3 --no_hf_token
```

### Advanced Usage

```bash
# Process specific folder
python audio_processor.py --audio_folder /path/to/audio/files

# Specify custom model directory
python audio_processor.py --model_dir /path/to/custom/model

# Force CPU usage (useful for memory constraints)
python audio_processor.py --gpu 0

# Custom output file
python audio_processor.py --output my_results.json

# Get help
python audio_processor.py --help
```

### Simple Runner Script

For convenience, use the simplified runner:

```bash
python run_transcription.py
```

## Audio Format Requirements

FireRedASR requires audio in 16kHz, 16-bit, mono PCM format. The script automatically converts common formats:

- MP3
- WAV
- M4A
- FLAC
- OGG

Original files are preserved; only temporary conversion files are created.

## Model Specifications

### FireRedASR-AED-L Model

- **Type**: Attention-based Encoder-Decoder (AED)
- **Parameters**: 1.1B
- **Languages**: Mandarin Chinese, Chinese dialects, English
- **Input**: Audio up to 60 seconds
- **Performance**: State-of-the-art on multiple benchmarks

### Benchmark Results

| Model | Params | AISHELL-1 | AISHELL-2 | WenetSpeech | Average |
|-------|---------|-----------|-----------|-------------|---------|
| FireRedASR-AED | 1.1B | 0.55% | 2.52% | 4.88% | 3.18% |

## Output Formats

### ASR Only Output
```json
[
  {
    "file": "audio_sample/example.mp3",
    "uttid": "example", 
    "transcription": "转录的文本内容",
    "duration_seconds": 45.2,
    "timestamp": "2025-01-24T10:30:00.000000"
  }
]
```

### ASR + Diarization Output
```json
{
  "speakers": [
    {"id": "SPEAKER_1", "description": "Speaker identified by voice characteristics"},
    {"id": "SPEAKER_2", "description": "Speaker identified by voice characteristics"}
  ],
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "speaker": "SPEAKER_1",
      "text": "Hello, how are you today?"
    },
    {
      "start": 5.2,
      "end": 10.1, 
      "speaker": "SPEAKER_2",
      "text": "I'm doing well, thank you for asking."
    }
  ],
  "summary": {
    "num_speakers": 2,
    "notes": "Processed 120.5s audio. Advanced diarization used.",
    "confidence": 0.85
  },
  "metadata": {
    "file": "audio_sample/conversation.mp3",
    "duration_seconds": 120.5,
    "transcription_full": "Complete transcription...",
    "timestamp": "2025-01-24T10:30:00.000000"
  }
}
```

## Memory Management

The system automatically handles memory constraints:

1. **GPU First**: Attempts transcription on GPU
2. **CPU Fallback**: If GPU runs out of memory, retries on CPU
3. **Error Handling**: Gracefully handles failures and continues processing

## File Structure

```
Medwhisper/
├── audio_sample/              # Input audio files
│   ├── bullet.mp3
│   └── hinton.mp3
├── FireRedASR/                # Cloned repository
│   ├── fireredasr/            # Core library
│   ├── pretrained_models/     # Downloaded models
│   └── requirements.txt
├── audio_processor.py         # ASR-only processing
├── asr_with_diarization.py    # ASR + Speaker diarization
├── setup_diarization.sh       # Diarization setup script
├── test_asr_diarization.py    # Test and demo script
├── run_transcription.py       # Simple runner
└── README.md                  # This file
```

## Troubleshooting

### Common Issues

1. **Import Error**: Make sure environment variables are set correctly
2. **GPU Out of Memory**: Script automatically falls back to CPU
3. **Audio Conversion Fails**: Ensure ffmpeg is installed and in PATH
4. **Model Loading Error**: Verify model files are downloaded correctly

### Memory Optimization

For large files or limited memory:

```bash
# Force CPU usage
python audio_processor.py --gpu 0

# Process files one by one instead of batch
# (modify batch_size in the script if needed)
```

### Audio Length Limitations

- **FireRedASR-AED**: Supports up to 60 seconds
- **Longer audio**: May cause hallucination or errors
- **Very long audio (>200s)**: Will trigger positional encoding errors

## Performance Tips

1. **GPU Usage**: Significantly faster than CPU for supported hardware
2. **Batch Processing**: Process multiple files efficiently
3. **Audio Quality**: Higher quality audio generally produces better results
4. **File Size**: Smaller files process faster and use less memory

## Model Citation

```bibtex
@article{xu2025fireredasr,
  title={FireRedASR: Open-Source Industrial-Grade Automatic Speech Recognition Models},
  author={Xu, Kai-Tuo and Xie, Feng-Long and Tang, Xu and Hu, Yao},
  journal={arXiv preprint arXiv:2501.14350},
  year={2025}
}
```

## License

- FireRedASR: Apache 2.0 License
- This setup script: MIT License

## Links

- [FireRedASR Paper](https://arxiv.org/abs/2501.14350)
- [Hugging Face Model](https://huggingface.co/FireRedTeam/FireRedASR-AED-L)
- [GitHub Repository](https://github.com/FireRedTeam/FireRedASR)
