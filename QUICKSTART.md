# 🚀 Quick Start Guide

## TL;DR - Get Started in 3 Commands

```bash
# 1. Run the automated setup
./setup_fireredasr.sh

# 2. Activate the environment  
source activate_fireredasr.sh

# 3. Process your audio files
python audio_processor.py
```

## What You'll Get

✅ **Working Speech-to-Text System** using state-of-the-art FireRedASR  
✅ **Automatic Audio Conversion** for MP3, WAV, M4A, FLAC, OGG  
✅ **GPU/CPU Fallback** for memory optimization  
✅ **JSON Results** with timestamps and error handling  
✅ **Batch Processing** for multiple files  

## Test Results

Your audio files in `audio_sample/`:
- ✅ `bullet.mp3` - Successfully transcribed (Chinese content)
- ⚠️ `hinton.mp3` - Failed due to memory constraints (can retry with CPU)

## Next Steps

1. **For Large Files**: Use `--gpu 0` to force CPU processing
2. **Custom Folders**: Use `--audio_folder /path/to/your/files`
3. **Results**: Check `transcription_results_*.json` for outputs

## Need Help?

- 📖 Full documentation: `README.md`
- 🛠️ Troubleshooting: See README troubleshooting section
- 🔧 Setup issues: Re-run `./setup_fireredasr.sh`
