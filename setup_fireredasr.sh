#!/bin/bash

# FireRedASR Setup Script
# =======================
# This script automates the setup of FireRedASR for speech-to-text processing

set -e  # Exit on any error

echo "🔥 FireRedASR Setup Script"
echo "========================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in PATH"
    echo "Please install Miniconda or Anaconda first"
    exit 1
fi

# Check if ffmpeg is available
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️  Warning: ffmpeg is not installed"
    echo "Please install ffmpeg for audio conversion:"
    echo "  Ubuntu/Debian: sudo apt install ffmpeg"
    echo "  macOS: brew install ffmpeg"
    echo ""
fi

# Get current directory
PROJECT_DIR=$(pwd)
echo "📁 Project directory: $PROJECT_DIR"

# Clone FireRedASR if not exists
if [ ! -d "FireRedASR" ]; then
    echo "📥 Cloning FireRedASR repository..."
    git clone https://github.com/FireRedTeam/FireRedASR.git
else
    echo "✅ FireRedASR repository already exists"
fi

# Create conda environment
echo "🐍 Creating conda environment 'fireredasr'..."
if conda info --envs | grep -q "fireredasr"; then
    echo "✅ Environment 'fireredasr' already exists"
else
    conda create --name fireredasr python=3.10 -y
    echo "✅ Created environment 'fireredasr'"
fi

# Activate environment and install dependencies
echo "📦 Installing dependencies..."
cd FireRedASR

# Source conda and activate environment
eval "$(conda shell.bash hook)"
conda activate fireredasr

# Install requirements
pip install -r requirements.txt

echo "✅ Dependencies installed successfully"

# Download model
echo "🤖 Downloading FireRedASR-AED-L model..."
if [ ! -d "pretrained_models/FireRedASR-AED-L" ]; then
    huggingface-cli download FireRedTeam/FireRedASR-AED-L --local-dir pretrained_models/FireRedASR-AED-L || hf download FireRedTeam/FireRedASR-AED-L --local-dir pretrained_models/FireRedASR-AED-L
    echo "✅ Model downloaded successfully"
else
    echo "✅ Model already exists"
fi

# Return to project directory
cd "$PROJECT_DIR"

# Create activation script
echo "📝 Creating activation script..."
cat > activate_fireredasr.sh << 'EOF'
#!/bin/bash
# Activation script for FireRedASR environment

eval "$(conda shell.bash hook)"
conda activate fireredasr

# Set up paths
export PATH=$PWD/FireRedASR/fireredasr/:$PWD/FireRedASR/fireredasr/utils/:$PATH
export PYTHONPATH=$PWD/FireRedASR/:$PYTHONPATH

echo "🔥 FireRedASR environment activated!"
echo "You can now run: python audio_processor.py"
EOF

chmod +x activate_fireredasr.sh

echo ""
echo "🎉 Setup Complete!"
echo "=================="
echo ""
echo "To use FireRedASR:"
echo "1. Activate the environment: source activate_fireredasr.sh"
echo "2. Process audio files: python audio_processor.py"
echo ""
echo "For more details, see README.md"




