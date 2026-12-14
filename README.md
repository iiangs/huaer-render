---
license: mit
language:
- zh
- en
tags:
- rvc
- voice-conversion
- singing-voice
- folk-music
- chinese
- huaer
base_model: lj1995/VoiceConversionWebUI
pipeline_tag: audio-to-audio
widget:
- text: "示例：将任意歌声转换为花儿演唱风格"
---

# Huaer AI Singer Model

> A Northwest Chinese Hua'er singing AI model based on RVC

## Model Overview

This project is a Northwest Chinese Hua'er singing AI model trained on RVC (Retrieval-based Voice Conversion). Hua'er is a traditional folk song form popular in Northwest China (Gansu, Qinghai, Ningxia, etc.), known for its high-pitched, powerful singing style and distinctive melodies.

### Model Files

- **Model Name**: `huaer-render.pth`
- **Model Format**: PyTorch weight file (`.pth`)
- **Model Size**: 55 MB
- **Base Architecture**: RVC v2
- **Sample Rate**: 40 kHz

### Key Features

- Trained on authentic Northwest Hua'er singing data
- Voice cloning and conversion
- Real-time inference support
- Open-source and reproducible

---

## Model Introduction

### What Is Hua'er?

Hua'er is a traditional folk song form of Northwest China with the following characteristics:

- **Wide vocal range**: From C3 to E5, spanning more than two octaves
- **High-pitched vocals**: Often sung in the upper register with strong penetration
- **Regional variations**: Includes Hezhou Hua'er, Taomin Hua'er, Ningxia Hua'er, and other schools
- **Rich emotional expression**: Covers a wide range of themes

### Technical Architecture

This project is built on RVC (Retrieval-based Voice Conversion):

- **Feature extraction**: HuBERT + RMVPE (pitch)
- **Acoustic model**: HiFi-GAN-based generator
- **Retrieval enhancement**: FAISS index acceleration
- **Training framework**: PyTorch

### Model Training Details

| Parameter | Value |
| --- | --- |
| Training data | 414 Northwest Hua'er songs |
| Training epochs | 20 epochs |
| Sample rate | 40,000 Hz |
| Batch size | 4 |
| Pitch extraction | RMVPE |
| Model version | v2 |
| GPU requirement | NVIDIA GPU (6 GB+ VRAM recommended) |

### Model Performance Evaluation

Based on actual testing:

| Vocal Range | Rating | Description |
| --- | --- | --- |
| **High register** | ⚠️ Poor | Notable distortion and pitch instability in high notes |
| **Mid register** | ⚠️ Average | Mediocre performance; timbre reproduction is insufficient |

**Known Issues**:

- Unstable pitch in the high register, prone to off-key singing
- Insufficient training epochs (only 20); the model has not fully converged
- Recommended future training: increase to 100–200 epochs for improved performance

---

## Quick Start

### Method 1: Automatic Installation (Recommended)

Double-click to run `install_rvc.bat`

### Method 2: Manual Installation

```
# Create virtual environment
python -m venv rvc_env
rvc_env\Scripts\activate

# Install PyTorch (CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install core RVC dependencies
pip install fairseq faiss-cpu gradio flask flask_cors scipy matplotlib tensorboard
pip install librosa==0.9.2 numba pyworld praat-parselmouth ffmpeg-python
pip install edge-tts omegaconf pynvml onnxruntime-gpu crepe unidecode anyascii
pip install eng_to_ipa inflect cn2an jieba langdetect pyOpenSSL tqdm psutil

# Clone RVC
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git RVC
```

## Model Inference

### Prerequisites

1. **Download pretrained models** (required for training your own model; not needed for inference)  
Download the following files to the `RVC/assets/pretrained_v2/` directory:
   - [f0G40k.pth](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/f0G40k.pth) — generator pretrained model
   - [f0D40k.pth](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/f0D40k.pth) — discriminator pretrained model
2. **Trained model**  
This project includes the trained `huaer-render.pth` model, located in the `RVC/assets/weights/` directory, ready for direct use.

### Inference Steps

1. **Launch the WebUI**

```
# Method 1: Quick launch
.\start_rvc.bat

# Method 2: Manual launch
cd RVC
call ..\rvc_env\Scripts\activate
python webui.py
```

Open in browser: [http://localhost:7865](http://localhost:7865)
2. **Load the model**
   - On the "Model Inference" tab
   - Click "Refresh Voice List"
   - Select the `huaer-render.pth` model
3. **Upload audio**
   - Drag and drop or click to upload
   - WAV format recommended, 44,100 Hz sample rate
   - Recommended duration: 3–10 minutes
4. **Adjust parameters (Hua'er optimization suggestions)**
   - **Pitch shift**:
     - Male → Female: +12 semitones
     - Female → Male: −12 semitones
     - Hua'er high-note compensation: fine-tune ±1–2 semitones as needed
   - **Pitch extraction algorithm**: RMVPE or Crepe recommended
   - **Retrieval feature ratio**: 0.75 (default)
   - **Filter envelope**: 0.3–0.5 (preserve high frequencies)
   - **Protect unvoiced consonants**: 0.33
5. **Start conversion**
   - Click the "Convert" button
   - Wait for processing to complete
   - Download the output audio

### Inference Example

```
# Command-line inference (optional)
cd RVC
call ..\rvc_env\Scripts\activate
python infer/cli.py --model huaer-render.pth --input input.wav --output output.wav
```

---

## Model Training

### Training Data Preparation

#### Dataset Requirements

1. **Audio quality**:
   - Duration: 5–15 minutes of clean vocals recommended
   - Format: WAV, 44,100 Hz, 16-bit
   - Remove accompaniment, noise, applause, etc.
2. **Hua'er-specific features**:
   - Preserve the authenticity of high notes
   - Collect samples across multiple Hua'er modes (e.g., Hezhou Hua'er, Taomin Hua'er)
   - Include a range of emotions (cheerful, sorrowful)
3. **Training data for this run**:
   - Data volume: 414 Northwest Hua'er singing audio files
   - Processing: denoising, vocal separation, slicing and normalization

### Recommended Training Parameters

#### One-Click Training Mode

```
Experiment name: huaer_render_v1
Target sample rate: 44100 Hz
Version: v2 (recommended)
Total threads per GPU: 4–8 (adjust based on your GPU)
Save frequency: every 10 epochs
Total training epochs: 100–200
```

#### Step-by-Step Training Mode

1. **Step 1 — Data processing**
   - Select the dataset folder
   - Check "Automatically align audio by algorithm" (to avoid time desynchronization)
2. **Step 2 — Feature extraction**
   - Pitch extraction algorithm: crepe (recommended) or pm
   - Model version: v2
3. **Step 3 — Training**
   - Save every N epochs: 5–10
   - Total training epochs: 100–200
   - Batch size: 6–16 (adjust based on VRAM)
4. **Step 4 — Index extraction**
   - Must be performed to improve inference quality

### Inference Parameters (Hua'er-Specific Optimization)

```
Pitch settings:
- Male → Female: +12 semitones
- Female → Male: −12 semitones
- Hua'er high-note character: fine-tune ±1–2 semitones

Filter envelope:
- Hua'er high notes: 0.3–0.5 (preserve high frequencies)

Loudness factor: 0.4–0.6
Protect unvoiced consonants and breath sounds: 0.33
```

## Directory Structure

```
AIHuaer/
├── README.md                 # Project documentation
├── install_rvc.bat           # Automatic installation script
├── start_rvc.bat             # Quick launch script
├── rvc_train_setup.py        # Python installation script
├── .gitignore                # Git ignore configuration
├── RVC/                      # Main RVC program
│   ├── webui.py              # WebUI entry point
│   ├── assets/
│   │   ├── weights/          # Model storage
│   │   │   └── huaer-render.pth  # Trained Hua'er AI model
│   │   ├── pretrained_v2/    # Pretrained models
│   │   ├── hubert_base/       # HuBERT model
│   │   └── rmvpe/            # RMVPE model
│   ├── logs/                 # Training logs
│   │   └── huaer-render/     # Hua'er training logs
│   ├── datasets/             # Training data (ignored)
│   └── audios/               # Test audio (ignored)
└── rvc_env/                  # Virtual environment (ignored)
```

## GPU VRAM Requirements

```
Data Duration    Minimum VRAM    Recommended VRAM
5 minutes        4 GB            6 GB
10 minutes       6 GB            8 GB
15 minutes+     8 GB            10 GB+
```

## License

This project is based on the RVC (Retrieval-based Voice Conversion) open-source project and is licensed under the MIT License.

Users are solely responsible for the use of voices trained and exported with this software.

---

## GPU Acceleration Check

Detection command: `nvidia-smi`

If GPU information is displayed, CUDA is installed and GPU acceleration will be used automatically during training.

## Getting Started

### Using the Trained Hua'er AI Model

```
# Method 1: Quick launch
.\start_rvc.bat

# Method 2: Manual launch
cd RVC
call ..\rvc_env\Scripts\activate
python webui.py
```

Open [http://localhost:7865](http://localhost:7865) in your browser.

Select the `huaer-render.pth` model in the WebUI to begin inference.
