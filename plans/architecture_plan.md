# Nano Banana: Cinematic Animatic Engine (v5.0) - Architecture Design

## Overview
Nano Banana is an edge-native creative suite that transforms static manga archives (.cbz) into high-fidelity "Motion Comics" (2.5D Animatics) using a sequential state machine architecture to manage VRAM constraints on NVIDIA Jetson Orin Nano (8GB VRAM). The system employs 2.5D parallax compositing instead of generative video for superior resolution and artistic control.

## Directory Structure

```
/NanoBanana_Root/
├── models_nvme/                    # Symbolic link to NVMe drive for model storage
│   ├── sdxl_turbo/                 # SDXL Turbo model files
│   ├── controlnet_lineart/         # ControlNet Anime Lineart model
│   ├── rvc_voices/                 # RVC voice models
│   ├── yolov11_seg/                # YOLOv11 segmentation model (INT8 quantized)
│   ├── sam/                        # Segment Anything Model
│   ├── lama/                       # LaMa inpainting model
│   ├── piper_tts/                  # Piper TTS models
│   ├── audioldm/                   # AudioLDM sound generation model
│   └── real_esrgan/                # Real-ESRGAN upscaling model
├── src/
│   ├── modules/
│   │   ├── cockpit.py              # Streamlit UI for project configuration
│   │   ├── vision.py               # Vision and deconstruction logic (YOLO, SAM, LaMa)
│   │   ├── consistency_engine.py   # Character consistency (IP-Adapter, Histogram Matching)
│   │   ├── art_engine.py           # Colorization (SDXL Turbo, ControlNet)
│   │   ├── audio_engine.py         # Voice synthesis and sound design (Piper, RVC, AudioLDM)
│   │   └── compositor.py           # Animation and rendering (MoviePy, FFmpeg)
│   ├── utils/
│   │   ├── vram_flush.py           # VRAM management utilities
│   │   ├── dag_solver.py           # Reading order calculation (DAG)
│   │   ├── saliency.py             # Saliency mapping for camera logic
│   │   └── histogram_matching.py   # Color consistency enforcement
│   └── main.py                     # Sequential state machine orchestrator
├── config/
│   ├── config.json                 # System configuration
│   └── project_config.json         # User-generated project settings
├── data/
│   └── manga_library/              # Symbolic link to /mnt/nvme/manga
├── output/
│   ├── layers/                     # Extracted FG/BG PNG layers
│   ├── colored_layers/             # Colored layer outputs
│   ├── audio/                      # Generated audio files (.wav)
│   └── final_episode.mp4           # Final rendered video
├── assets/
│   ├── sfx_library/                # Pre-cached sound effects
│   └── atmospherics/               # Atmospheric overlays (rain.mp4, dust.mp4, etc.)
├── logs/                           # Application logs
├── tests/                          # Unit and integration tests
├── requirements.txt                # Python dependencies
├── setup.sh                        # Installation and setup script
└── README.md                       # Documentation
```

## Key Modules and Responsibilities

### Module A: Cockpit (cockpit.py)
- **Responsibility:** User interface for project configuration and directorial control.
- **Features:**
  - Local library browsing (/mnt/nvme/manga)
  - Face clustering and voice assignment
  - Wardrobe (consistency control) with hex color definitions
  - Depth editor for mask inspection and manual correction
- **Output:** project_config.json

### Module B: Vision & Deconstruction (vision.py)
- **Responsibility:** Break manga pages into 3D-ready layers.
- **Components:**
  - YOLOv11-Seg for panel, character, text bubble detection
  - DAG solver for reading order calculation
  - SAM for foreground character cutouts
  - LaMa for background inpainting
  - Saliency mapping for camera pan logic
- **Output:** layers/ directory with FG/BG PNGs

### Module C: Consistency Engine (consistency_engine.py)
- **Responsibility:** Ensure character appearance consistency across panels.
- **Components:**
  - Golden Reference protocol (select clearest close-up, color it perfectly)
  - IP-Adapter-FaceID for facial structure injection
  - Histogram Matching for outfit color enforcement
- **Output:** Consistent character layers

### Module D: Art Engine (art_engine.py)
- **Responsibility:** High-fidelity colorization of layers.
- **Components:**
  - SDXL Turbo with ControlNet Anime Lineart
  - Prompt engineering (context-aware, region-specific)
  - Real-ESRGAN 4x upscaling
- **Output:** colored_layers/ directory

### Module E: Audio Engine (audio_engine.py)
- **Responsibility:** Voice acting and soundscape generation.
- **Components:**
  - Text bubble diarization and character mapping
  - Piper TTS for neutral audio generation
  - RVC v2 for voice conversion
  - AudioLDM for SFX generation
  - Smart ducking for BGM volume control
- **Output:** audio/ directory with .wav files

### Module F: Compositor (compositor.py)
- **Responsibility:** 2.5D animation and final rendering.
- **Components:**
  - Parallax logic (differential layer movement)
  - Atmospheric overlays with blend modes
  - MoviePy for composition, FFmpeg for encoding
- **Output:** final_episode.mp4

## Data Flow in Sequential State Machine

The system operates in 5 distinct phases to manage VRAM limits, with aggressive memory flushing between phases:

1. **Phase 0: Cockpit** (CPU only, 0GB VRAM)
   - Input: User interaction via Streamlit
   - Process: Generate project_config.json
   - Output: project_config.json
   - Flush: N/A

2. **Phase 1: Vision** (~3.5GB VRAM)
   - Input: Manga pages (.cbz), project_config.json
   - Process: Segmentation → Reading Order → Layer Separation → Saliency Mapping
   - Output: layers/ (FG/BG PNGs)
   - Flush: Call vram_flush() after completion

3. **Phase 2: Audio** (~2.5GB VRAM)
   - Input: Text bubbles from vision phase, project_config.json
   - Process: Diarization → Piper TTS → RVC Conversion → SFX Generation
   - Output: audio/ (.wav files)
   - Flush: Call vram_flush() after completion

4. **Phase 3: Art** (~7.5GB VRAM)
   - Input: layers/, project_config.json
   - Process: Consistency Engine → SDXL Colorization → Upscaling
   - Output: colored_layers/
   - Flush: Call vram_flush() after completion

5. **Phase 4: Render** (CPU only, 0GB VRAM)
   - Input: colored_layers/, audio/, atmospherics/
   - Process: Parallax Animation → Composition → Encoding
   - Output: final_episode.mp4
   - Flush: N/A

## Configuration Files

### config.json (System Configuration)
```json
{
  "hardware": {
    "nvme_path": "/mnt/nvme",
    "swap_size_gb": 16,
    "vram_limit_gb": 8
  },
  "models": {
    "sdxl_turbo": {
      "path": "models_nvme/sdxl_turbo",
      "quantized": true
    },
    "controlnet_lineart": {
      "path": "models_nvme/controlnet_lineart",
      "strength": 1.0
    },
    "yolov11_seg": {
      "path": "models_nvme/yolov11_seg",
      "precision": "int8"
    },
    "sam": {
      "path": "models_nvme/sam"
    },
    "lama": {
      "path": "models_nvme/lama"
    },
    "piper_tts": {
      "path": "models_nvme/piper_tts"
    },
    "rvc": {
      "path": "models_nvme/rvc_voices"
    },
    "audioldm": {
      "path": "models_nvme/audioldm"
    },
    "real_esrgan": {
      "path": "models_nvme/real_esrgan",
      "scale": 4
    }
  },
  "processing": {
    "batch_size": 1,
    "max_resolution": "4K",
    "output_format": "mp4"
  },
  "paths": {
    "manga_library": "data/manga_library",
    "output_dir": "output",
    "logs_dir": "logs"
  }
}
```

### project_config.json (User-Generated Project Settings)
Generated by Cockpit module:
```json
{
  "manga_path": "/mnt/nvme/manga/OnePiece_Vol1.cbz",
  "character_clusters": {
    "cluster_1": {
      "name": "Protagonist",
      "voice_model": "Voice_Protagonist_01",
      "colors": {
        "hair": "#FF0000",
        "skin": "#F5D0A9",
        "outfit": "#0000FF"
      },
      "golden_reference_panel": 5
    }
  },
  "atmospherics": ["rain.mp4", "sunshafts.mp4"],
  "render_settings": {
    "duration_per_panel": 3.0,
    "parallax_speed_bg": 0.1,
    "parallax_speed_fg": 0.3
  }
}
```

## Dependencies and Requirements

### Python Packages (requirements.txt)
```
torch>=2.0.0
torchvision
torchaudio
streamlit
ultralytics  # For YOLOv11
segment-anything
lama-cleaner
diffusers  # For SDXL
controlnet-aux
transformers
moviepy
ffmpeg-python
piper-tts
rvc-python
audioldm
opencv-python
scikit-image  # For histogram matching
networkx  # For DAG solver
pytesseract  # For OCR
```

### Model Dependencies
- SDXL Turbo (Quantized for Jetson)
- ControlNet Anime Lineart
- YOLOv11-Seg (INT8 quantized)
- Segment Anything Model (SAM)
- LaMa Inpainting
- Piper TTS
- RVC v2
- AudioLDM
- Real-ESRGAN 4x

### System Requirements
- Python 3.8+
- CUDA 11.8+ (Jetson Orin Nano compatible)
- FFmpeg
- Tesseract OCR

## Hardware-Specific Considerations for Jetson Orin Nano

### VRAM Management
- **Sequential Loading:** Models are loaded and unloaded in phases to stay under 8GB VRAM limit
- **Quantization:** Use INT8/FP16 quantized models where possible (YOLOv11, SDXL Turbo)
- **Memory Flush:** Implement aggressive garbage collection and CUDA cache clearing between phases

### Storage
- **NVMe SSD:** 500GB+ required for model storage and swap
- **Swap File:** 16GB swap on NVMe (`sudo fallocate -l 16G /swapfile`)
- **Symbolic Links:** Models stored on NVMe via symlinks to reduce boot drive usage

### Performance Optimization
- **CPU Phases:** Cockpit and Render phases are CPU-only to free VRAM
- **Batch Processing:** Process one panel at a time to minimize memory usage
- **Model Swapping:** Never load conflicting models simultaneously

### Power and Thermal
- **Active Cooling:** Ensure proper cooling for sustained high-load phases
- **Power Modes:** Use MAXN power mode for processing phases
- **Monitoring:** Implement temperature and power monitoring in logs

### Installation
- **JetPack:** Use NVIDIA JetPack 5.1+ for Orin Nano
- **Dependencies:** Install PyTorch with CUDA support for Jetson
- **Setup Script:** Automate model downloads and symbolic link creation

## Comprehensive Architectural Overview

Nano Banana v5.0 implements a sophisticated edge-native pipeline that transforms manga into cinematic animatics while respecting the strict VRAM constraints of the Jetson Orin Nano. The sequential state machine ensures that only one high-VRAM phase runs at a time, with CPU-only phases providing breathing room.

The 2.5D parallax approach delivers superior visual quality compared to generative video by preserving the original artwork's integrity while adding depth and motion. The Consistency Engine maintains character fidelity across panels, while the Audio Engine provides professional-grade voice acting and sound design.

This architecture serves as a complete blueprint for implementation, balancing cutting-edge AI capabilities with the practical limitations of edge computing hardware.