# Nano Banana: Cinematic Animatic Engine (v5.0)

## Project Overview

Nano Banana is an edge-native creative suite that transforms static manga archives (.cbz) into high-fidelity "Motion Comics" (2.5D Animatics) using a sequential state machine architecture to manage VRAM constraints on NVIDIA Jetson Orin Nano (8GB VRAM). The system employs 2.5D parallax compositing instead of generative video for superior resolution and artistic control.

The goal of Nano Banana is to democratize cinematic manga adaptation by enabling high-quality video production on resource-constrained edge devices, preserving the original artwork's integrity while adding depth, motion, and professional audio.

## Architecture Summary

Nano Banana implements a sophisticated sequential state machine with 5 distinct phases to manage VRAM limits:

1. **Cockpit (Phase 0)**: CPU-only UI for project configuration
2. **Vision (Phase 1)**: Segmentation, layer extraction, and reading order calculation (~3.5GB VRAM)
3. **Audio (Phase 2)**: Voice synthesis and sound design (~2.5GB VRAM)
4. **Art (Phase 3)**: Colorization and consistency enforcement (~7.5GB VRAM)
5. **Render (Phase 4)**: 2.5D animation and final video composition (CPU-only)

The architecture uses aggressive memory flushing between phases and quantized models to stay within 8GB VRAM limits. Key components include YOLOv11 for detection, SDXL Turbo for colorization, Piper TTS for voice synthesis, and MoviePy for rendering.

## Installation Instructions

### Prerequisites
- NVIDIA Jetson Orin Nano with JetPack 5.1+
- Python 3.8+
- CUDA 11.8+
- FFmpeg
- Tesseract OCR
- 500GB+ NVMe SSD for model storage
- 16GB swap space

### Dependencies
Install Python dependencies:
```bash
pip install -r requirements.txt
```

### Setup Script
Run the automated setup script:
```bash
./setup.sh
```

The setup script will:
- Install Python dependencies
- Create symbolic links for NVMe storage (`/mnt/nvme`)
- Set up 16GB swap space
- Download and configure AI models (requires internet connection)

### Model Downloads
The following models are required and should be placed in `models_nvme/`:
- SDXL Turbo (quantized)
- ControlNet Anime Lineart
- YOLOv11-Seg (INT8 quantized)
- Segment Anything Model (SAM)
- LaMa Inpainting
- Piper TTS
- RVC v2 voice models
- AudioLDM
- Real-ESRGAN 4x

## Hardware Requirements

### NVIDIA Jetson Orin Nano Specifics
- **SoC**: NVIDIA Orin NX/Nano (8GB VRAM)
- **Storage**: 500GB+ NVMe SSD for model storage and swap
- **Memory**: 16GB system RAM minimum
- **Power**: Active cooling required for sustained high-load phases
- **OS**: JetPack 5.1+ with CUDA 11.8+

### Performance Considerations
- **VRAM Management**: Sequential loading/unloading of models
- **Quantization**: INT8/FP16 models for Jetson compatibility
- **Thermal**: Use MAXN power mode with proper cooling
- **Swap**: 16GB NVMe-based swap for memory-intensive phases

## Usage Guide

### Cockpit UI
Launch the configuration interface:
```bash
streamlit run src/modules/cockpit.py
```

The Cockpit provides:
- **Library Browser**: Select manga archives from `/mnt/nvme/manga`
- **Casting Director**: Face clustering and voice assignment
- **Wardrobe**: Color consistency control with hex codes
- **Depth Editor**: Manual mask inspection and correction
- **Config Generator**: Export project settings to `config/project_config.json`

### Pipeline Execution
Run the full processing pipeline:
```bash
python src/pipeline.py
```

The pipeline executes phases sequentially:
1. Vision processing (segmentation and layer extraction)
2. Audio generation (voice synthesis and SFX)
3. Art processing (colorization and consistency)
4. Rendering (2.5D animation and video output)

Output files are saved to the `output/` directory.

## Module Descriptions

### Cockpit (`src/modules/cockpit.py`)
Streamlit-based UI for project configuration. Handles manga selection, character clustering, voice assignment, color consistency, and depth mask editing.

### Vision (`src/modules/vision.py`)
Breaks manga pages into 3D-ready layers using:
- YOLOv11-Seg for panel/character/text detection
- DAG solver for reading order calculation
- SAM for foreground character cutouts
- LaMa for background inpainting
- Saliency mapping for camera pan logic

### Audio (`src/modules/audio.py`)
Generates professional voice acting and soundscapes:
- Text bubble diarization and character mapping
- Piper TTS for neutral audio generation
- RVC v2 for voice conversion
- AudioLDM for SFX generation
- Smart ducking for BGM volume control

### Art Engine (`src/modules/art_engine.py`)
High-fidelity colorization with consistency:
- SDXL Turbo with ControlNet Anime Lineart
- Context-aware prompt engineering
- Real-ESRGAN 4x upscaling
- IP-Adapter FaceID for facial structure
- Histogram matching for outfit color enforcement

### Compositor (`src/modules/compositor.py`)
2.5D animation and final rendering:
- Parallax logic with differential layer movement
- Atmospheric overlays with blend modes
- MoviePy for composition, FFmpeg for encoding

## Configuration Details

### System Configuration (`config/config.json`)
```json
{
  "hardware": {
    "nvme_path": "/mnt/nvme",
    "swap_size_gb": 16,
    "vram_limit_gb": 8
  },
  "models": {
    "sdxl_turbo": {"path": "models_nvme/sdxl_turbo", "quantized": true},
    "controlnet_lineart": {"path": "models_nvme/controlnet_lineart", "strength": 1.0},
    "yolov11_seg": {"path": "models_nvme/yolov11_seg", "precision": "int8"},
    "sam": {"path": "models_nvme/sam"},
    "lama": {"path": "models_nvme/lama"},
    "piper_tts": {"path": "models_nvme/piper_tts"},
    "rvc": {"path": "models_nvme/rvc_voices"},
    "audioldm": {"path": "models_nvme/audioldm"},
    "real_esrgan": {"path": "models_nvme/real_esrgan", "scale": 4}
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

### Project Configuration (`config/project_config.json`)
Generated by Cockpit UI:
```json
{
  "manga_path": "/mnt/nvme/manga/OnePiece_Vol1.cbz",
  "character_clusters": {
    "cluster_1": {
      "name": "Protagonist",
      "voice_model": "Voice_Protagonist_01",
      "colors": {"hair": "#FF0000", "skin": "#F5D0A9", "outfit": "#0000FF"},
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

## Testing Instructions

Run the test suite:
```bash
python -m pytest tests/
```

Or run specific tests:
```bash
python -m unittest tests.test_pipeline.TestPipeline.test_pipeline_runs_without_errors
```

Tests cover:
- Pipeline execution without errors
- Configuration validation
- Model loading failures
- Phase failure recovery
- Reading order calculation

Mock data is provided in `tests/` directory for isolated testing.

## Troubleshooting and Error Handling

### Common Issues

**Configuration Errors**
- Ensure `config/config.json` and `config/project_config.json` exist and are valid JSON
- Check paths in configuration match your system setup

**Model Loading Failures**
- Verify models are downloaded to `models_nvme/` directory
- Check NVMe mount at `/mnt/nvme`
- Ensure sufficient disk space (500GB+)

**VRAM Issues**
- Monitor VRAM usage during phases
- Ensure no conflicting processes are running
- Check for proper memory flushing between phases

**Audio Generation Problems**
- Verify text bubbles were extracted in Vision phase
- Check voice models in `models_nvme/rvc_voices/`
- Ensure AudioLDM models are properly installed

**Rendering Failures**
- Confirm colored layers exist from Art phase
- Check FFmpeg installation
- Verify output directory permissions

### Logs
Check `logs/` directory for detailed error information. Logs include phase timing, memory usage, and error stack traces.

### Recovery
The pipeline is designed for graceful failure recovery:
- Vision failures skip to Audio (with empty text bubbles)
- Audio failures continue to Art
- Art failures prevent rendering
- Individual phase failures are logged but don't crash the entire pipeline

## Contributing Guidelines

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
- Follow the installation instructions above
- Use the provided test suite for validation
- Ensure code follows existing patterns and includes type hints
- Update documentation for any new features

### Code Standards
- Use Python 3.8+ compatible syntax
- Include docstrings for all functions and classes
- Follow PEP 8 style guidelines
- Add unit tests for new functionality

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

For detailed architecture information, see [`plans/architecture_plan.md`](plans/architecture_plan.md).