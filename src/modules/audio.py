import json
import os
from pathlib import Path
import torch
from piper.voice import PiperVoice
from rvc_python.infer import RVCInference
from audioldm import AudioLDM
import numpy as np
import soundfile as sf
from pydub import AudioSegment
import re

from src.utils.logger import get_logger, ModelLoadError, FileProcessingError, ConfigurationError, ResourceExhaustionError

# Load system config
CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "config.json"
try:
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
except FileNotFoundError as e:
    raise ConfigurationError(f"Config file not found: {CONFIG_PATH}") from e
except json.JSONDecodeError as e:
    raise ConfigurationError(f"Invalid JSON in config: {CONFIG_PATH}") from e

PROJECT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "project_config.json"

class AudioProcessor:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.logger.info("Initializing AudioProcessor")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")

        # Load models
        try:
            self.piper_voice = self.load_piper()
            self.rvc_infer = self.load_rvc()
            self.audioldm = self.load_audioldm()
            self.logger.info("All audio models loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load audio models: {e}")
            raise

        # Output dir
        self.output_dir = Path(__file__).parent.parent.parent / "output" / "audio"
        try:
            self.output_dir.mkdir(exist_ok=True)
            self.logger.info(f"Output directory ready: {self.output_dir}")
        except Exception as e:
            self.logger.error(f"Failed to create output directory: {e}")
            raise

    def load_piper(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["piper_tts"]["path"]
            voice_path = model_path / "en_US-lessac-medium.onnx"
            if not voice_path.exists():
                raise ModelLoadError(f"Piper voice model not found: {voice_path}")
            voice = PiperVoice.load(str(voice_path))
            self.logger.info("Piper TTS model loaded successfully")
            return voice
        except Exception as e:
            self.logger.error(f"Failed to load Piper model: {e}")
            raise ModelLoadError(f"Piper model load failed: {e}") from e

    def load_rvc(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["rvc"]["path"]
            model_file = model_path / "model.pth"
            if not model_file.exists():
                raise ModelLoadError(f"RVC model file not found: {model_file}")
            rvc = RVCInference(device=self.device, model_path=str(model_file))
            self.logger.info("RVC model loaded successfully")
            return rvc
        except Exception as e:
            self.logger.error(f"Failed to load RVC model: {e}")
            raise ModelLoadError(f"RVC model load failed: {e}") from e

    def load_audioldm(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["audioldm"]["path"]
            if not model_path.exists():
                raise ModelLoadError(f"AudioLDM model path not found: {model_path}")
            audioldm = AudioLDM.from_pretrained(str(model_path))
            self.logger.info("AudioLDM model loaded successfully")
            return audioldm
        except Exception as e:
            self.logger.error(f"Failed to load AudioLDM model: {e}")
            raise ModelLoadError(f"AudioLDM model load failed: {e}") from e

    def diarize_texts(self, text_bubbles, character_clusters):
        """Map text bubbles to character clusters"""
        # Simple mapping: assume texts are in order and assign to clusters sequentially
        # In real implementation, use position-based clustering
        diarized = []
        cluster_names = list(character_clusters.keys())
        for i, bubble in enumerate(text_bubbles):
            cluster = cluster_names[i % len(cluster_names)]
            diarized.append({
                'text': bubble['text'],
                'cluster': cluster,
                'voice_model': character_clusters[cluster]['voice_model']
            })
        return diarized

    def synthesize_voice(self, text, voice_model):
        """Two-stage synthesis: Piper TTS + RVC"""
        self.logger.debug(f"Synthesizing voice for text: {text[:50]}...")
        try:
            # Stage 1: Piper TTS for neutral audio
            audio_data = self.piper_voice.synthesize(text, "en")
            self.logger.debug("Piper TTS synthesis completed")
        except Exception as e:
            self.logger.error(f"Piper TTS synthesis failed: {e}")
            raise ResourceExhaustionError(f"Piper TTS error: {e}") from e

        # Stage 2: RVC for character voice
        if voice_model:
            try:
                # Load voice model
                self.rvc_infer.load_model(voice_model)
                converted_audio = self.rvc_infer.infer(audio_data)
                self.logger.debug("RVC voice conversion completed")
                return converted_audio
            except Exception as e:
                self.logger.error(f"RVC inference failed: {e}")
                raise ResourceExhaustionError(f"RVC inference error: {e}") from e
        return audio_data

    def inject_sfx(self, text):
        """Detect SFX words and generate sounds"""
        self.logger.debug("Checking for SFX in text")
        sfx_patterns = {
            r'\bBOOM\b': 'explosion',
            r'\bBANG\b': 'gunshot',
            # Add more
        }
        sfx_audio = None
        for pattern, sfx_type in sfx_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                try:
                    # Generate SFX with AudioLDM
                    sfx_audio = self.audioldm.generate(f"sound of {sfx_type}", duration=1.0)
                    self.logger.debug(f"Generated SFX: {sfx_type}")
                    break
                except Exception as e:
                    self.logger.warning(f"Failed to generate SFX {sfx_type}: {e}")
        return sfx_audio

    def apply_ducking(self, bgm_audio, voice_audio, duck_db=-12):
        """Lower BGM volume during voice playback"""
        # Assume bgm_audio and voice_audio are AudioSegment or numpy
        # For simplicity, assume numpy arrays
        if isinstance(bgm_audio, np.ndarray) and isinstance(voice_audio, np.ndarray):
            # Simple ducking: reduce bgm where voice is present
            voice_energy = np.abs(voice_audio).mean()
            if voice_energy > 0.01:  # threshold
                bgm_ducked = bgm_audio * (10 ** (duck_db / 20))
            else:
                bgm_ducked = bgm_audio
            return bgm_ducked
        return bgm_audio

    def process_text_bubbles(self, text_bubbles, bgm_audio=None):
        """Process text bubbles to generate audio"""
        self.logger.info("Processing text bubbles for audio generation")
        try:
            with open(PROJECT_CONFIG_PATH, "r") as f:
                project_config = json.load(f)
        except FileNotFoundError as e:
            raise ConfigurationError(f"Project config not found: {PROJECT_CONFIG_PATH}") from e
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}") from e

        character_clusters = project_config.get("character_clusters", {})

        diarized_texts = self.diarize_texts(text_bubbles, character_clusters)

        combined_audio = None
        for i, item in enumerate(diarized_texts):
            try:
                text = item['text']
                voice_model = item['voice_model']

                # Synthesize voice
                voice_audio = self.synthesize_voice(text, voice_model)

                # Inject SFX
                sfx_audio = self.inject_sfx(text)
                if sfx_audio is not None:
                    # Mix voice and SFX
                    voice_audio = self.mix_audio(voice_audio, sfx_audio)

                # Apply ducking to BGM
                if bgm_audio is not None:
                    bgm_ducked = self.apply_ducking(bgm_audio, voice_audio)
                else:
                    bgm_ducked = None

                # Save individual audio
                output_path = self.output_dir / f"voice_{i}.wav"
                try:
                    sf.write(str(output_path), voice_audio, 22050)  # Assume sample rate
                    self.logger.debug(f"Saved voice audio: {output_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save audio file {output_path}: {e}")
                    continue

                # Combine with previous
                if combined_audio is None:
                    combined_audio = voice_audio
                else:
                    combined_audio = np.concatenate([combined_audio, voice_audio])

                # Flush VRAM
                try:
                    torch.cuda.empty_cache()
                except Exception as e:
                    self.logger.warning(f"Failed to flush VRAM: {e}")
            except Exception as e:
                self.logger.error(f"Failed to process text bubble {i}: {e}")
                continue

        # Save combined
        if combined_audio is not None:
            combined_path = self.output_dir / "combined_voices.wav"
            try:
                sf.write(str(combined_path), combined_audio, 22050)
                self.logger.info(f"Combined audio saved: {combined_path}")
                return str(combined_path)
            except Exception as e:
                self.logger.error(f"Failed to save combined audio: {e}")
                raise FileProcessingError(f"Combined audio save failed: {e}") from e
        else:
            self.logger.warning("No audio generated")
            return None

    def mix_audio(self, audio1, audio2):
        """Mix two audio arrays"""
        # Simple mix
        return (audio1 + audio2) / 2

    def process(self, text_bubbles, bgm_audio=None):
        """Main process method for pipeline integration"""
        return self.process_text_bubbles(text_bubbles, bgm_audio)