import json
import logging
from pathlib import Path
from src.modules.vision import VisionProcessor
from src.modules.audio import AudioProcessor
from src.modules.art_engine import ArtEngine
from src.modules.compositor import Compositor
from src.utils.memory import flush_vram
from src.utils.logger import get_logger, ConfigurationError, NanoBananaError

# Load system config
CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.json"
try:
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
except FileNotFoundError as e:
    raise ConfigurationError(f"Config file not found: {CONFIG_PATH}") from e
except json.JSONDecodeError as e:
    raise ConfigurationError(f"Invalid JSON in config: {CONFIG_PATH}") from e

PROJECT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "project_config.json"

class MangaVideoPipeline:
    def __init__(self):
        self.logger = get_logger(__name__)

    def run_pipeline(self):
        """
        Orchestrates the sequential state machine pipeline:
        Phase 1: Vision (Segmentation & Layer Extraction)
        Phase 2: Audio (Voice Synthesis & SFX)
        Phase 3: Art (Colorization & Consistency)
        Phase 4: Render (Composition & Final Video)
        """
        self.logger.info("Starting Manga Video Pipeline")

        # Load project config
        try:
            with open(PROJECT_CONFIG_PATH, "r") as f:
                project_config = json.load(f)
        except FileNotFoundError as e:
            self.logger.error(f"Project config not found: {PROJECT_CONFIG_PATH}")
            raise ConfigurationError(f"Project config not found: {PROJECT_CONFIG_PATH}") from e
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}")
            raise ConfigurationError(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}") from e

        text_bubbles = []

        # Phase 1: Vision
        try:
            self.logger.info("Phase 1: Starting Vision Processing")
            vision_processor = VisionProcessor()
            vision_processor.process()
            flush_vram()
            self.logger.info("Phase 1: Vision Processing Complete")
        except NanoBananaError as e:
            self.logger.error(f"Phase 1 failed: {e}")
            self.logger.warning("Skipping Phase 2 (Audio) due to Vision failure")
            text_bubbles = []  # Proceed with empty
        except Exception as e:
            self.logger.error(f"Unexpected error in Phase 1: {e}")
            raise

        # Extract text bubbles for Audio phase (assuming vision saves them)
        if not text_bubbles:
            text_bubbles_path = Path(__file__).parent.parent / "output" / "ocr_texts.json"
            try:
                if text_bubbles_path.exists():
                    with open(text_bubbles_path, "r") as f:
                        text_bubbles = json.load(f)
                else:
                    text_bubbles = []
                    self.logger.warning("No OCR texts found, proceeding with empty text bubbles")
            except Exception as e:
                self.logger.warning(f"Failed to load OCR texts: {e}")
                text_bubbles = []

        # Phase 2: Audio
        try:
            self.logger.info("Phase 2: Starting Audio Processing")
            audio_processor = AudioProcessor()
            audio_processor.process(text_bubbles)
            flush_vram()
            self.logger.info("Phase 2: Audio Processing Complete")
        except NanoBananaError as e:
            self.logger.error(f"Phase 2 failed: {e}")
            self.logger.warning("Continuing to Phase 3 despite Audio failure")
        except Exception as e:
            self.logger.error(f"Unexpected error in Phase 2: {e}")
            raise

        # Phase 3: Art
        try:
            self.logger.info("Phase 3: Starting Art Processing")
            art_engine = ArtEngine()
            art_engine.process()
            flush_vram()
            self.logger.info("Phase 3: Art Processing Complete")
        except NanoBananaError as e:
            self.logger.error(f"Phase 3 failed: {e}")
            self.logger.warning("Skipping Phase 4 (Render) due to Art failure")
            return  # Cannot render without art
        except Exception as e:
            self.logger.error(f"Unexpected error in Phase 3: {e}")
            raise

        # Phase 4: Render
        try:
            self.logger.info("Phase 4: Starting Render Processing")
            compositor = Compositor()
            compositor.process()
            # No flush needed for CPU phase
            self.logger.info("Phase 4: Render Processing Complete")
        except NanoBananaError as e:
            self.logger.error(f"Phase 4 failed: {e}")
        except Exception as e:
            self.logger.error(f"Unexpected error in Phase 4: {e}")
            raise

        self.logger.info("Manga Video Pipeline Complete")

if __name__ == "__main__":
    pipeline = MangaVideoPipeline()
    pipeline.run_pipeline()