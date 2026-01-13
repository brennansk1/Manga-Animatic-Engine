import json
import os
from pathlib import Path
import numpy as np
import cv2
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, AudioFileClip, concatenate_audioclips
from moviepy.video.fx import resize, speedx
import math

from src.utils.logger import get_logger, ConfigurationError, FileProcessingError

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

class Compositor:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.logger.info("Initializing Compositor")

        self.output_dir = Path(__file__).parent.parent.parent / config["paths"]["output_dir"]
        self.final_output = self.output_dir / "final_episode.mp4"
        self.logger.info(f"Output directory: {self.output_dir}")

    def load_project_config(self):
        try:
            with open(PROJECT_CONFIG_PATH, "r") as f:
                return json.load(f)
        except FileNotFoundError as e:
            raise ConfigurationError(f"Project config not found: {PROJECT_CONFIG_PATH}") from e
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}") from e

    def get_colored_layers(self):
        colored_dir = self.output_dir / "colored_layers"
        layers = {}
        for file in colored_dir.glob("*.png"):
            if "fg" in file.name:
                layers["fg"] = str(file)
            elif "bg" in file.name:
                layers["bg"] = str(file)
        return layers

    def get_audio_files(self):
        audio_dir = self.output_dir / "audio"
        audio_files = {}
        for file in audio_dir.glob("*.wav"):
            if "combined_voices" in file.name:
                audio_files["voices"] = str(file)
            elif "bgm" in file.name:
                audio_files["bgm"] = str(file)
            elif "sfx" in file.name:
                audio_files["sfx"] = str(file)
        return audio_files

    def get_saliency_map(self):
        layers_dir = self.output_dir / "layers"
        saliency_files = list(layers_dir.glob("*saliency.png"))
        return str(saliency_files[0]) if saliency_files else None

    def create_parallax_clip(self, fg_path, bg_path, duration=10):
        self.logger.debug("Creating parallax clip")
        try:
            # Load images
            fg_clip = ImageClip(fg_path).set_duration(duration)
            bg_clip = ImageClip(bg_path).set_duration(duration)
        except Exception as e:
            self.logger.error(f"Failed to load image clips: {e}")
            raise FileProcessingError(f"Image clip load failed: {e}") from e

        # Parallax: move BG slower than FG
        def fg_position(t):
            # FG moves faster, e.g., pan left-right
            x = 100 * math.sin(t * 0.5)  # Adjust speed
            return (x, 0)

        def bg_position(t):
            # BG moves slower
            x = 50 * math.sin(t * 0.2)
            return (x, 0)

        fg_clip = fg_clip.set_position(fg_position)
        bg_clip = bg_clip.set_position(bg_position)

        # Breathing effect: sine wave scale
        def breathing_scale(t):
            scale = 1 + 0.05 * math.sin(t * 2 * math.pi / 2)  # 2 second period
            return scale

        try:
            fg_clip = fg_clip.fx(resize, lambda t: breathing_scale(t))
            bg_clip = bg_clip.fx(resize, lambda t: breathing_scale(t))
        except Exception as e:
            self.logger.warning(f"Failed to apply breathing effect: {e}")

        # Composite BG + FG
        composite = CompositeVideoClip([bg_clip, fg_clip])
        return composite

    def add_atmospherics(self, base_clip, atmospherics_path):
        # Load atmospherics MP4
        atmos_clip = VideoFileClip(atmospherics_path).set_duration(base_clip.duration).loop()

        # Screen blend mode: simulate by compositing with lighten or custom
        # MoviePy doesn't have screen blend directly, approximate with CompositeVideoClip
        # For simplicity, overlay with opacity
        atmos_clip = atmos_clip.set_opacity(0.3)
        composite = CompositeVideoClip([base_clip, atmos_clip])
        return composite

    def apply_camera_pans(self, clip, saliency_path):
        if not saliency_path:
            return clip

        # Load saliency
        saliency = cv2.imread(saliency_path, cv2.IMREAD_GRAYSCALE)
        h, w = saliency.shape

        # Find high saliency points
        max_loc = cv2.minMaxLoc(saliency)[3]  # max location

        # Pan to that location over time
        def pan_position(t):
            # Linear pan to saliency center
            target_x = max_loc[0] - w/2
            target_y = max_loc[1] - h/2
            x = target_x * (t / clip.duration)
            y = target_y * (t / clip.duration)
            return (x, y)

        clip = clip.set_position(pan_position)
        return clip

    def combine_audio(self, audio_files):
        clips = []
        if "voices" in audio_files:
            clips.append(AudioFileClip(audio_files["voices"]))
        if "sfx" in audio_files:
            clips.append(AudioFileClip(audio_files["sfx"]))
        if "bgm" in audio_files:
            bgm = AudioFileClip(audio_files["bgm"]).loop(duration=sum(c.duration for c in clips) if clips else 10)
            # Apply ducking: lower BGM during voices
            if clips:
                # Simple ducking: reduce BGM volume where voices are
                bgm = bgm.fx(speedx, 1).set_volume(lambda t: 0.5 if any(c.duration > t for c in clips[:-1]) else 1.0)  # Placeholder
            clips.append(bgm)

        if clips:
            combined = concatenate_audioclips(clips)
            return combined
        return None

    def render_final_video(self, video_clip, audio_clip):
        self.logger.info("Rendering final video")
        try:
            if audio_clip:
                video_clip = video_clip.set_audio(audio_clip)
            video_clip.write_videofile(str(self.final_output), fps=24, codec="libx264", audio_codec="aac")
            self.logger.info(f"Final video saved: {self.final_output}")
        except Exception as e:
            self.logger.error(f"Failed to render final video: {e}")
            raise FileProcessingError(f"Video rendering failed: {e}") from e

    def process(self):
        self.logger.info("Starting compositing process")
        try:
            project_config = self.load_project_config()

            # Get inputs
            layers = self.get_colored_layers()
            if not layers.get("fg") or not layers.get("bg"):
                self.logger.error("Missing foreground or background layers")
                raise FileProcessingError("Required layers not found")

            audio_files = self.get_audio_files()
            saliency_path = self.get_saliency_map()

            # Assume atmospherics in assets
            atmospherics_dir = Path(__file__).parent.parent.parent / "assets" / "atmospherics"
            rain_mp4 = atmospherics_dir / "rain.mp4"  # Assume exists

            # Create parallax clip
            duration = project_config.get("episode_duration", 10)
            parallax_clip = self.create_parallax_clip(layers["fg"], layers["bg"], duration)

            # Add atmospherics
            if rain_mp4.exists():
                try:
                    parallax_clip = self.add_atmospherics(parallax_clip, str(rain_mp4))
                except Exception as e:
                    self.logger.warning(f"Failed to add atmospherics: {e}")
            else:
                self.logger.warning("Atmospherics file not found")

            # Apply camera pans
            try:
                parallax_clip = self.apply_camera_pans(parallax_clip, saliency_path)
            except Exception as e:
                self.logger.warning(f"Failed to apply camera pans: {e}")

            # Combine audio
            try:
                combined_audio = self.combine_audio(audio_files)
            except Exception as e:
                self.logger.warning(f"Failed to combine audio: {e}")
                combined_audio = None

            # Render final
            self.render_final_video(parallax_clip, combined_audio)
            self.logger.info("Compositing process completed")
        except Exception as e:
            self.logger.error(f"Compositing process failed: {e}")
            raise