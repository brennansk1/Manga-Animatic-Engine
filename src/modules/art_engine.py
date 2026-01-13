import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, AutoencoderKL
from controlnet_aux import LineartDetector
from skimage import exposure
from PIL import Image
import pytesseract
from realesrgan import RealESRGANer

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

# Load face cascade for detection
try:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise FileProcessingError("Failed to load Haar cascade for face detection")
except Exception as e:
    raise FileProcessingError(f"Face cascade load failed: {e}") from e

class ArtEngine:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.logger.info("Initializing ArtEngine")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")

        # Load models
        try:
            self.controlnet = self.load_controlnet_lineart()
            self.sdxl_pipeline = self.load_sdxl_turbo()
            self.lineart_detector = LineartDetector.from_pretrained("lllyasviel/Annotators")
            self.esrgan_model = self.load_real_esrgan()
            self.logger.info("All art models loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load art models: {e}")
            raise

    def load_sdxl_turbo(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["sdxl_turbo"]["path"]
            if not model_path.exists():
                raise ModelLoadError(f"SDXL Turbo model path not found: {model_path}")
            pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
                str(model_path),
                controlnet=self.controlnet,
                torch_dtype=torch.float16 if config["models"]["sdxl_turbo"].get("quantized", False) else torch.float32,
                variant="fp16" if config["models"]["sdxl_turbo"].get("quantized", False) else None,
            )
            pipeline.to(self.device)
            self.logger.info("SDXL Turbo pipeline loaded successfully")
            return pipeline
        except Exception as e:
            self.logger.error(f"Failed to load SDXL Turbo: {e}")
            raise ModelLoadError(f"SDXL Turbo load failed: {e}") from e

    def load_controlnet_lineart(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["controlnet_lineart"]["path"]
            if not model_path.exists():
                raise ModelLoadError(f"ControlNet Lineart model path not found: {model_path}")
            controlnet = ControlNetModel.from_pretrained(str(model_path), torch_dtype=torch.float16)
            controlnet.to(self.device)
            self.logger.info("ControlNet Lineart loaded successfully")
            return controlnet
        except Exception as e:
            self.logger.error(f"Failed to load ControlNet Lineart: {e}")
            raise ModelLoadError(f"ControlNet Lineart load failed: {e}") from e

    def load_real_esrgan(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["real_esrgan"]["path"]
            model_file = model_path / "RealESRGAN_x4plus.pth"
            if not model_file.exists():
                raise ModelLoadError(f"Real-ESRGAN model file not found: {model_file}")
            model = RealESRGANer(
                scale=config["models"]["real_esrgan"]["scale"],
                model_path=str(model_file),
                model=None,
                tile=0,
                tile_pad=10,
                pre_pad=0,
                half=True if torch.cuda.is_available() else False,
                device=self.device
            )
            self.logger.info("Real-ESRGAN loaded successfully")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load Real-ESRGAN: {e}")
            raise ModelLoadError(f"Real-ESRGAN load failed: {e}") from e

    def golden_reference_protocol(self, layers):
        """Identify clearest close-up for facial consistency"""
        # Find the layer with the clearest face close-up
        best_face_layer = None
        best_score = 0
        for layer_path in layers:
            img = cv2.imread(str(layer_path))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) > 0:
                # Score based on face size (area)
                face_areas = [w * h for (x, y, w, h) in faces]
                score = max(face_areas)
                if score > best_score:
                    best_score = score
                    best_face_layer = layer_path
        return best_face_layer

    def apply_ip_adapter_faceid(self, image, reference_face):
        """Use IP-Adapter-FaceID for facial consistency"""
        # Placeholder: Assume IP-Adapter is integrated
        # In practice, load IP-Adapter model and apply
        return image  # TODO: Implement IP-Adapter-FaceID

    def color_with_sdxl_turbo(self, lineart_image, prompt, control_image):
        """Color using SDXL Turbo with ControlNet"""
        self.logger.debug(f"Coloring with prompt: {prompt[:50]}...")
        try:
            # Generate lineart
            lineart = self.lineart_detector(control_image)
            self.logger.debug("Lineart generated")
        except Exception as e:
            self.logger.error(f"Lineart detection failed: {e}")
            raise ResourceExhaustionError(f"Lineart detection error: {e}") from e

        try:
            # Use ControlNet pipeline
            result = self.sdxl_pipeline(
                prompt=prompt,
                image=lineart_image,
                control_image=lineart,
                controlnet_conditioning_scale=config["models"]["controlnet_lineart"]["strength"],
                num_inference_steps=20,  # Adjust as needed
            ).images[0]
            self.logger.debug("SDXL coloring completed")
            return result
        except Exception as e:
            self.logger.error(f"SDXL pipeline failed: {e}")
            raise ResourceExhaustionError(f"SDXL pipeline error: {e}") from e

    def palette_enforcer(self, image, reference_image):
        """Histogram matching to enforce palette"""
        # Convert to numpy
        img_array = np.array(image)
        ref_array = np.array(reference_image)

        # Match histograms
        matched = exposure.match_histograms(img_array, ref_array, multichannel=True)
        return Image.fromarray(matched.astype(np.uint8))

    def generate_prompt(self, ocr_text, region):
        """Context-aware prompt engineering"""
        base_prompt = "high quality manga style coloring"
        if region == "fg":
            prompt = f"{base_prompt}, foreground character, detailed face and outfit, {ocr_text}"
        elif region == "bg":
            prompt = f"{base_prompt}, background scene, atmospheric, {ocr_text}"
        else:
            prompt = f"{base_prompt}, {ocr_text}"
        return prompt

    def upscale_with_esrgan(self, image):
        """Upscale to 4K using Real-ESRGAN"""
        self.logger.debug("Upscaling with Real-ESRGAN")
        try:
            img_array = np.array(image)
            output, _ = self.esrgan_model.enhance(img_array)
            self.logger.debug("Upscaling completed")
            return Image.fromarray(output)
        except Exception as e:
            self.logger.error(f"Real-ESRGAN upscaling failed: {e}")
            raise ResourceExhaustionError(f"Real-ESRGAN error: {e}") from e

    def process_layer(self, layer_path, ocr_texts, reference_face):
        """Process a single layer"""
        self.logger.info(f"Processing layer: {layer_path}")
        try:
            img = Image.open(layer_path)
        except Exception as e:
            self.logger.error(f"Failed to open layer image {layer_path}: {e}")
            raise FileProcessingError(f"Image open failed: {layer_path}") from e

        # Determine region (fg or bg based on filename)
        if "fg" in str(layer_path):
            region = "fg"
        elif "bg" in str(layer_path):
            region = "bg"
        else:
            region = "other"

        # OCR text for this layer (placeholder: assume from vision)
        ocr_text = " ".join([t['text'] for t in ocr_texts if self.box_in_layer(t['box'], layer_path)])  # TODO: Implement box_in_layer

        prompt = self.generate_prompt(ocr_text, region)

        # Apply coloring
        colored = self.color_with_sdxl_turbo(img, prompt, img)

        # Apply facial consistency if fg
        if region == "fg" and reference_face:
            try:
                colored = self.apply_ip_adapter_faceid(colored, reference_face)
            except Exception as e:
                self.logger.warning(f"IP-Adapter failed for {layer_path}: {e}")

        # Palette enforcer
        if reference_face:
            try:
                ref_img = Image.open(reference_face)
                colored = self.palette_enforcer(colored, ref_img)
            except Exception as e:
                self.logger.warning(f"Palette enforcer failed for {layer_path}: {e}")

        # Upscale
        upscaled = self.upscale_with_esrgan(colored)

        return upscaled

    def box_in_layer(self, box, layer_path):
        """Placeholder: Check if OCR box is in layer"""
        return True  # TODO: Implement properly

    def process(self):
        """Main processing function"""
        self.logger.info("Starting art processing")
        try:
            with open(PROJECT_CONFIG_PATH, "r") as f:
                project_config = json.load(f)
        except FileNotFoundError as e:
            raise ConfigurationError(f"Project config not found: {PROJECT_CONFIG_PATH}") from e
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}") from e

        layers_dir = Path(__file__).parent.parent.parent / "output" / "layers"
        colored_dir = Path(__file__).parent.parent.parent / "output" / "colored_layers"
        try:
            colored_dir.mkdir(exist_ok=True)
        except Exception as e:
            self.logger.error(f"Failed to create colored layers directory: {e}")
            raise

        # Get all layer files
        layer_files = list(layers_dir.glob("*.png"))
        if not layer_files:
            self.logger.warning("No layer files found")
            return

        # Golden reference
        reference_face = self.golden_reference_protocol(layer_files)

        # Load OCR texts from vision output
        ocr_file = Path(__file__).parent.parent.parent / "output" / "ocr_texts.json"
        if ocr_file.exists():
            try:
                with open(ocr_file, "r") as f:
                    ocr_texts = json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load OCR texts: {e}")
                ocr_texts = []
        else:
            ocr_texts = []

        for layer_path in layer_files:
            try:
                colored_img = self.process_layer(layer_path, ocr_texts, reference_face)

                # Save
                output_path = colored_dir / f"colored_{layer_path.name}"
                colored_img.save(output_path)
                self.logger.debug(f"Saved colored layer: {output_path}")
            except Exception as e:
                self.logger.error(f"Failed to process layer {layer_path}: {e}")
                continue

            # Flush VRAM
            try:
                torch.cuda.empty_cache()
            except Exception as e:
                self.logger.warning(f"Failed to flush VRAM: {e}")

        self.logger.info("Art processing completed")