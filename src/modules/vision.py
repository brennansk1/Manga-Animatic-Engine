import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from segment_anything import SamPredictor, sam_model_registry
from lama_cleaner.model_manager import ModelManager as LaMaModelManager
from lama_cleaner.schema import Config as LaMaConfig
import networkx as nx
from PIL import Image
import zipfile
import pytesseract
import fitz  # PyMuPDF
import io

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

class VisionProcessor:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.logger.info("Initializing VisionProcessor")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Using device: {self.device}")

        # Load models
        try:
            self.yolo_model = self.load_yolo()
            self.sam_predictor = self.load_sam()
            self.lama_model = self.load_lama()
            self.logger.info("All models loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load models: {e}")
            raise

        # Saliency
        try:
            self.saliency = cv2.saliency.StaticSaliencyFineGrained_create()
            self.logger.info("Saliency detector initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize saliency detector: {e}")
            raise

    def load_yolo(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["yolov11_seg"]["path"]
            model_file = model_path / "yolov11s-seg.pt"
            if not model_file.exists():
                raise ModelLoadError(f"YOLO model file not found: {model_file}")
            model = YOLO(str(model_file))
            model.to(self.device)
            self.logger.info("YOLO model loaded successfully")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load YOLO model: {e}")
            raise ModelLoadError(f"YOLO model load failed: {e}") from e

    def load_sam(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["sam"]["path"]
            checkpoint = model_path / "sam_vit_h_4b8939.pth"
            if not checkpoint.exists():
                raise ModelLoadError(f"SAM checkpoint not found: {checkpoint}")
            sam = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
            sam.to(self.device)
            predictor = SamPredictor(sam)
            self.logger.info("SAM model loaded successfully")
            return predictor
        except Exception as e:
            self.logger.error(f"Failed to load SAM model: {e}")
            raise ModelLoadError(f"SAM model load failed: {e}") from e

    def load_lama(self):
        try:
            model_path = Path(__file__).parent.parent.parent / config["models"]["lama"]["path"]
            if not model_path.exists():
                raise ModelLoadError(f"LaMa model path not found: {model_path}")
            model = LaMaModelManager(name="lama", device=self.device)
            model.load_model(str(model_path))
            self.logger.info("LaMa model loaded successfully")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load LaMa model: {e}")
            raise ModelLoadError(f"LaMa model load failed: {e}") from e

    def extract_pages(self, manga_path):
        """Extract pages from manga file (CBZ/ZIP/PDF)"""
        self.logger.info(f"Extracting pages from: {manga_path}")
        pages = []
        manga_path = Path(manga_path)
        try:
            if not manga_path.exists():
                raise FileProcessingError(f"Manga path does not exist: {manga_path}")

            if manga_path.suffix.lower() in ['.cbz', '.zip']:
                try:
                    with zipfile.ZipFile(manga_path, 'r') as zip_ref:
                        for file in zip_ref.namelist():
                            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                try:
                                    with zip_ref.open(file) as f:
                                        img = Image.open(f)
                                        pages.append(np.array(img))
                                except Exception as e:
                                    self.logger.warning(f"Failed to process image {file}: {e}")
                except zipfile.BadZipFile as e:
                    raise FileProcessingError(f"Corrupted ZIP file: {manga_path}") from e
            elif manga_path.suffix.lower() == '.pdf':
                try:
                    doc = fitz.open(str(manga_path))
                    for page_num, page in enumerate(doc):
                        try:
                            pix = page.get_pixmap()
                            img = Image.open(io.BytesIO(pix.tobytes()))
                            pages.append(np.array(img))
                        except Exception as e:
                            self.logger.warning(f"Failed to process PDF page {page_num}: {e}")
                    doc.close()
                except Exception as e:
                    raise FileProcessingError(f"Failed to process PDF: {manga_path}") from e
            else:
                # Assume directory with images
                if not manga_path.is_dir():
                    raise FileProcessingError(f"Expected directory but got: {manga_path}")
                for file in manga_path.iterdir():
                    if file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        try:
                            img = Image.open(file)
                            pages.append(np.array(img))
                        except Exception as e:
                            self.logger.warning(f"Failed to open image {file}: {e}")
        except Exception as e:
            self.logger.error(f"Error extracting pages: {e}")
            raise
        self.logger.info(f"Extracted {len(pages)} pages")
        return pages

    def segment_page(self, page_img):
        """Segment page into panels, characters, text bubbles"""
        self.logger.debug("Segmenting page with YOLO")
        try:
            results = self.yolo_model(page_img)
        except Exception as e:
            self.logger.error(f"YOLO inference failed: {e}")
            raise ResourceExhaustionError(f"YOLO model inference error: {e}") from e

        panels = []
        characters = []
        texts = []
        for result in results:
            try:
                boxes = result.boxes.xyxy.cpu().numpy()
                clss = result.boxes.cls.cpu().numpy()
                for box, cls in zip(boxes, clss):
                    if cls == 0:  # panel
                        panels.append(box)
                    elif cls == 1:  # character
                        characters.append(box)
                    elif cls == 2:  # text
                        x1, y1, x2, y2 = box.astype(int)
                        text_img = page_img[y1:y2, x1:x2]
                        try:
                            pil_img = Image.fromarray(text_img)
                            text = pytesseract.image_to_string(pil_img, lang='jpn+eng')
                            texts.append({'box': box, 'text': text.strip()})
                        except Exception as e:
                            self.logger.warning(f"OCR failed for text box: {e}")
            except Exception as e:
                self.logger.warning(f"Error processing detection result: {e}")
        self.logger.debug(f"Segmented: {len(panels)} panels, {len(characters)} characters, {len(texts)} texts")
        return panels, characters, texts

    def calculate_reading_order(self, panels):
        """Calculate reading order using DAG for right-to-left"""
        G = nx.DiGraph()
        for i, panel in enumerate(panels):
            G.add_node(i, pos=(panel[0], panel[1]))  # x, y

        # Add edges based on manga reading order (right to left, top to bottom)
        for i in range(len(panels)):
            for j in range(len(panels)):
                if i != j:
                    pi = panels[i]
                    pj = panels[j]
                    # If pj is to the right and similar y, or below
                    if pj[0] > pi[0] and abs(pj[1] - pi[1]) < (pi[3]-pi[1])/2:  # right
                        G.add_edge(j, i)  # j before i
                    elif pj[1] > pi[1] and abs(pj[0] - pi[0]) < (pi[2]-pi[0])/2:  # below
                        G.add_edge(j, i)

        # Topological sort for order
        try:
            order = list(nx.topological_sort(G))
        except nx.NetworkXError:
            order = list(range(len(panels)))  # fallback
        return order

    def separate_layers(self, page_img, characters):
        """Separate foreground and background using SAM and LaMa"""
        self.logger.debug("Separating layers with SAM and LaMa")
        try:
            self.sam_predictor.set_image(page_img)
        except Exception as e:
            self.logger.error(f"SAM set_image failed: {e}")
            raise ResourceExhaustionError(f"SAM set_image error: {e}") from e

        fg_masks = []
        for char_box in characters:
            try:
                x1, y1, x2, y2 = char_box
                input_box = np.array([x1, y1, x2, y2])
                masks, _, _ = self.sam_predictor.predict(box=input_box, multimask_output=False)
                fg_masks.append(masks[0])
            except Exception as e:
                self.logger.warning(f"SAM prediction failed for box {char_box}: {e}")

        if not fg_masks:
            self.logger.warning("No foreground masks generated")
            combined_fg = np.zeros(page_img.shape[:2], dtype=bool)
        else:
            # Combine masks
            combined_fg = np.zeros(page_img.shape[:2], dtype=bool)
            for mask in fg_masks:
                combined_fg |= mask

        # Inpaint background
        try:
            mask_img = (combined_fg * 255).astype(np.uint8)
            inpainted = self.lama_model(image=page_img, mask=mask_img)
        except Exception as e:
            self.logger.error(f"LaMa inpainting failed: {e}")
            raise ResourceExhaustionError(f"LaMa inpainting error: {e}") from e

        fg_img = cv2.bitwise_and(page_img, page_img, mask=combined_fg.astype(np.uint8))
        bg_img = inpainted

        return fg_img, bg_img

    def compute_saliency(self, img):
        """Compute saliency map"""
        success, saliency_map = self.saliency.computeSaliency(img)
        return saliency_map if success else None

    def process_page(self, page_img, page_idx):
        """Process a single page"""
        self.logger.info(f"Processing page {page_idx}")
        try:
            panels, characters, texts = self.segment_page(page_img)
            order = self.calculate_reading_order(panels)

            # For each panel in order
            for panel_idx in order:
                try:
                    panel_box = panels[panel_idx]
                    x1, y1, x2, y2 = panel_box.astype(int)
                    panel_img = page_img[y1:y2, x1:x2]

                    # Characters in this panel
                    panel_chars = [c for c in characters if self.box_in_panel(c, panel_box)]

                    fg, bg = self.separate_layers(panel_img, panel_chars)
                    saliency = self.compute_saliency(panel_img)

                    # Save layers
                    output_dir = Path(__file__).parent.parent.parent / "output" / "layers"
                    output_dir.mkdir(exist_ok=True)

                    fg_path = output_dir / f"page_{page_idx}_panel_{panel_idx}_fg.png"
                    bg_path = output_dir / f"page_{page_idx}_panel_{panel_idx}_bg.png"
                    saliency_path = output_dir / f"page_{page_idx}_panel_{panel_idx}_saliency.png"

                    cv2.imwrite(str(fg_path), fg)
                    cv2.imwrite(str(bg_path), bg)
                    if saliency is not None:
                        cv2.imwrite(str(saliency_path), (saliency * 255).astype(np.uint8))

                    self.logger.debug(f"Saved layers for page {page_idx}, panel {panel_idx}")
                except Exception as e:
                    self.logger.error(f"Failed to process panel {panel_idx} on page {page_idx}: {e}")
                    continue  # Skip this panel

            # Flush VRAM
            try:
                torch.cuda.empty_cache()
                self.logger.debug("VRAM cache flushed")
            except Exception as e:
                self.logger.warning(f"Failed to flush VRAM: {e}")
        except Exception as e:
            self.logger.error(f"Failed to process page {page_idx}: {e}")
            raise

    def box_in_panel(self, box, panel):
        """Check if box is inside panel"""
        bx1, by1, bx2, by2 = box
        px1, py1, px2, py2 = panel
        return bx1 >= px1 and by1 >= py1 and bx2 <= px2 and by2 <= py2

    def process(self):
        """Main processing function"""
        self.logger.info("Starting vision processing")
        try:
            with open(PROJECT_CONFIG_PATH, "r") as f:
                project_config = json.load(f)
        except FileNotFoundError as e:
            raise ConfigurationError(f"Project config not found: {PROJECT_CONFIG_PATH}") from e
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Invalid JSON in project config: {PROJECT_CONFIG_PATH}") from e

        manga_path = project_config.get("manga_path")
        if not manga_path:
            raise ConfigurationError("manga_path not specified in project config")

        pages = self.extract_pages(manga_path)

        for idx, page in enumerate(pages):
            self.process_page(page, idx)

        # Final flush
        try:
            torch.cuda.empty_cache()
            self.logger.info("Vision processing completed successfully")
        except Exception as e:
            self.logger.warning(f"Failed final VRAM flush: {e}")