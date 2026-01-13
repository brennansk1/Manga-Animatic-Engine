import streamlit as st
import os
import json
from pathlib import Path

from src.utils.logger import get_logger, ConfigurationError

# Load system config
CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "config.json"
try:
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
except FileNotFoundError as e:
    st.error(f"Config file not found: {CONFIG_PATH}")
    raise ConfigurationError(f"Config file not found: {CONFIG_PATH}") from e
except json.JSONDecodeError as e:
    st.error(f"Invalid JSON in config: {CONFIG_PATH}")
    raise ConfigurationError(f"Invalid JSON in config: {CONFIG_PATH}") from e

MANGA_LIBRARY = Path(__file__).parent.parent.parent / config["paths"]["manga_library"]
PROJECT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "project_config.json"

logger = get_logger(__name__)

def main():
    st.title("Nano Banana Cockpit")
    st.sidebar.title("Navigation")

    # Initialize session state
    if "selected_manga" not in st.session_state:
        st.session_state.selected_manga = None
    if "character_clusters" not in st.session_state:
        st.session_state.character_clusters = {}
    if "atmospherics" not in st.session_state:
        st.session_state.atmospherics = []
    if "render_settings" not in st.session_state:
        st.session_state.render_settings = {
            "duration_per_panel": 3.0,
            "parallax_speed_bg": 0.1,
            "parallax_speed_fg": 0.3
        }

    # Sidebar navigation
    page = st.sidebar.radio("Go to", ["Library", "Casting Director", "Wardrobe", "Depth Editor", "Generate Config"])

    if page == "Library":
        library_browser()
    elif page == "Casting Director":
        casting_director()
    elif page == "Wardrobe":
        wardrobe()
    elif page == "Depth Editor":
        depth_editor()
    elif page == "Generate Config":
        generate_config()

@st.cache_data
def list_manga_files():
    if MANGA_LIBRARY.exists():
        return [f for f in MANGA_LIBRARY.iterdir() if f.is_file() and f.suffix.lower() in ['.cbz', '.zip', '.pdf']]
    return []

def library_browser():
    st.header("Local Library Browser")
    manga_files = list_manga_files()
    if not manga_files:
        st.warning("No manga files found in library.")
        return

    selected = st.selectbox("Select Manga", [str(f.name) for f in manga_files])
    if selected:
        st.session_state.selected_manga = str(MANGA_LIBRARY / selected)
        st.success(f"Selected: {selected}")

def casting_director():
    st.header("The Casting Director")
    st.subheader("Face Clustering and Voice Assignment")

    # Mock face clusters (in real implementation, this would come from vision module)
    mock_clusters = ["Cluster 1", "Cluster 2", "Cluster 3"]
    for cluster in mock_clusters:
        if cluster not in st.session_state.character_clusters:
            st.session_state.character_clusters[cluster] = {
                "name": f"Character {cluster.split()[-1]}",
                "voice_model": None,
                "colors": {"hair": "#000000", "skin": "#F5D0A9", "outfit": "#FFFFFF"},
                "golden_reference_panel": 1
            }

    # Voice models from config
    voice_path = Path(__file__).parent.parent.parent / config["models"]["rvc"]["path"]
    if voice_path.exists():
        voices = [f.name for f in voice_path.iterdir() if f.is_dir()]
    else:
        voices = ["Voice_01", "Voice_02"]  # Mock

    for cluster, data in st.session_state.character_clusters.items():
        st.subheader(f"Cluster: {cluster}")
        data["name"] = st.text_input(f"Name for {cluster}", value=data["name"], key=f"name_{cluster}")
        data["voice_model"] = st.selectbox(f"Voice for {cluster}", voices, index=voices.index(data["voice_model"]) if data["voice_model"] in voices else 0, key=f"voice_{cluster}")
        data["golden_reference_panel"] = st.number_input(f"Golden Reference Panel for {cluster}", min_value=1, value=data["golden_reference_panel"], key=f"ref_{cluster}")

def wardrobe():
    st.header("The Wardrobe")
    st.subheader("Consistency Control with Hex Codes")

    for cluster, data in st.session_state.character_clusters.items():
        st.subheader(f"Colors for {data['name']} ({cluster})")
        col1, col2, col3 = st.columns(3)
        with col1:
            data["colors"]["hair"] = st.color_picker(f"Hair for {cluster}", value=data["colors"]["hair"], key=f"hair_{cluster}")
        with col2:
            data["colors"]["skin"] = st.color_picker(f"Skin for {cluster}", value=data["colors"]["skin"], key=f"skin_{cluster}")
        with col3:
            data["colors"]["outfit"] = st.color_picker(f"Outfit for {cluster}", value=data["colors"]["outfit"], key=f"outfit_{cluster}")

def depth_editor():
    st.header("Depth Editor")
    st.subheader("Inspect and Edit Cutout Masks")

    # Mock panels
    panels = [f"Panel {i+1}" for i in range(5)]
    selected_panel = st.selectbox("Select Panel", panels)

    toggle = st.checkbox("Toggle Mask View", key="mask_toggle")
    if toggle:
        st.info("Mask view enabled. (Brush tool simulation: In full implementation, use drawable canvas)")
        # Placeholder for brush tool
        st.text("Brush Tool: Click to edit mask (simulated)")
        if st.button("Apply Brush Edits"):
            st.success("Mask edited (simulated)")
    else:
        st.image("https://via.placeholder.com/400x300?text=Panel+Image", caption=selected_panel)

def generate_config():
    st.header("Generate Project Configuration")

    # Atmospherics
    atmos_path = Path(__file__).parent.parent.parent / "assets" / "atmospherics"
    if atmos_path.exists():
        available_atmos = [f.name for f in atmos_path.iterdir() if f.suffix == '.mp4']
    else:
        available_atmos = ["rain.mp4", "dust.mp4"]  # Mock

    st.session_state.atmospherics = st.multiselect("Select Atmospherics", available_atmos, default=st.session_state.atmospherics)

    # Render settings
    st.subheader("Render Settings")
    st.session_state.render_settings["duration_per_panel"] = st.slider("Duration per Panel (s)", 1.0, 10.0, st.session_state.render_settings["duration_per_panel"])
    st.session_state.render_settings["parallax_speed_bg"] = st.slider("Parallax Speed BG", 0.0, 1.0, st.session_state.render_settings["parallax_speed_bg"])
    st.session_state.render_settings["parallax_speed_fg"] = st.slider("Parallax Speed FG", 0.0, 1.0, st.session_state.render_settings["parallax_speed_fg"])

    if st.button("Generate and Save Config"):
        if not st.session_state.selected_manga:
            st.error("Please select a manga from the Library.")
            return

        project_config = {
            "manga_path": st.session_state.selected_manga,
            "character_clusters": st.session_state.character_clusters,
            "atmospherics": st.session_state.atmospherics,
            "render_settings": st.session_state.render_settings
        }

        try:
            with open(PROJECT_CONFIG_PATH, "w") as f:
                json.dump(project_config, f, indent=4)
            logger.info(f"Project config saved: {PROJECT_CONFIG_PATH}")
            st.success(f"Project config saved to {PROJECT_CONFIG_PATH}")
        except Exception as e:
            logger.error(f"Failed to save project config: {e}")
            st.error(f"Failed to save config: {e}")

if __name__ == "__main__":
    main()