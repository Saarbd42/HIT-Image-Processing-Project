import os
import sys
import tempfile
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from modules import visualization
from modules import classifiers_imp1

model_path = os.path.join(BASE_DIR, "models", "FINAL_xgb_full_data.pkl")
final_model = classifiers_imp1.ModernClassifier.load(model_path)

def run_segmentation(video_path):
    # 2. TEMP FILE: Create a unique temporary file path for the output video
    # Gradio handles the cleanup of these files automatically
    temp_dir = tempfile.gettempdir()
    output_video_path = os.path.join(temp_dir, "segmented_output.mp4")

    my_colors = {
        'squats': (0, 0, 255),
        'pushups': (255, 0, 0),
        'situps': (0, 255, 0),
    }

    # 3. PASS FILE PATH: Ensure visualize_triple_view receives a FILE path, not a FOLDER
    visualization.visualize_triple_view(
        video_path=video_path,
        model=final_model,
        output_path=output_video_path,  # Now points to a .mp4 file
        block_size=(5, 5, 5),
        activity_threshold=2.0,
        colors=my_colors,
        target_height=360,
        include_motion_context=True
    )

    return output_video_path


def process_video(input_video):
    # input_video is a path string provided by Gradio
    if not input_video:
        return None

    return run_segmentation(input_video)