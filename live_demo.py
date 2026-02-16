import gradio as gr
from code.logic import process_video

interface = gr.Interface(
    fn=process_video,
    inputs=gr.Video(label="Upload or Drag Video Here"),
    outputs=gr.Video(label="Segmented Output"),
    title="Video Segmentation Interface",
    description="Drag a video file below to generate a segmented version."
)

if __name__ == "__main__":
    interface.launch()
