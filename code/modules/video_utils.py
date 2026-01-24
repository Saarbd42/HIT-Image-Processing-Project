# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 16:21:33 2025

@author: meir5
"""

import cv2
import numpy as np
import os

def load_video_to_array(video_path, target_resolution=(64, 64)):
    """
    Loads a video file, converts frames to grayscale, and resizes them.
    
    Args:
        video_path (str): Path to the input video file.
        target_resolution (tuple): Desired resolution (width, height). 
                                   Paper uses 64x64.
    
    Returns:
        np.ndarray: A 3D array of shape (T, H, W) containing the video data.
                    T: Number of frames
                    H: Height
                    W: Width
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Error opening video file: {video_path}")
    
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Resize to target resolution
        resized_frame = cv2.resize(gray_frame, target_resolution)
        
        frames.append(resized_frame)
        
    cap.release()
    
    # Convert list to numpy array
    video_volume = np.array(frames)
    
    return video_volume

def get_video_paths(data_dir):
    """
    Scans the data directory and returns a dictionary of video paths per class.
    Assumes folder structure: data_dir/raw_videos/class_name/video_file.mp4
    """
    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    video_paths = {}
    
    for class_name in classes:
        class_dir = os.path.join(data_dir, class_name)
        # Filter for common video extensions
        files = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        video_paths[class_name] = files
        
    return video_paths