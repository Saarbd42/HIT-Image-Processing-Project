# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 12:02:00 2025

@author: meir5
"""
import os
import pandas as pd
import numpy as np
import cv2
from code.modules import video_utils, features

def load_dataset_from_csv(data_dir, csv_path, block_size=(5,5,5), activity_threshold=2.0, only_fixed_camera=False, include_motion_context=False):
    """
    Loads videos specified in CSV, with support for actor metadata and camera stability filtering.
    
    Args:
        data_dir (str): Root folder.
        csv_path (str): Path to metadata.csv.
        block_size (tuple): Dimensions for feature extraction (t, h, w).
        activity_threshold (float): Threshold for valid blocks.
        only_fixed_camera (bool): If True, skips videos where is_fixed column is 0.
        include_motion_context (bool): If True, adds spatial features
        
    Returns:
        dict: Organized by class, including metadata for each video:
              {
                  'squats': [ 
                      {
                        'video_name': '...', 
                        'features': array, 
                        'actor': 'dani', 
                        'is_fixed': 1
                      }, 
                      ... 
                   ],
                  ...
              }
    """
    # 1. Load Metadata
    try:
        df = pd.read_csv(csv_path)
        # Normalize columns: lowercase and strip spaces
        df.columns = [c.lower().strip() for c in df.columns]
        
        # Ensure new columns exist, fill with defaults if missing
        if 'actor' not in df.columns:
            df['actor'] = 'unknown'
        if 'is_fixed' not in df.columns:
            df['is_fixed'] = 1 # Assume fixed if not specified
            
        print(f"Loaded metadata for {len(df)} videos.")
    except Exception as e:
        raise ValueError(f"Could not load CSV at {csv_path}. Error: {e}")

    dataset = {}
    
    # Map filenames to full paths
    paths_dict = video_utils.get_video_paths(data_dir)
    video_map = {}
    for class_name, file_list in paths_dict.items():
        if class_name not in dataset:
            dataset[class_name] = []
        for full_path in file_list:
            fname = os.path.basename(full_path)
            video_map[fname] = full_path

    # 2. Iterate through CSV rows
    for index, row in df.iterrows():
        fname = row['filename'].strip()
        activity = row['activity'].strip()
        actor = row['actor']
        is_fixed = int(row['is_fixed'])
        
        # Filter by camera stability if requested
        if only_fixed_camera and is_fixed == 0:
            print(f"Skipping {fname} (Unstable camera and only_fixed_camera=True).")
            continue

        if fname not in video_map:
            print(f"Warning: {fname} listed in CSV but not found on disk. Skipping.")
            continue
            
        video_path = video_map[fname]
        print(f"Processing: {fname} (Actor: {actor})...", end=" ")
        
        # 3. Load Video Information
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        if fps == 0:
            print("Error: FPS is 0.")
            continue

        # Calculate crop
        start_sec = float(row['start_sec'])
        end_val = row['end_sec']
        
        start_frame = int(start_sec * fps)
        
        # Handle -1 or empty for end_sec
        if pd.isna(end_val) or str(end_val).strip() == '' or float(end_val) == -1:
            end_frame = total_frames
        else:
            end_frame = int(float(end_val) * fps)
            
        # Bounds check
        start_frame = max(0, start_frame)
        end_frame = min(total_frames, end_frame)
        
        if start_frame >= end_frame:
            print(f"Invalid crop range. Skipping.")
            continue

        # 4. Load & Crop
        try:
            full_volume = video_utils.load_video_to_array(video_path)
            cropped_volume = full_volume[start_frame:end_frame]
            
            if cropped_volume.shape[0] < block_size[0]:
                print("Too short after cropping.")
                continue
                
            # 5. Extract Features
            blocks_data = features.extract_features_from_video(
                cropped_volume, 
                block_size=block_size, 
                activity_threshold=activity_threshold,
                include_motion_context = include_motion_context
            )
            
            if len(blocks_data) > 0:
                video_features = np.stack([b['features'] for b in blocks_data])
                
                # Append with metadata
                dataset[activity].append({
                    'video_name': fname,
                    'features': video_features, # Shape: (N_blocks, 125)
                    'num_blocks': len(blocks_data),
                    'actor': actor,
                    'is_fixed': is_fixed
                })
                print(f"Done. Blocks: {len(blocks_data)}")
            else:
                print("No activity detected.")
                
        except Exception as e:
            print(f"Error processing video: {e}")
            
    return dataset
