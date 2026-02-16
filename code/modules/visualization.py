# visualization.py
import cv2
import numpy as np
import os
from code.modules import features, video_utils

def create_colored_overlay(frame_gray, classification_map, color_dict):
    """Creates the colored block overlay."""
    frame_color = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    overlay = frame_color.copy()
    
    unique_classes = np.unique(classification_map)
    
    for cls in unique_classes:
        if cls == 'Unclassified':
            continue
        if cls in color_dict:
            mask = (classification_map == cls)
            overlay[mask] = color_dict[cls]
            
    return overlay

def add_label(image, text, color=(255, 255, 255), bg_color=(0, 0, 0)):
    """Adds a text label with background to an image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    (t_w, t_h), _ = cv2.getTextSize(text, font, scale, thickness)
    
    # Draw background rectangle
    cv2.rectangle(image, (0, 0), (t_w + 10, t_h + 10), bg_color, -1)
    # Draw text
    cv2.putText(image, text, (5, t_h + 5), font, scale, color, thickness)
    return image

def draw_header(width, height, text, colors):
    """
    Creates a black header image with centered text and a legend on the right.
    """
    header = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 1. Draw Global Prediction Text (Center)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (t_w, t_h), _ = cv2.getTextSize(text, font, scale, thickness)
    
    text_x = (width - t_w) // 2
    text_y = (height + t_h) // 2
    cv2.putText(header, text, (text_x, text_y), font, scale, (255, 255, 255), thickness)
    
    # 2. Draw Legend (Right side)
    # Start drawing from the right
    legend_x = width - 10
    legend_y = int(height / 2) + 5
    
    # Loop through colors to draw legend items
    # We iterate in reverse to stack them from right to left or define fixed positions
    # Let's stack them vertically if there are many, or horizontally if few.
    # Simple approach: Horizontal list from right to left
    
    for cls_name, color in reversed(list(colors.items())):
        if cls_name == 'Unclassified': continue
        
        # Text size
        l_scale = 0.5
        l_thick = 1
        (l_w, l_h), _ = cv2.getTextSize(cls_name, font, l_scale, l_thick)
        
        # Position for text
        legend_x -= l_w
        cv2.putText(header, cls_name, (legend_x, legend_y), font, l_scale, (200, 200, 200), l_thick)
        
        # Position for color box
        legend_x -= 20 # Space for box
        cv2.rectangle(header, (legend_x, legend_y - 10), (legend_x + 15, legend_y + 5), color, -1)
        
        # Spacer
        legend_x -= 20 
        
    return header

def visualize_triple_view(video_path, model, output_path, block_size=(5,5,5), 
                          activity_threshold=2.0, colors=None, target_height=320, 
                          include_motion_context=False, true_label=None):
    """
    Generates Triple-View video AND returns classification stats.
    """
    if colors is None:
        colors = {'squats': (0, 0, 255), 'pushups': (255, 0, 0), 'situps': (0, 255, 0)}

    video_name = os.path.basename(video_path)
    # print(f"Processing Triple-View for: {video_name}")
    
    # 1. Load & Extract
    video_volume = video_utils.load_video_to_array(video_path, target_resolution=(64, 64))
    T_model, H_model, W_model = video_volume.shape
    
    blocks_data = features.extract_features_from_video(
        video_volume, block_size=block_size, activity_threshold=activity_threshold,
        include_motion_context=include_motion_context
    )
    
    global_pred = "No Activity"
    accuracy_stats = {'correct_blocks': 0, 'total_classified': 0, 'accuracy': 0.0}
    predicted_labels = []
    
    # Create Prediction Map
    class_map = np.full((T_model, H_model, W_model), 'Unclassified', dtype=object)
    
    if blocks_data:
        feature_vectors = np.stack([b['features'] for b in blocks_data])
        
        # Predict
        predicted_labels = model.predict_blocks(feature_vectors)
        global_pred, vote_counts = model.predict_video(feature_vectors)
        
        # Calculate Stats if true_label is provided
        valid_mask = (predicted_labels != 'Unclassified')
        n_classified = np.sum(valid_mask)
        
        if true_label and n_classified > 0:
            n_correct = np.sum(predicted_labels[valid_mask] == true_label)
            acc = (n_correct / n_classified) * 100
            accuracy_stats = {
                'correct_blocks': int(n_correct),
                'total_classified': int(n_classified),
                'accuracy': acc
            }

        # Map to grid (for visualization)
        coords = [b['coords'] for b in blocks_data]
        dt, dh, dw = block_size
        t_off, y_off, x_off = dt//2, dh//2, dw//2
        for (t, y, x), label in zip(coords, predicted_labels):
            target_t = min(t + t_off, T_model - 1)
            target_y = min(y + y_off, H_model - 1)
            target_x = min(x + x_off, W_model - 1)
            class_map[target_t, target_y, target_x] = label

    # 3. Write Video (Standard boilerplate)
    cap_orig = cv2.VideoCapture(video_path)
    orig_w = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
    new_orig_w = int(target_height * (orig_w / orig_h))
    content_width = new_orig_w + target_height * 2
    header_height = 60
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (content_width, target_height + header_height))
    header_img = draw_header(content_width, header_height, f"Pred: {global_pred.upper()}", colors) # Assuming helper exists
    
    for t in range(T_model):
        ret, frame_orig = cap_orig.read()
        if not ret: break 
        
        # Resize & Labeling
        frame_orig = cv2.resize(frame_orig, (new_orig_w, target_height))
        frame_input = cv2.resize(cv2.cvtColor(video_volume[t], cv2.COLOR_GRAY2BGR), (target_height, target_height), interpolation=cv2.INTER_NEAREST)
        
        frame_cls = create_colored_overlay(video_volume[t], class_map[t], colors) # Assuming helper exists
        frame_cls = cv2.resize(frame_cls, (target_height, target_height), interpolation=cv2.INTER_NEAREST)
        
        # Combine
        row = np.hstack([add_label(frame_orig, "Original"), add_label(frame_input, "Input"), add_label(frame_cls, "Pred")]) # Assuming helper exists
        out.write(np.vstack([header_img, row]))
        
    cap_orig.release()
    out.release()
    
    # RETURN RESULTS
    return {
        'video_name': video_name,
        'global_pred': global_pred,
        'block_acc': accuracy_stats['accuracy'],
        'blocks_correct': accuracy_stats['correct_blocks'],
        'blocks_total': accuracy_stats['total_classified']
    }