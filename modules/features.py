import numpy as np
from scipy.fftpack import dctn
from skimage.util import view_as_windows

def compute_dct_vectorized(blocks):
    """ Computes 3D DCT for a batch of blocks efficiently. """
    return dctn(blocks, axes=(1, 2, 3), type=2, norm='ortho')

def _compute_motion_context(valid_coords):
    """
    Calculates spatial context features.
    
    Features kept (6 per block):
    1. Log(Cloud Height)
    2. Log(Cloud Width)
    3. Aspect Ratio (Width / Height)
    4. Vel Y Norm
    5. Vel X Norm
    6. Expansion Y
    """
    num_blocks = valid_coords.shape[0]
    # Changed from 8 to 6 columns
    context_features = np.zeros((num_blocks, 6), dtype=np.float32)
    
    t_indices = valid_coords[:, 0]
    unique_frames = np.unique(t_indices)
    
    epsilon = 1e-6 
    
    prev_mean = None
    prev_std = None
    
    for t in unique_frames:
        frame_mask = (t_indices == t)
        frame_coords = valid_coords[frame_mask, 1:] 
        
        means = np.mean(frame_coords, axis=0) 
        stds = np.std(frame_coords, axis=0)   
        stds = np.maximum(stds, epsilon)
        
        # --- Static Features (Size & Shape) ---
        # Note: Z-scores removed.
        log_dims = np.log(stds)
        ratio = stds[1] / stds[0]
        
        # --- Dynamic Features ---
        vel_y = 0.0
        vel_x = 0.0
        expansion_y = 0.0
        
        if prev_mean is not None:
            delta_pos = means - prev_mean
            vel_y = delta_pos[0] / stds[0]
            vel_x = delta_pos[1] / stds[1]
            
            delta_std = stds - prev_std
            expansion_y = delta_std[0] / stds[0]
            
        prev_mean = means
        prev_std = stds
        
        # Assign features (New indices)
        # 0-1: Log Dimensions
        context_features[frame_mask, 0:2] = log_dims
        # 2: Ratio
        context_features[frame_mask, 2] = ratio
        # 3-5: Dynamics
        context_features[frame_mask, 3] = vel_y
        context_features[frame_mask, 4] = vel_x
        context_features[frame_mask, 5] = expansion_y
        
    return context_features

def extract_features_from_video(video_volume, block_size=(5, 5, 5), activity_threshold=2.0, 
                                include_motion_context=False, keep_top_n_dct=None):
    """
    Extracts features. 
    Args:
        include_motion_context (bool): If True, adds 6 spatial/dynamic features.
        keep_top_n_dct (int): Optional. If set, limits DCT features (Not used by default now).
    """
    windows = view_as_windows(video_volume, block_size)
    nt, ny, nx, dt, dh, dw = windows.shape
    N = nt * ny * nx
    
    reshaped_blocks = windows.reshape(N, dt, dh, dw).astype(np.float32)
    
    diffs = np.diff(reshaped_blocks, axis=1)
    temporal_activity = np.mean(np.abs(diffs), axis=(1, 2, 3))
    
    valid_mask = temporal_activity > activity_threshold
    
    if not np.any(valid_mask):
        return []

    active_blocks = reshaped_blocks[valid_mask]
    
    means = np.mean(active_blocks, axis=(1, 2, 3), keepdims=True)
    stds = np.std(active_blocks, axis=(1, 2, 3), keepdims=True)
    stds[stds == 0] = 1.0
    
    normalized_blocks = (active_blocks - means) / stds
    
    dct_coeffs = compute_dct_vectorized(normalized_blocks)
    features_flat = dct_coeffs.reshape(dct_coeffs.shape[0], -1)
    
    # Optional: Feature Reduction (Only if explicitly requested)
    if include_motion_context and keep_top_n_dct is not None:
        if keep_top_n_dct < features_flat.shape[1]:
            features_flat = features_flat[:, :keep_top_n_dct]
    
    # Reconstruct coordinates
    t_idx, y_idx, x_idx = np.meshgrid(
        np.arange(nt), np.arange(ny), np.arange(nx), indexing='ij'
    )
    all_coords = np.stack((t_idx.ravel(), y_idx.ravel(), x_idx.ravel()), axis=1)
    valid_coords = all_coords[valid_mask]
    
    # --- NEW: Add Motion Context Features ---
    if include_motion_context:
        # Now returns 6 features
        motion_features = _compute_motion_context(valid_coords)
        features_flat = np.hstack((features_flat, motion_features))
    # ----------------------------------------
    
    results = []
    for i in range(len(features_flat)):
        results.append({
            'coords': tuple(valid_coords[i]), 
            'features': features_flat[i],     
            'valid': True
        })
        
    return results