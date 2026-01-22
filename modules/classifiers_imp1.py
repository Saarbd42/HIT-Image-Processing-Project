# -*- coding: utf-8 -*-
"""
classifiers_imp1.py - Modern Classifiers Factory & Evaluation
Supports: Random Forest, XGBoost, Logistic Regression
"""

import numpy as np
import joblib
import random
import itertools
import time
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
import os



# Try importing XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

class ModernClassifier:
    def __init__(self, model_type='rf', probability_threshold=0.6, use_gpu=False, **kwargs):
        """
        Args:
            model_type (str): 'rf', 'xgb', 'logreg'
            probability_threshold (float): Threshold for 'Unclassified' decision.
            use_gpu (bool): If True, attempts to use GPU (mainly for XGBoost).
            **kwargs: Extra arguments passed directly to the sklearn/xgb model.
                      (These will OVERRIDE default settings).
        """
        self.model_type = model_type.lower()
        self.probability_threshold = probability_threshold
        self.le = LabelEncoder()
        
        # --- Random Forest ---
        if self.model_type == 'rf':
            rf_params = {
                'n_estimators': 100, 
                'n_jobs': -1, 
                'random_state': 42
            }
             # Choose whatever the user gave
            rf_params.update(kwargs)
            
            self.model = RandomForestClassifier(**rf_params)
            
        # --- XGBoost ---
        elif self.model_type == 'xgb':
            if not HAS_XGB:
                raise ImportError("XGBoost is not installed. Run 'pip install xgboost'")
            
            xgb_args = {
                'n_estimators': 100,
                'eval_metric': 'mlogloss',
                'random_state': 42
            }
            
            # GPU Support for XGBoost
            if use_gpu:
                try:
                    # XGBoost 2.0+ syntax
                    xgb_args['device'] = 'cuda'
                    xgb_args['tree_method'] = 'hist'
                except:
                    # Older syntax fallback
                    xgb_args['tree_method'] = 'gpu_hist'
                
                print(f"XGBoost GPU mode enabled.")
                
            xgb_args.update(kwargs)
            self.model = XGBClassifier(**xgb_args)
            
        # --- Logistic Regression ---
        elif self.model_type == 'logreg':
            logreg_params = {
                'penalty': 'l2', 
                'solver': 'lbfgs', 
                #'l1_ratio': 0.5,
                'C': 10.0,
                'max_iter': 2000,
                'n_jobs': -1,
                'random_state': 42
            }
            logreg_params.update(kwargs)
            
            self.model = make_pipeline(
                StandardScaler(),
                LogisticRegression(**logreg_params)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        self.is_fitted = False

    def _prepare_data(self, dataset, max_blocks_per_video=None, seed=42):
        """
        Flattens dataset with Smart Class Balancing.
    
        Strategy:
        1) Find the class with the FEWEST total blocks (after applying max_blocks_per_video cap).
        2) For every other class, downsample so its TOTAL blocks matches that minimum,
           distributing the budget evenly across its videos.
        """
        if seed is not None:
            np.random.seed(seed)
    
        # 1) Inventory: count how many blocks exist per class (respecting max_blocks_per_video)
        class_totals = {}
        video_counts = {}  # number of videos per class (used to split the per-class budget)
    
        for class_name, video_list in dataset.items():
            total_blocks = 0
            valid_videos = 0
    
            for video_data in video_list:
                # Count available blocks for this video
                n = len(video_data["features"])
    
                # Respect the manual cap per video (e.g., 50k) if provided
                if max_blocks_per_video is not None:
                    n = min(n, max_blocks_per_video)
    
                total_blocks += n
                valid_videos += 1
    
            class_totals[class_name] = total_blocks
            video_counts[class_name] = valid_videos
    
        # Compute the balancing budget: smallest class total blocks
        min_total = min(class_totals.values())
        print(f"   -> Balancing Strategy: All classes limited to {min_total} blocks total.")
    
        # 2) Collect data under the new balanced constraints
        X_list = []
        y_list = []
    
        for class_name, video_list in dataset.items():
            # Compute target blocks per video for this class (equal split)
            n_videos = video_counts[class_name]
            if n_videos == 0:
                continue
    
            target_per_video = int(min_total / n_videos)
    
            for video_data in video_list:
                feats = video_data["features"].astype(np.float32)
                n_avail = len(feats)
    
                # Respect manual per-video cap first
                limit = n_avail
                if max_blocks_per_video is not None:
                    limit = min(limit, max_blocks_per_video)
    
                # Apply balancing quota: take the minimum of what we can take and what we want to take
                final_count = min(limit, target_per_video)
    
                # Randomly sample blocks from this video (no replacement)
                if n_avail > final_count:
                    indices = np.random.choice(n_avail, final_count, replace=False)
                    feats = feats[indices]
    
                X_list.append(feats)
                y_list.append(np.full(feats.shape[0], class_name))
    
        if not X_list:
            raise ValueError("Dataset is empty.")
    
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
    
        # Sanity check: print final distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"   -> Final training distribution: {dict(zip(unique, counts))}")
    
        return X, y
    

    def fit(self, dataset, max_blocks_per_video=None, seed=42):
        """
        Trains the model.
        Args:
            dataset: The data dictionary.
            max_blocks_per_video (int): If set, only uses this many blocks from each video.
        """
        print(f"Preparing data for {self.model_type.upper()}...")
        if max_blocks_per_video:
            print(f"   -> Subsampling max {max_blocks_per_video} blocks per video (Seed={seed}).")
            
        X, y_raw = self._prepare_data(dataset, max_blocks_per_video, seed)
        y_encoded = self.le.fit_transform(y_raw)
        
        print(f"Training {self.model_type.upper()} on {X.shape[0]} blocks...")
        self.model.fit(X, y_encoded)
        self.is_fitted = True
        print("Training complete.")

    def predict_blocks(self, features):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")
            
        probs = self.model.predict_proba(features)
        max_probs = np.max(probs, axis=1)
        pred_indices = np.argmax(probs, axis=1)
        
        pred_labels = self.le.inverse_transform(pred_indices)
        final_labels = np.array(pred_labels, dtype=object)
        
        low_confidence_mask = max_probs < self.probability_threshold
        final_labels[low_confidence_mask] = 'Unclassified'
        
        return final_labels

    def predict_video(self, features):
        block_labels = self.predict_blocks(features)
        valid_labels = block_labels[block_labels != 'Unclassified']
        
        if len(valid_labels) == 0:
            return "Unclassified", {}
            
        unique, counts = np.unique(valid_labels, return_counts=True)
        vote_dict = dict(zip(unique, counts))
        return unique[np.argmax(counts)], vote_dict

    def save(self, filepath):
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath):
        return joblib.load(filepath)

# ==========================================
# Helper Functions
# ==========================================

def split_dataset_by_video(dataset, test_ratio=0.25, seed=42):
    random.seed(seed)
    train_dataset = {}
    test_dataset = {}
    
    total_train_vids = 0
    total_test_vids = 0

    print(f"Splitting dataset (Seed={seed}, Test Ratio={test_ratio})...")

    for label, video_list in dataset.items():
        vids = video_list.copy()
        random.shuffle(vids)
        
        n_test = max(1, int(len(vids) * test_ratio))
        n_train = len(vids) - n_test
        
        train_dataset[label] = vids[:n_train]
        test_dataset[label] = vids[n_train:]
        
        total_train_vids += n_train
        total_test_vids += n_test
        
    print(f"Split Complete: {total_train_vids} Train videos, {total_test_vids} Test videos.")
    return train_dataset, test_dataset

def train_and_evaluate(train_dataset, test_dataset, model_type='rf', use_gpu=False, 
                       save_path=None, max_blocks_for_training=None, seed=42, **kwargs):
    
    # Init and Train
    clf = ModernClassifier(model_type=model_type, use_gpu=use_gpu, **kwargs)
    clf.fit(train_dataset, max_blocks_per_video=max_blocks_for_training, seed=seed)
    
    if save_path:
        clf.save(save_path)

    # Evaluate
    print(f"\n--- Detailed Evaluation: {model_type.upper()} ---")
    header = f"{'Video Name':<25} | {'True':<8} | {'Pred':<8} | {'Vid?':<4} | {'Cover%':<6} | {'Prec%':<6}"
    print(header)
    print("-" * len(header))

    correct_videos = 0
    total_videos = 0
    
    # Aggregators for global stats
    global_classified_blocks = 0
    global_correct_blocks = 0
    global_total_blocks = 0
    
    for true_label, video_list in test_dataset.items():
        for vid_data in video_list:
            total_videos += 1
            features = vid_data['features']
            
            # Video Level Prediction
            pred_label, vote_dict = clf.predict_video(features)
            is_video_correct = (pred_label == true_label)
            if is_video_correct:
                correct_videos += 1
            
            # Block Level Analysis
            block_preds = clf.predict_blocks(features)
            n_total = len(block_preds)
            
            # Coverage: How many blocks were NOT 'Unclassified'?
            classified_mask = (block_preds != 'Unclassified')
            n_classified = np.sum(classified_mask)
            coverage_pct = (n_classified / n_total) * 100 if n_total > 0 else 0
            
            # Precision: Out of classified, how many match True Label?
            if n_classified > 0:
                valid_preds = block_preds[classified_mask]
                n_correct_valid = np.sum(valid_preds == true_label)
                precision_pct = (n_correct_valid / n_classified) * 100
            else:
                n_correct_valid = 0
                precision_pct = 0.0
            
            global_total_blocks += n_total
            global_classified_blocks += n_classified
            global_correct_blocks += n_correct_valid
            
            vid_mark = "V" if is_video_correct else "X"
            short_name = vid_data['video_name'][:23] + ".." if len(vid_data['video_name']) > 25 else vid_data['video_name']
            
            print(f"{short_name:<25} | {true_label:<8} | {pred_label:<8} | {vid_mark:<4} | {coverage_pct:6.1f} | {precision_pct:6.1f}")

    # Final Summary
    vid_accuracy = (correct_videos / total_videos) * 100 if total_videos > 0 else 0
    
    # Global Precision calculation
    global_precision = 0
    if global_classified_blocks > 0:
        global_precision = (global_correct_blocks / global_classified_blocks) * 100
        
    global_coverage = (global_classified_blocks / global_total_blocks) * 100 if global_total_blocks > 0 else 0
    
    print("-" * len(header))
    print(f"=== SUMMARY ({model_type.upper()}) ===")
    print(f"Video Accuracy:       {vid_accuracy:.1f}% ({correct_videos}/{total_videos})")
    print(f"Block Coverage:       {global_coverage:.1f}%")
    print(f"Block Precision:      {global_precision:.1f}%")
    
    return vid_accuracy, clf

# ==========================================
# Hyperparameter Optimization Tools
# ==========================================

def _sig_from_params(params: dict, cols: list):
    # Deterministic signature based on a fixed column order (string-cast to match CSV behavior)
    return tuple(str(params[c]) for c in cols)

def _build_existing_sigs(df: pd.DataFrame, cols: list):
    # Build a set of unique param signatures from an existing results dataframe (ignores thresh)
    if df is None or df.empty or not cols:
        return set()
    dfu = df[cols].astype(str).drop_duplicates()
    return set(map(tuple, dfu.to_numpy()))

def evaluate_preds_list(y_true_list, y_pred_list):
    """
    Calculates simple accuracy from two lists of labels.
    Helper for the grid search.
    """
    correct = 0
    total = len(y_true_list)
    for true, pred in zip(y_true_list, y_pred_list):
        if true == pred:
            correct += 1
    return correct / total if total > 0 else 0

def run_grid_search(dataset, param_grid, seeds=[42], thresholds=[0.6],
                    model_type='xgb', output_file="grid_search_results.csv"):
    """
    Runs a robust grid search over hyperparameters using multiple random seeds.

    Args:
        dataset (dict): The full dataset.
        param_grid (dict): Dictionary where keys are parameter names and values are lists of options.
        seeds (list): List of integers for random seeds (Cross-Validation).
        thresholds (list): List of probability thresholds to test for each trained model.
        model_type (str): 'xgb', 'rf', etc.
        output_file (str): Path to save partial CSV results.

    Returns:
        pd.DataFrame: Full results table.
    """
    # Generate all combinations of parameters
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    param_cols = list(keys)

    print(f"\n--- Starting Robust Grid Search ({model_type.upper()}) ---")
    print(f"Total Parameter Combinations: {len(combinations)}")
    print(f"Seeds per Combination: {len(seeds)}")
    print(f"Thresholds per Seed: {len(thresholds)}")
    print(f"Total Training Runs: {len(combinations) * len(seeds)}")
    print(f"Results will be saved to: {output_file}\n")

    results_data = []

    # Load existing results (resume)
    existing_df = None
    if os.path.exists(output_file):
        try:
            existing_df = pd.read_csv(output_file)
            results_data = existing_df.to_dict('records')
            print(f"   -> Found existing file with {len(results_data)} rows.")
        except Exception:
            existing_df = None
            results_data = []
            print("   -> Warning: Could not read existing file. Starting fresh.")

    # Build resume signatures and print a one-time skip estimate
    if existing_df is not None and not existing_df.empty:
        missing_cols = [c for c in param_cols if c not in existing_df.columns]
        if missing_cols:
            print(f"   -> Warning: Existing CSV is missing columns {missing_cols}. Resume skip may be inaccurate.")
        cols_for_sig = [c for c in param_cols if c in existing_df.columns]
    else:
        cols_for_sig = param_cols

    existing_sigs = _build_existing_sigs(existing_df, cols_for_sig)

    if cols_for_sig:
        combo_sigs = [_sig_from_params(p, cols_for_sig) for p in combinations]
        n_to_skip = sum(sig in existing_sigs for sig in combo_sigs)
    else:
        n_to_skip = 0

    print(f"Resume status: {len(existing_sigs)} unique param combinations already in CSV.")
    print(f"Planned grid: {len(combinations)} combinations total.")
    print(f"Will skip: {n_to_skip} combinations (already done).")
    print(f"Will run: {len(combinations) - n_to_skip} new combinations.\n")

    start_time = time.time()

    for i, params in enumerate(combinations):
        sig = _sig_from_params(params, cols_for_sig) if cols_for_sig else None

        if sig is not None and sig in existing_sigs:
            print(f"[{i+1}/{len(combinations)}] Skipping already tested: {params}")
            continue

        print(f"[{i+1}/{len(combinations)}] Testing params: {params}")

        seed_metrics = []

        for seed in seeds:
            # Split data by video (user-defined function)
            train_ds, test_ds = split_dataset_by_video(dataset, test_ratio=0.35, seed=seed)

            # Initialize model (user-defined class)
            use_gpu = (model_type == 'xgb')
            clf = ModernClassifier(model_type=model_type, use_gpu=use_gpu, **params)

            try:
                # Train silently using internal helpers
                X_train, y_train_raw = clf._prepare_data(train_ds, max_blocks_per_video=50000, seed=seed)
                y_train_enc = clf.le.fit_transform(y_train_raw)

                clf.model.fit(X_train, y_train_enc)
                clf.is_fitted = True

                # Precompute probabilities for all test videos once per seed
                test_videos = []
                for label, vids in test_ds.items():
                    for v in vids:
                        feats = v['features']
                        probs = clf.model.predict_proba(feats)
                        test_videos.append({
                            'label': label,
                            'probs': probs,
                            'name': v.get('video_name', '')
                        })

                # Evaluate multiple thresholds without recomputing probabilities
                for thresh in thresholds:
                    y_true = []
                    y_pred = []

                    total_blocks = 0
                    classified_blocks = 0
                    correct_blocks = 0

                    for item in test_videos:
                        probs = item['probs']
                        true_label = item['label']

                        max_probs = np.max(probs, axis=1)
                        pred_indices = np.argmax(probs, axis=1)
                        pred_labels = clf.le.inverse_transform(pred_indices)

                        mask_valid = (max_probs >= thresh)

                        n_total = len(pred_labels)
                        n_classified = int(np.sum(mask_valid))

                        if n_classified > 0:
                            valid_preds = pred_labels[mask_valid]
                            n_correct = int(np.sum(valid_preds == true_label))
                        else:
                            n_correct = 0

                        total_blocks += n_total
                        classified_blocks += n_classified
                        correct_blocks += n_correct

                        # Video-level majority vote among classified blocks
                        if n_classified == 0:
                            vid_pred = "Unclassified"
                        else:
                            valid_votes = pred_labels[mask_valid]
                            unique, counts = np.unique(valid_votes, return_counts=True)
                            vid_pred = unique[int(np.argmax(counts))]

                        y_true.append(true_label)
                        y_pred.append(vid_pred)

                    vid_acc = evaluate_preds_list(y_true, y_pred)
                    coverage = classified_blocks / total_blocks if total_blocks > 0 else 0.0
                    precision = correct_blocks / classified_blocks if classified_blocks > 0 else 0.0

                    seed_metrics.append({
                        'seed': seed,
                        'thresh': thresh,
                        'vid_acc': vid_acc,
                        'coverage': coverage,
                        'precision': precision
                    })

            except Exception as e:
                print(f"   ! Error with seed {seed}: {e}")
                continue

        # If nothing succeeded, do not mark as done and do not save
        if not seed_metrics:
            print("   ! No successful runs for this params set. Not saving.")
            continue

        df_seed = pd.DataFrame(seed_metrics)

        # Aggregate across seeds per threshold
        avg_by_thresh = df_seed.groupby('thresh').mean(numeric_only=True)
        min_by_thresh = df_seed.groupby('thresh')['vid_acc'].min()

        for thresh, row in avg_by_thresh.iterrows():
            entry = params.copy()
            entry['thresh'] = thresh
            entry['avg_vid_acc'] = float(row['vid_acc'])
            entry['min_vid_acc'] = float(min_by_thresh.loc[thresh])
            entry['avg_coverage'] = float(row['coverage'])
            entry['avg_precision'] = float(row['precision'])
            entry['model_type'] = model_type
            entry['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            results_data.append(entry)

        # Save full results snapshot (overwrite) after each completed params set
        new_df = pd.DataFrame(results_data)
        new_df.to_csv(output_file, index=False)
        existing_df = new_df

        # Mark as done only after successfully saving
        if sig is not None:
            existing_sigs.add(sig)

        # Log best result for this params set
        if not avg_by_thresh.empty:
            best = avg_by_thresh.sort_values(by='vid_acc', ascending=False).iloc[0]
            print(f"   -> Best Avg Acc: {best['vid_acc']:.1%} (Thresh={best.name})")

    total_time = (time.time() - start_time) / 3600.0
    print(f"\n--- DONE. Total time: {total_time:.2f} hours ---")

    return pd.DataFrame(results_data)
