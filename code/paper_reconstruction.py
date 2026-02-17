from pickle import NONE

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from code.modules import style_classifier, visualization
import seaborn as sns
import numpy as np
import os
from data.parse_dataset import parse_data_set

def reconstruct_original_paper(data_path, csv_file_path, results_dir):
    print("Extracting features from Video Dataset (Stage 1/5)...")
    full_dataset = parse_data_set(data_path, csv_file_path)

    print("Training Classifier (Stage 2/5)... ")
    classifier = fit_classifier(full_dataset, results_dir, model_path=None)

    print("Calculating 3 classes classification results (Stage 3/5)...")
    paper_reconstructing_cross_validation_3_classes(full_dataset, results_dir)

    print("Calculating 2 classes classification results (Stage 4/5)...")
    paper_reconstruction_cross_validation_2_classes(full_dataset, results_dir)

    print("Creating Video Visualization (Stage 5/5)...")
    create_example_video_visualization(classifier, os.path.join(data_path, "situps"), results_dir)

def create_example_video_visualization(classifier, test_path, results_dir, one_video=True):
    # Colors for Vis
    my_colors = {
        'squats': (0, 0, 255),  # Red (BGR in OpenCV)
        'pushups': (255, 0, 0),  # Blue
        'situps': (0, 255, 0),  # Green
    }

    # Input videos
    VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v')

    test_videos = [
        os.path.join(test_path, f)
        for f in sorted(os.listdir(test_path))
        if f.lower().endswith(VIDEO_EXTS)
    ]

    # Run triple-view per video and save
    for video_path in test_videos:
        base = os.path.splitext(os.path.basename(video_path))[0]
        os.makedirs(os.path.join(results_dir, "video_visualizations"), exist_ok=True)
        out_path = os.path.join(results_dir, "video_visualizations", f'triple_view_{base}.mp4')

        visualization.visualize_triple_view(
            video_path=video_path,
            model=classifier,
            output_path=out_path,
            block_size=(5, 5, 5),
            activity_threshold=2.0,
            colors=my_colors,
            target_height=360
        )
        print(f"Video created successfully: {out_path}")
        if one_video:
            break

def paper_reconstruction_cross_validation_2_classes(full_dataset, results_dir):
    # --- Configuration ---
    CLASSES_TO_KEEP = ['squats', 'pushups']
    print(f"Running Leave-One-Video-Out CV")

    # Prepare & Filter Data
    filtered_videos = []

    for label, video_list in full_dataset.items():
        if label not in CLASSES_TO_KEEP: continue

        for v in video_list:
            if v.get('fixed_camera', 1) == 0: continue

            v_meta = {
                'features': v['features'],
                'label': label,
                'name': v['video_name'],
                'actor': v['actor']
            }
            filtered_videos.append(v_meta)

    print(f"Total valid videos found: {len(filtered_videos)}")

    # LOVO Loop
    video_results = []  # 1 if video classified correctly, 0 else
    block_acc_list = []  # Accuracy of CLASSIFIED blocks only
    unclassified_rates = []  # Rate of blocks discarded as noise

    y_true = []
    y_pred = []

    if len(filtered_videos) == 0:
        print("WARNING: No videos found. Check filters.")
    else:
        for i, test_video in enumerate(filtered_videos):
            # A. Train set (All videos EXCEPT the current test_video name)
            train_data = {c: [] for c in CLASSES_TO_KEEP}
            for v in filtered_videos:
                if v['name'] == test_video['name']:
                    continue
                train_data[v['label']].append(v)

            # B. Init Classifier
            clf = style_classifier.StyleClassifier(
                num_bins=100,
                num_features_to_select=5,
                ratio_threshold=2.0
            )
            clf.fit(train_data)

            # C. Predict Video & Blocks
            pred_label, votes = clf.predict_video(test_video['features'])
            block_preds = clf.predict_blocks(test_video['features'])

            # D. Stats Calculation

            # Video Level Accuracy
            is_correct = (pred_label == test_video['label'])
            video_results.append(1 if is_correct else 0)

            y_true.append(test_video['label'])
            y_pred.append(pred_label)

            # Block Level Stats
            total_blocks = len(block_preds)
            valid_blocks = [b for b in block_preds if b != "Unclassified"]

            # Unclassified Rate (Noise)
            if total_blocks > 0:
                noise_rate = 1 - (len(valid_blocks) / total_blocks)
            else:
                noise_rate = 0
            unclassified_rates.append(noise_rate)

            # Block Accuracy (Calculated only on valid blocks)
            if len(valid_blocks) > 0:
                correct_valid = sum(1 for b in valid_blocks if b == test_video['label'])
                blk_acc = correct_valid / len(valid_blocks)
            else:
                blk_acc = 0.0

            block_acc_list.append(blk_acc)

            status = "✅" if is_correct else "❌"
            print(
                f"[{i + 1}/{len(filtered_videos)}] {status} {test_video['name']}: {pred_label} | Blk Acc (Valid): {blk_acc:.1%} | Unclassified: {noise_rate:.1%}")

        # Final Report
        avg_vid_acc = np.mean(video_results)
        avg_blk_acc = np.mean(block_acc_list)
        avg_noise = np.mean(unclassified_rates)

        print("\n" + "=" * 40)
        print("FINAL RESULTS (Leave-One-Video-Out)")
        print("=" * 40)
        print(f"1. Video Accuracy (Main Metric):     {avg_vid_acc:.1%}")
        print(f"2. Avg Block Accuracy (Of Valid):    {avg_blk_acc:.1%}")
        print(f"3. Avg Unclassified Rate (Noise):    {avg_noise:.1%}")
        print("=" * 40)

        # Matrix
        unique_labels = sorted(CLASSES_TO_KEEP)
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_labels, yticklabels=unique_labels)
        plt.title(f'LOVO Matrix (Vid Acc: {avg_vid_acc:.1%})')
        plt.xlabel('Predicted')
        plt.ylabel('True')

        if results_dir is not None:
            print(f"saving 2-class LOVO Matrix in {results_dir}")
            os.makedirs(results_dir, exist_ok=True)
            save_path = os.path.join(results_dir, f"2-class LOVO Matrix.png")
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"saved 2-class LOVO Matrix in {results_dir}")
        else:
            plt.show()

def paper_reconstructing_cross_validation_3_classes(full_dataset, results_dir):
    # --- Configuration ---
    CLASSES_TO_KEEP = ['squats', 'pushups', 'situps']
    print(f"Running Leave-One-Video-Out CV")

    # Prepare & Filter Data
    filtered_videos = []

    for label, video_list in full_dataset.items():
        if label not in CLASSES_TO_KEEP: continue

        for v in video_list:
            # Filter: Fixed camera only
            if v.get('fixed_camera', 1) == 0: continue

            v_meta = {
                'features': v['features'],
                'label': label,
                'name': v['video_name'],
                'actor': v['actor']
            }
            filtered_videos.append(v_meta)

    print(f"Total valid videos found: {len(filtered_videos)}")

    # LOVO Loop
    video_results = []       # 1 if video classified correctly, 0 else
    block_acc_list = []      # Accuracy of CLASSIFIED blocks only
    unclassified_rates = []  # Rate of blocks discarded as noise

    y_true = []
    y_pred = []

    if len(filtered_videos) == 0:
        print("WARNING: No videos found. Check filters.")
    else:
        for i, test_video in enumerate(filtered_videos):
            # A. Train set (All videos EXCEPT the current test_video name)
            train_data = {c: [] for c in CLASSES_TO_KEEP}
            for v in filtered_videos:
                if v['name'] == test_video['name']:
                    continue
                train_data[v['label']].append(v)

            # B. Init Classifier
            clf = style_classifier.StyleClassifier(
                num_bins=100,
                num_features_to_select=5,
                ratio_threshold=2.0
            )
            clf.fit(train_data)

            # C. Predict Video & Blocks
            pred_label, votes = clf.predict_video(test_video['features'])
            block_preds = clf.predict_blocks(test_video['features'])

            # D. Stats Calculation
            # Video Level Accuracy
            is_correct = (pred_label == test_video['label'])
            video_results.append(1 if is_correct else 0)

            y_true.append(test_video['label'])
            y_pred.append(pred_label)

            # Block Level Stats
            total_blocks = len(block_preds)
            valid_blocks = [b for b in block_preds if b != "Unclassified"]

            # Unclassified Rate (Noise)
            if total_blocks > 0:
                noise_rate = 1 - (len(valid_blocks) / total_blocks)
            else:
                noise_rate = 0
            unclassified_rates.append(noise_rate)

            # Block Accuracy (Calculated only on valid blocks)
            if len(valid_blocks) > 0:
                correct_valid = sum(1 for b in valid_blocks if b == test_video['label'])
                blk_acc = correct_valid / len(valid_blocks)
            else:
                blk_acc = 0.0

            block_acc_list.append(blk_acc)

            status = "✅" if is_correct else "❌"
            print(f"[{i+1}/{len(filtered_videos)}] {status} {test_video['name']}: {pred_label} | Blk Acc (Valid): {blk_acc:.1%} | Unclassified: {noise_rate:.1%}")

        # Final Report
        avg_vid_acc = np.mean(video_results)
        avg_blk_acc = np.mean(block_acc_list)
        avg_noise = np.mean(unclassified_rates)

        print("\n" + "="*40)
        print("FINAL RESULTS (Leave-One-Video-Out)")
        print("="*40)
        print(f"1. Video Accuracy:     {avg_vid_acc:.1%}")
        print(f"2. Avg Block Accuracy (Of Valid):    {avg_blk_acc:.1%}")
        print(f"3. Avg Unclassified Rate (Noise):    {avg_noise:.1%}")
        print("="*40)

        # 4. Matrix
        unique_labels = sorted(CLASSES_TO_KEEP)
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_labels, yticklabels=unique_labels)
        plt.title(f'LOVO Matrix (Vid Acc: {avg_vid_acc:.1%})')
        plt.xlabel('Predicted')
        plt.ylabel('True')

        if results_dir is not None:
            print(f"saving 3-class LOVO Matrix in {results_dir}")
            os.makedirs(results_dir, exist_ok=True)
            save_path = os.path.join(results_dir, f"3-class LOVO Matrix.png")
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"saved 3-class LOVO Matrix in {results_dir}")
        else:
            plt.show()

def fit_classifier(full_dataset, plot_dir, model_path):
    # --- Initialize and Train ---
    # We use 100 bins like the paper
    classifier = style_classifier.StyleClassifier(num_bins=100)

    classifier.fit(full_dataset)

    # --- Save Model ---
    if model_path is not None:
        classifier.save(model_path)

    # --- Visualization (Sanity Check) ---
    # A random feature indexcdistributions comparison
    feature_idx = 5
    x_axis = classifier.bin_edges[:-1]

    plt.figure(figsize=(10, 6))
    for class_name in classifier.classes_:
        prob_dist = classifier.distributions[class_name][feature_idx]
        plt.plot(x_axis, prob_dist, label=class_name, linewidth=2)

    plt.title(f"Distribution of DCT Feature #{feature_idx} by Activity")
    plt.xlabel("Coefficient Absolute Value")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if plot_dir is not None:
        print(f"saving distribution of DCT Feature #{feature_idx} by Activity in {plot_dir}")
        os.makedirs(plot_dir, exist_ok=True)
        save_path = os.path.join(plot_dir, f"DCT_feature_{feature_idx}_activity.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"saved distribution of DCT Feature #{feature_idx} by Activity in {plot_dir}")
    else:
        plt.show()

    plt.close()
    return classifier
