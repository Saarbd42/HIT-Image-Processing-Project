import os
from code.modules import classifiers_imp1
from code.modules import style_classifier, visualization
import pickle
import pandas as pd
import numpy as np

def run_improvement_pipeline():
    pass

def final_test_and_visualizations(final_model_save_path, test_path, vis_dir):
    # Colors for Vis
    my_colors = {
        'squats': (0, 0, 255),  # Red (BGR in OpenCV)
        'pushups': (255, 0, 0),  # Blue
        'situps': (0, 255, 0),  # Green
    }

    # Load the trained model
    print(f"Loading final model from: {final_model_save_path}")
    final_model = classifiers_imp1.ModernClassifier.load(final_model_save_path)

    # Build the test video list
    VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v')
    test_videos = [
        os.path.join(test_path, f)
        for f in sorted(os.listdir(test_path))
        if f.lower().endswith(VIDEO_EXTS)
    ]
    print(f"Found {len(test_videos)} test videos.")

    # Run visualization (Triple View)
    for video_path in test_videos:
        base = os.path.splitext(os.path.basename(video_path))[0]
        out_path = os.path.join(vis_dir, f'triple_view_{base}.mp4')

        print(f"Processing: {base}...")

        visualization.visualize_triple_view(
            video_path=video_path,
            model=final_model,
            output_path=out_path,
            block_size=(5, 5, 5),
            activity_threshold=2.0,
            colors=my_colors,
            target_height=360,
            include_motion_context=True
        )

        print(f"Saved to: {out_path}")

    print("All visualizations created")

def training_final_model(imp_features_path, gridsearch_output_path, final_model_save_path):
    # --- 0) Sanity Check: Ensure Dataset is Ready ---
    if 'dataset' not in locals():
        print("Loading dataset features...")
        with open(imp_features_path, 'rb') as f:
            dataset = pickle.load(f)

    # --- 1) Load results from CSV ---
    df = pd.read_csv(gridsearch_output_path)

    # --- 2) Keep only the requested model type
    if 'model_type' in df.columns:
        df = df[df['model_type'] == 'xgb'].copy()

    # --- 3) Define non-parameter (meta) columns
    meta_cols = {
        'seed', 'thresh',
        'vid_acc', 'coverage', 'precision',
        'avg_vid_acc', 'min_vid_acc', 'avg_coverage', 'avg_precision',
        'model_type', 'timestamp'
    }

    # Drop accidental index columns
    drop_like_index = [c for c in df.columns if c.lower().startswith('unnamed')]
    if drop_like_index:
        df = df.drop(columns=drop_like_index)

    param_cols = [c for c in df.columns if c not in meta_cols]

    # --- 4) Pick the best row (avg_vid_acc then avg_precision) ---
    best_row = (
        df.sort_values(by=['avg_vid_acc', 'avg_precision'], ascending=False)
        .iloc[0]
    )

    best_thresh = float(best_row['thresh'])

    # --- 5) Extract params from the best row
    best_params = {}
    for c in param_cols:
        val = best_row[c]
        if pd.isna(val):
            continue

        # Cast numeric columns (e.g. 500.0 -> 500)
        if isinstance(val, (np.floating, float)):
            if float(val).is_integer():
                best_params[c] = int(val)
            else:
                best_params[c] = float(val)
        else:
            best_params[c] = val

    print("\n--- Best Configuration Found ---")
    print(f"  Avg Video Accuracy: {best_row['avg_vid_acc']:.2%}")
    print(f"  Worst Case Acc:     {best_row['min_vid_acc']:.2%}")
    print(f"  Avg Precision:      {best_row['avg_precision']:.2%}")
    print(f"  Threshold:          {best_thresh}")
    print(f"  Parameters:         {best_params}")

    # --- 6) Train FINAL model on ALL data ---
    print("\nTraining Final Model on FULL dataset (100k blocks)...")

    final_model = classifiers_imp1.ModernClassifier(
        model_type='xgb',
        probability_threshold=best_thresh,
        use_gpu=True,
        **best_params
    )

    final_model.fit(dataset, max_blocks_per_video=100000, seed=42)

    final_model.save(final_model_save_path)
    print(f"Final model saved successfully to: {final_model_save_path}")

def xgboost_hyper_parameters_tuning(dataset, gridsearch_output_path):
    # --- CONFIGURATION ---

    # 1. Hyperparameter Grid
    param_grid = {
        'n_estimators': [500, 1200, 2100],
        'max_depth': [3, 5, 10],  # Lower depth often generalizes better
        'learning_rate': [0.01, 0.05, 0.1],  # Low LR needs more estimators
        'colsample_bytree': [0.5, 1.0],  # Fraction of features per tree (combat overfitting)
        'subsample': [0.8, 1.0],  # Fraction of data samples per tree
        'gamma': [0],  # Minimum loss reduction required (regularization)
        'min_child_weight': [1, 4, 10]  # Stop growing if leaf is too small
    }

    # 2. Thresholds to test for EACH model (Cheap operation)
    thresholds_to_test = [0.55, 0.60, 0.65, 0.70, 0.75, 0.8, 0.9]

    # 3. Robustness: Seeds to test per configuration
    seeds_to_test = [42, 100, 2024]

    # --- EXECUTION ---
    df_results = classifiers_imp1.run_grid_search(
        dataset=dataset,
        param_grid=param_grid,
        seeds=seeds_to_test,
        thresholds=thresholds_to_test,
        model_type='xgb',
        output_file=gridsearch_output_path
    )

    print("Results saved to:", gridsearch_output_path)
    # Display Top 5 Best Configurations
    print("\nTop 5 Configurations (Sorted by Avg Video Accuracy, then Precision):")
    print(df_results.sort_values(by=['avg_vid_acc', 'avg_precision'], ascending=False).head(5))

def model_competition(dataset, models_dir):
    print("=== Starting Comparison with Motion Features ===")

    # Consistent split for all models
    train_ds, test_ds = classifiers_imp1.split_dataset_by_video(dataset, test_ratio=0.35, seed=42)

    # Results dictionary
    final_results = {}

    # ---------------------------------------------------------
    # Part A: Naive Bayes (StyleClassifier)
    # ---------------------------------------------------------
    print("\n>>> Training Naive Bayes (StyleClassifier)...")

    # 1. Build and train
    nb_model = style_classifier.StyleClassifier(ratio_threshold=2.0)
    nb_model.fit(train_ds)

    # 2. evaluation
    nb_acc = nb_model.evaluate_model(test_ds)
    final_results["NaiveBayes"] = nb_acc

    # Save
    nb_model.save(os.path.join(models_dir, "improved_models_comparison/model_naive_bayes_motion.pkl"))

    # ---------------------------------------------------------
    # Part B: Modern models (LogReg, RF, XGB)
    # ---------------------------------------------------------
    modern_models = [
        {
            "name": "LogReg",
            "type": "logreg",
            "params": {"C": 10.0},
            "thresh": 0.5,  # Decision threshold
        },
        {
            "name": "RandomForest",
            "type": "rf",
            "params": {"n_estimators": 200, "max_depth": 12, "class_weight": "balanced"},
            "thresh": 0.55,
        },
        {
            "name": "XGBoost",
            "type": "xgb",
            "params": {"n_estimators": 1000, "max_depth": 3, "learning_rate": 0.01, 'colsample_bytree': 0.5, 'subsample': 0.8},
            "thresh": 0.65,
        },
    ]

    for model_cfg in modern_models:
        print(f"\n>>> Training {model_cfg['name']}...")

        # Use the modern training function
        # Note: max_blocks_for_training is used for faster, balanced training
        acc, model = classifiers_imp1.train_and_evaluate(
            train_dataset=train_ds,
            test_dataset=test_ds,
            model_type=model_cfg["type"],
            use_gpu=(model_cfg["type"] == "xgb"),
            max_blocks_for_training=70000,
            seed=42,
            probability_threshold=model_cfg["thresh"],
            **model_cfg["params"],
        )

        final_results[model_cfg["name"]] = acc

        # Save
        model.save(os.path.join(models_dir, f"improved_models_comparison/model_{model_cfg['name']}_motion.pkl"))

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------
    print("\n" + "=" * 40)
    print("FINAL RESULTS LEADERBOARD")
    print("=" * 40)
    for name, acc in sorted(final_results.items(), key=lambda x: x[1], reverse=True):
        print(f"{name:<15}: {acc:.2f}%")