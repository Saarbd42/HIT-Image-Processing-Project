import time
from code.modules import video_utils, dataset_loader

def improved_parsing_of_data_set(data_path, csv_file_path):
    # --- Process Entire Dataset ---
    print("Starting batch processing with Metadata...")
    start_time = time.time()

    dataset = dataset_loader.load_dataset_from_csv(
        data_dir=data_path,
        csv_path=csv_file_path,
        block_size=(5, 5, 5),
        activity_threshold=2.0,
        only_fixed_camera=True,  # <-- Currently not using all videos (shaky)
        include_motion_context=True  # <-- Extracts new features set
    )

    end_time = time.time()
    print(f"\nProcessing complete in {end_time - start_time:.2f} seconds.")

    # --- Verification ---
    print("\nDataset Summary:")
    for activity, videos in dataset.items():
        unique_actors = set(v['actor'] for v in videos)
        total_blocks = sum(v['num_blocks'] for v in videos)
        print(f"Activity: {activity:10} | Videos: {len(videos)} | Blocks: {total_blocks} | Actors: {unique_actors}")
    return dataset

def parse_data_set(data_path, csv_file_path):
    # --- Process Entire Dataset ---
    print("Starting batch processing with Metadata...")
    start_time = time.time()

    full_dataset = dataset_loader.load_dataset_from_csv(
        data_dir=data_path,
        csv_path=csv_file_path,
        block_size=(5, 5, 5),
        activity_threshold=2.0,
        only_fixed_camera=True  # <-- Not using all videos
    )

    end_time = time.time()
    print(f"\nProcessing complete in {end_time - start_time:.2f} seconds.")

    # --- Verification ---
    print("\nDataset Summary:")
    for activity, videos in full_dataset.items():
        unique_actors = set(v['actor'] for v in videos)
        total_blocks = sum(v['num_blocks'] for v in videos)
        print(f"Activity: {activity:10} | Videos: {len(videos)} | Blocks: {total_blocks} | Actors: {unique_actors}")
    return full_dataset