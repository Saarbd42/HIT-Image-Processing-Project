import argparse
import sys
from code.paper_reconstruction import reconstruct_original_paper
from code.paper_improvement import run_improvement_pipeline
import os
from datetime import datetime

# Define Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "raw_videos")
csv_file_path = os.path.join(base_dir, "data", "metadata.csv")
output_features = os.path.join(base_dir, "data", "raw_videos", "dataset_features.pkl")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run experiment pipeline: baseline reconstruction or improvement."
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "improvement"],
        default="baseline",
        help="Which pipeline to run (default: baseline).",
    )

    return parser.parse_args()

def main():
    args = parse_args()

    now = datetime.now()
    results_dir = os.path.join(base_dir, "results", f"{str(args.mode)}_experiment_{now.day}-{now.month}-{now.year}_{now.hour}-{now.minute}")
    try:
        os.mkdir(results_dir)
    except FileExistsError:
        print(f"directory {results_dir} already exists")
    print(f"created directory {results_dir}")

    if args.mode == "baseline":
        reconstruct_original_paper(data_path, csv_file_path, results_dir)

    elif args.mode == "improvement":
        run_improvement_pipeline(data_path, csv_file_path, results_dir)
    else:
        print("Unknown mode.")
        sys.exit(1)

if __name__ == "__main__":
    main()