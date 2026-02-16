import argparse
import sys
from code.paper_reconstruction import reconstruct_original_paper
from code.paper_improvement import run_improvement_pipeline
import os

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

    if args.mode == "baseline":
        reconstruct_original_paper(data_path, csv_file_path, output_features)

    elif args.mode == "improvement":
        run_improvement_pipeline()

    else:
        print("Unknown mode.")
        sys.exit(1)

if __name__ == "__main__":
    main()