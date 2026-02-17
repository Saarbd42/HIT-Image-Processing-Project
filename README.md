# Image Processing Final Project

Hello! Welcome to our final project for the Image Processing course. In this project, we reproduced and extended the research presented in the article: **"Recognizing image 'style' and activities in video using local features and naive Bayes"**.

Our work involved two main phases:
1.  **Paper Reconstruction**: Implementing the original spatio-temporal DCT feature extraction pipeline and Naive Bayes classifier.
2.  **Paper Improvement**: Enhancing the feature set with motion-context descriptors—including Aspect Ratio, Velocity, and Expansion—and utilizing a tuned XGBoost model to significantly improve classification accuracy.

## Dataset
Unlike the original paper, we applied this research to a **new, specific dataset of sport activities**:
* **Classes**: Pushups, Squats, and Situps.
* **Data Source**: Custom videos + youtube videos of sports activities

## live_demo.py
Directly upload a video and get its movement segmentation + classification using our improved XGBoost model

1.  **Prepare Video**: Of your self or somebody else doing Pushups, Situps, or Squat
2.  **Run Script**: Execute `python live_demo.py`  
3.  **Press the URL**: click on the local url the terminal will show.
4.  **Drag your video**: drag you video to the interface.
5.  **Download Output**: The system will classify the motion (Pushups, Situps, or Squats) and highlight movement zones dynamically in color.

## run_experiment.py
### Note: You should have about 16GB of RAM to run this!
1.  **Run the experiment using our data**
    1) Download the entire folder "raw_videos" from here: [link](https://drive.google.com/drive/folders/1y0Xs4lh7Wg1EJuEur5Qm_t2yZtikolgC?usp=drive_link).
    2) Unzip it and put it in the `data/` folder. 
    3) Run the following command for the **paper reconstruction**: `python run_experiment.py`. 
    4) Run the following command for our **paper improvement**: `python run_experiment.py --mode improvement`.
    5) **The results will be saved in the 'results' folder** in a sub-folder with the date and experiment type.
    6) An entire run can take 20 - 30 minutes on a cpu (faster on a gpu)

2.  **Run the experiment using your data**
    1) Create a folder called `raw_videos` inside the `data/` directory.
    2) Inside of it, create sub-folders called `pushups`, `situps`, and `squats`.
    3) Put your videos in them in accordance with the type of movement they show.
    4) Change the `data/metadata.csv` accordingly (fill the columns: filename, activity, start_sec, end_sec, actor, is_fixed). 
    5) Run the following command for the paper reconstruction: `python run_experiment.py`.
    6) Run the following command for our improvement of the paper: `python run_experiment.py --mode improvement`.
    7) The results will be saved in the `results/` folder in a sub-folder with the date and experiment type.

## Project Structure
The general structure of the project is as follows:

* **`code/`**: Contains all scripts and logic.
    * `models/`: Saved model configurations and training logic.
    * `modules/`: Modular code for feature extraction.
    * `notebooks/`: Full Experimental research and full analysis (highly recommended you look).
    * `paper_reconstruction.py`: Implementation of the original algorithm.
    * `paper_improvement.py`: Implementation of our enhanced features and models.
* **`data/`**: Dataset information and preprocessing scripts.
    * `raw_videos/`: Video source files (not tracked on GitHub).
    * `metadata.csv`: Mapping of videos to activity labels.
* **`docs/`**: Reports and project documentation.
    * `ai_assistance_log.md`: Mandatory transparency log for all AI-assisted steps.
    * `final_report.pdf`: Detailed project summary, methodology, and results.
    * `slides.pdf`: Presentation slides used in class.
* **`results/`**: Automatically generated images, plots, and metrics.
* **`requirements.txt`**: List of dependencies for reproducibility.
