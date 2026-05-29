# Deep Learning Recommendation System

A deep learning-based recommendation system that combines multiple data sources (books, music, user interactions) to provide personalized recommendations.

## Project Structure

```
├── data/                          # Data directory
│   ├── books.csv                  # Books dataset
│   ├── spotify.csv                # Spotify music dataset
│   ├── final_interactions.csv      # User interaction data
│   └── u.item                      # Item information
├── image/                         # Project images/visualizations
├── Test/                          # Unit tests
│   ├── build_test.py
│   ├── data_test.py
│   ├── model_test.py
│   └── README.txt
├── wandb/                         # Weights & Biases experiment logs
├── build_data.py                  # Data building/preprocessing
├── data.py                        # Data loading utilities
├── model.py                       # Model architecture
├── train.py                       # Training script
├── eval.py                        # Evaluation script
├── recommend.py                   # Recommendation inference
├── cuda_check.py                  # CUDA configuration checker
├── visualization.ipynb            # Jupyter notebook for visualization
├── best_model.pth                 # Saved best model weights
├── requirement.txt                # Python dependencies
└── README.md                      # This file
```

## Requirements

- Python 3.8+
- PyTorch
- CUDA (optional, for GPU acceleration)
- See `requirement.txt` for full dependency list

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Set Up Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirement.txt
```

### 4. Check CUDA Configuration (Optional)
```bash
python cuda_check.py
```

## Usage

### Data Preparation

Prepare and build the dataset:
```bash
python build_data.py
```

This script processes raw data from the `data/` folder and prepares it for model training.

### Training

Train the model:
```bash
python train.py
```

**Training Configuration:**
- The script uses Weights & Biases (wandb) for experiment tracking
- Trained models are saved to `wandb/` directory
- Best model weights are saved as `best_model.pth`
- Check the script for hyperparameter configurations

### Evaluation

Evaluate the trained model:
```bash
python eval.py
```

This generates evaluation metrics on the test set.

### Make Recommendations

Generate recommendations for users:
```bash
python recommend.py
```

Specify user IDs and number of recommendations as needed.

### Visualization

View results and analysis in Jupyter:
```bash
jupyter notebook visualization.ipynb
```

## Testing

Run unit tests to verify functionality:
```bash
python -m pytest Test/
```

Or run individual tests:
```bash
python Test/build_test.py
python Test/data_test.py
python Test/model_test.py
```

## Model Architecture

The model is defined in `model.py` and combines:
- Deep learning layers for feature extraction
- Multi-source data integration (books, music, user interactions)
- Personalized recommendation generation

## Data Sources

- **Books Dataset** (`data/books.csv`): Book metadata and features
- **Spotify Dataset** (`data/spotify.csv`): Music tracks and audio features
- **User Interactions** (`data/final_interactions.csv`): User interaction history
- **Item Information** (`data/u.item`): Supplementary item data

## Experiment Tracking

Training experiments are logged using Weights & Biases (wandb):
- Each training run creates a folder in `wandb/run-*`
- Contains model checkpoints, config, and metrics
- Access logs at [wandb.ai](https://wandb.ai)

## Results

- Best model weights: `best_model.pth`
- See `wandb/` directory for detailed experiment results and logs
- View ablation results and logs in experiment tracking

## Quick Start Example

```bash
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Prepare data
python build_data.py

# 3. Train model
python train.py

# 4. Evaluate
python eval.py

# 5. Get recommendations
python recommend.py
```

## Troubleshooting

### CUDA Issues
Run `python cuda_check.py` to verify GPU setup. The model will fall back to CPU if CUDA is unavailable.

### Import Errors
Ensure all dependencies are installed:
```bash
pip install -r requirement.txt
```

### Data Not Found
Make sure the `data/` folder contains all required CSV files before running `build_data.py`.

## Notes

- Exclude `wandb/`, `data/`, and `*.pth` files from git using `.gitignore`
- Models are large files; consider using Git LFS for `best_model.pth` if needed
- Adjust hyperparameters in the training script based on your hardware

## License

Add license information here

## Contact

For questions or issues, please open an issue on GitHub.
