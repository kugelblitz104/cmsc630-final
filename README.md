# Content-Based Image Retrieval using Scale Invariant Feature Transform

**Authors:** Justin Jones, Micheal Ott

## Overview

This project features an implementation of Content-Based Image Retrieval (CBIR) using Scale Invariant Feature Transform (SIFT). The system allows users to build an index of images and query that index with test images to find relevant, similar images from the indexed dataset. The project also includes an implementation of the Color Histogram approach as a baseline for comparison and validation against the SIFT-based method.

**Why it matters:** Content-based image retrieval is essential for applications requiring image similarity search, such as reverse image search, medical image analysis, surveillance systems, and large-scale image database management. This implementation demonstrates both feature-based (SIFT) and color-based (histogram) approaches to CBIR.

## Software Requirements

- **Operating System:** Windows, macOS, or Linux
- **Python Version:** Python 3.13 or higher
- **Key Libraries and Frameworks:**
  - OpenCV (opencv-python >= 4.12.0.88) - For SIFT feature extraction and image processing
  - NumPy (>= 2.2.6) - For numerical computations and array operations
  - Matplotlib (>= 3.10.7) - For visualization of results
  - tqdm (>= 4.67.1) - For progress tracking
  - Jupyter/IPython (ipykernel >= 7.1.0, ipywidgets >= 8.1.8) - For interactive notebooks

## Installation

This project uses [uv](https://docs.astral.sh/uv/getting-started/installation/) for package management. Project requirements are detailed in the `pyproject.toml` file.

### Step 1: Install uv package manager

```bash
pip install uv
```

### Step 2: Install project dependencies

```bash
uv sync
```

This command will create a virtual environment and install all project dependencies as specified in `pyproject.toml`.

## Dataset

This project uses the [GPR 1200 Dataset](https://www.kaggle.com/datasets/mathurinache/gpr1200-dataset) for testing.

### Download and Setup Instructions

**Using PowerShell:**

```powershell
cd data
uv run kaggle datasets download mathurinache/gpr1200-dataset
Expand-Archive -Path gpr1200-dataset.zip -DestinationPath .
```

**Using Bash:**

```bash
cd data
uv run kaggle datasets download mathurinache/gpr1200-dataset
unzip gpr1200-dataset.zip
```

### Custom Datasets

You can drop your images into `data/images/` for testing, or specify a custom image directory when initializing the index in your code.

## Execution Steps

A sample execution path is included in the `cbir_testing.ipynb` Jupyter notebook in the `testing/` directory. Follow these steps to use the CBIR system:

### 1. Initialize the CBIR System

```python
from src.cbir.cbir import CBIR_SIFT
from pathlib import Path

# Create a CBIR instance
cbir = CBIR_SIFT(n_features=500)
```

**Parameters:**

- `n_features` (int): Maximum number of SIFT features to extract per image (default: 500)
- `index_path` (Path): Location to save/load the image index (default: `data/sift_index.pkl`)

### 2. Build an Index

```python
# Build index from a directory of images
image_dir = Path("data/images")
cbir.build_index(image_dir)

# Save the index for later use
cbir.save_index()
```

### 3. Query the Index

```python
# Query with a test image
query_image = Path("data/images/sample_query.jpg")
results = cbir.search(query_image, top_k=5)

# Results returns a list of (image_path, similarity_score) tuples
for image_path, score in results:
    print(f"{image_path}: {score:.2f}")
```

### 4. Visualize Results

```python
from src.cbir.cbir import CBIR_SIFT

# Visualize query results (if using matplotlib)
cbir.visualize_results(query_image, results, num_results=5)
```

### Example Workflow in Notebook

See `testing/cbir_testing.ipynb` for a complete working example with:

- Image loading and preprocessing
- Index building
- Query execution
- Results visualization
- Performance comparison between SIFT and Color Histogram methods

## Project Structure

```text
cmsc630-final/
├── README.md                   # Project documentation (this file)
├── pyproject.toml              # Python project configuration and dependencies
├── data/                       # Data directory
│   ├── images/                 # Directory for test images
│   ├── results/                # Output results
│   │   ├── hist/               # Color histogram results
│   │   └── sift/               # SIFT results
│   └── data_readme.md          # Dataset documentation
├── src/
│   └── cbir/
│       ├── __init__.py         # Package initialization
│       ├── cbir.py             # Main CBIR SIFT implementation
│       └── img_hist.py         # Color histogram baseline implementation
└── testing/
    └── cbir_testing.ipynb      # Jupyter notebook with usage examples and 
```

## Known Issues or Limitations

- **Large Dataset Performance:** For very large image datasets (10,000+ images), indexing may take considerable time and memory. Consider implementing incremental indexing or using GPU acceleration for production use.
- **Image Format Support:** Currently supports common image formats (JPG, PNG, etc.). Some specialized formats may require additional preprocessing.
- **SIFT Limitations:** SIFT features work best with images containing distinctive patterns. Highly uniform or texture-poor images may yield poor results.
- **Color Histogram Baseline:** The color histogram approach is sensitive to lighting changes and rotations. It serves primarily as a baseline for comparison.
- **Parameter Tuning:** The default parameters (500 features, specific matching thresholds) may need adjustment depending on your specific dataset and use case.

## Acknowledgments and Credits

- **SIFT Algorithm:** Original algorithm by David G. Lowe (1999, 2004) - "Distinctive Image Features from Scale-Invariant Keypoints"
- **GPR 1200 Dataset:** Provided by Mathurin Aché on Kaggle
- **uv Package Manager:** Astral for the fast Python package manager
