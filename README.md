# Content-Based Image Retreival using Scale Invariant Feature Transform

**Authors:** Justin Jones, Micheal Ott

## Installation

This project uses [uv](https://docs.astral.sh/uv/getting-started/installation/) for package management. Please use the following commands to install and build the project:

```bash
pip install uv
uv sync
```

## Dataset

This project used [GPR 1200 Dataset](https://www.kaggle.com/datasets/mathurinache/gpr1200-dataset) for testing. Download and unzip using the following commands (using Powershell):

```powershell
cd data
uv run kaggle datasets download mathurinache/gpr1200-dataset
Expand-Archive -Path gpr1200-dataset.zip -DestinationPath .
```

If using Bash instead of Powershell:

```bash
cd data
uv run kaggle datasets download mathurinache/gpr1200-dataset
unzip gpr1200-dataset.zip
```

Testing notebook is setup such that you can drop your images into data/images, but you can put them anywhere and specify when you setup the index.
