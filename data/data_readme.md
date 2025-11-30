# Dataset

This project uses the [GPR 1200 Dataset](https://www.kaggle.com/datasets/mathurinache/gpr1200-dataset) for testing.

## Download and Setup Instructions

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
