# ASL_Recognition

American Sign Language (ASL) video recognition using an R3D-18 (3D ResNet) model trained on pre-extracted frame caches.

This model is aimed at general conversations as well as for conversations with healthcare personell.

This repository provides:
- a unified training and evaluation script
- a lightweight inference demo mode
- a pretrained checkpoint stored with Git LFS
- a minimal frame cache for demonstration

## Requirements

- Python 3.9 or newer
- pip (Python package installer)
- Git
- Git LFS (for downloading the pretrained model)


## Install & run

### Clone the repository

Run the following command to clone the repository:

`git clone git@github.com:Kont-er/ASL_Recognition.git`

Then change into the project directory:

`cd ASL_Recognition`

### Install dependencies
`pip install -r requirements.txt`

### Download pretrained model (Git LFS must be installed)
`git lfs pull`

### Run demo (inference only)
`python demo.py --demo --demo_n 20`


## Demo mode

Demo mode runs inference using the pretrained model and a small number of cached videos.
The script automatically filters samples to those with valid frame_cache entries.

Output includes:
- true label indices
- predicted label indices
- corresponding class names

## Training
The repository includes a full training pipeline, but training is not possible as this repo *does not* contain enough cached videos.

Training requires:
- a complete frame cache
- sufficient samples per class
- significant compute resources

To train:
python demo.py

The best checkpoint is saved to:
checkpoints_metrics/best_model_jpeg_safe_v3.pth

## License

This repository is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License.

It is intended for academic evaluation and demonstration purposes only.

