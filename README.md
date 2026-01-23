# ASL_Recognition

American Sign Language (ASL) video recognition using a 3D CNN (R3D-18) trained on pre-extracted frame caches.

This repository contains:
- the full training + evaluation pipeline
- a **demo mode** that runs inference using a pretrained model
- a **minimal frame cache** to keep the repository lightweight

The demo is designed to work even when the dataset JSON contains many classes (e.g. 136), but only a small number of cached videos are available.

---

## 📌 Project Overview

This project performs **video-based ASL classification** using:
- **R3D-18** (3D ResNet) from `torchvision`
- Uniform frame sampling from cached JPEG frames
- Robust handling of missing or corrupted frame data
- Mixed precision (AMP) training
- Class imbalance handling via weighted sampling

The model operates on **frame caches**, not raw video decoding at runtime.

---

## 📁 Repository Structure

```text
ASL_Recognition/
├── demo.py                         # Main training + demo script
├── ClassesTraining.json            # Dataset index (can contain many classes)
├── requirements.txt
├── README.md
├── checkpoints_metrics/
│   └── best_model_jpeg_safe_v3.pth # Pretrained model (Git LFS)
├── frame_cache/
│   ├── video_001/
│   │   ├── meta.json
│   │   ├── 000001.jpg
│   │   └── ...
│   └── ...
└── ForTraining/
    └── DEMOSET/
        └── video_001.mp4           # Placeholder files (existence only)
🚀 Demo Mode (Recommended)
Demo mode runs inference only using the pretrained model and a small number of cached videos.

It does not require:

full dataset

full frame cache

training

GPU

Run demo:
python demo.py --demo --demo_n 10
This will:

load the pretrained checkpoint

scan ClassesTraining.json

automatically select only samples that have valid cached frames

run inference on up to --demo_n videos

print predicted and ground-truth class names

🧠 Why the JSON Can Have 136 Classes but Only ~10 Videos
The dataset index (ClassesTraining.json) may reference many classes and thousands of videos.

Demo mode intelligently filters:

samples without a matching frame_cache/<video_name>/

samples without JPEG frames

This allows the repository to remain small while still demonstrating:

correct model loading

correct class mapping

correct inference logic

📦 Pretrained Model (Git LFS)
The pretrained model file is large and is stored using Git LFS:

checkpoints_metrics/best_model_jpeg_safe_v3.pth
Important
After cloning, Git LFS must be installed:

git lfs install
git lfs pull
Without this step, the model file will not be downloaded.

🛠 Installation
1. Clone the repository
git clone git@github.com:Kont-er/ASL_Recognition.git
cd ASL_Recognition
2. Install dependencies
pip install -r requirements.txt
3. (Optional) Faster JPEG decoding
pip install PyTurboJPEG
If unavailable, OpenCV decoding is used automatically.

🧪 Training (Optional)
The repository includes the full training pipeline.

⚠️ Training requires:

a full frame cache

sufficient samples per class

significant compute resources

To train:

python demo.py
The best model is saved to:

checkpoints_metrics/best_model_jpeg_safe_v3.pth
🧩 Key Features
Robust frame loading (handles missing / corrupted frames)

Uniform temporal sampling

Automatic padding / truncation to fixed clip length

AMP training support

WeightedRandomSampler for class imbalance

Confusion matrix + classification report export

📝 Notes
Raw videos are not decoded at runtime

ForTraining/ files only need to exist as paths

Frame caches must follow the naming format:

frame_cache/<video_stem>/000001.jpg
📄 License
This project is provided for research and educational purposes.

🙌 Acknowledgements
PyTorch

Torchvision

OpenCV

scikit-learn

📬 Questions
If you have questions about:

dataset formatting

frame cache generation

adapting the demo

reproducing training

feel free to open an issue.


---

If you want, I can also:
- tailor this README for **academic submission**
- simplify it for **recruiter/demo review**
- add a **one-command quickstart** badge
- generate a minimal `LICENSE` file

Just tell me.
