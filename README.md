# Computer Vision: Classical & Deep Learning Approaches

Coursework for the **Image Processing and Computer Vision (IPCV)** course at the University of Bologna (UNIBO).

This repository contains two projects that span the full spectrum of computer vision — from classical feature-based methods to modern deep learning.

## Projects

### 1. Multi-Instance Object Detection with SIFT & Template Matching

**Notebook:** [`01_object_detection_sift.ipynb`](01_object_detection_sift.ipynb)

Detects multiple instances of known objects (book covers) within cluttered shelf scenes using classical computer vision techniques.

**Pipeline:**
- **SIFT** feature extraction and brute-force KNN matching with Lowe's ratio test
- **RANSAC-based homography** estimation to localize objects
- Geometric and color consistency verification (BGR-SIFT, HSV histogram comparison)
- Iterative keypoint masking to find multiple instances
- **Gradient-based salient region detection** and **sliding-window template matching** for refinement

**Key concepts:** Feature detection, descriptor matching, homography, RANSAC, template matching, non-maximum suppression

### 2. Pet Breed Classification with CNNs & Transfer Learning

**Notebook:** [`02_pet_breed_classification.ipynb`](02_pet_breed_classification.ipynb)

Classifies images into 37 cat and dog breeds from the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) using deep learning.

**Part 1 — Custom CNN from scratch:**
- `PetCNN_GAP` architecture with Global Average Pooling
- Training with **Mixup** augmentation, label smoothing, and learning rate scheduling
- **Ablation study** (7 variants): No Mixup, No BatchNorm, No Weight Decay, No LR Schedule, Shallower Network, No Augmentation, Single FC Head

**Part 2 — Transfer Learning:**
- **ResNet-18** fine-tuning with staged freeze/unfreeze strategy
- **Test-Time Augmentation (TTA)**
- Per-class accuracy analysis and confusion matrix visualization

**Key concepts:** CNN architecture design, data augmentation, ablation studies, transfer learning, fine-tuning strategies, TTA

## Tech Stack

| Tool | Module 1 | Module 2 |
|------|----------|----------|
| **Core** | OpenCV, NumPy, SciPy | PyTorch, Torchvision |
| **Visualization** | Matplotlib | Matplotlib, Seaborn |
| **Data** | — | Pandas, scikit-learn |
| **Runtime** | Google Colab | Google Colab (GPU) |

## Getting Started

Both notebooks are designed to run on **Google Colab**:

1. Upload the notebook to [Google Colab](https://colab.research.google.com/)
2. For Module 1, upload the dataset zip to your Google Drive
3. For Module 2, the dataset is cloned automatically from the course repository
4. Run all cells sequentially

To run locally, ensure you have the following installed:

```bash
pip install opencv-python numpy scipy matplotlib torch torchvision pandas scikit-learn seaborn tqdm pillow
```

## Authors

- **Yasaman Samadzadeh** — yasaman.samadzadeh@studio.unibo.it
- **Marco Borghi** — marco.borghi6@studio.unibo.it

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
