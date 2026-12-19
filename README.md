# Autonomous Car Racing with CNN (`CarRacing-v3`)

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-CNN-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CarRacing--v3-0081A5)](https://gymnasium.farama.org/environments/box2d/car_racing/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Vision-based autonomous driving agent in Gymnasium [`CarRacing-v3`](https://gymnasium.farama.org/environments/box2d/car_racing/), trained via **behavioral cloning / imitation learning** using a Convolutional Neural Network (CNN) to predict discrete steering, throttle, and braking commands directly from raw `96×96` RGB frames.

<p align="center">
  <img src="demo.gif" alt="CNN agent driving in Gymnasium CarRacing-v3" width="480"/>
</p>

---

## Overview

- **Task:** 5-class image classification (`Do nothing`, `Steer left`, `Steer right`, `Accelerate`, `Brake`) mapped to continuous Box2D control inputs during closed-loop simulation.
- **Dataset:** 9,118 labeled `96×96` PNG frames (`6,369` training / `2,749` validation) captured from the 2D racing environment.
- **Preprocessing pipeline:**
  1. Mask green grass pixels to white (`[255, 255, 255]`) to remove background clutter.
  2. Normalize gray road tones to a uniform value for track contrast consistency.
  3. Convert to grayscale (and expand back to 3 channels for model compatibility).
  4. Blank out the bottom `12×96` HUD/dashboard strip (`[0, 0, 0]`).
  5. Normalize pixel intensities to `[0, 1]`.

---

## CNN Architecture

Implemented in TensorFlow/Keras (`code/HW2.ipynb`) with Adam optimizer and categorical cross-entropy loss:

| Stage | Layer Configuration |
|---|---|
| Input | `96 × 96 × 3` normalized frame |
| Conv Block 1 | `Conv2D(16, 3×3, ReLU)` → `MaxPooling2D(2×2)` |
| Conv Block 2 | `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)` |
| Conv Block 3 | `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)` |
| Conv Block 4 | `Conv2D(128, 3×3, ReLU)` → `MaxPooling2D(2×2)` |
| Head | `Flatten` → `Dense(256, ReLU)` → `Dropout(0.5)` → `Dense(5, Softmax)` |

---

## Validation Results

Evaluated on the `2,749`-frame held-out validation split (details, curves, and confusion matrix in [`Racing car with CNN.pdf`](Racing%20car%20with%20CNN.pdf)):

| Class | Action | Precision | Recall | F1-Score | Support |
|---:|---|---:|---:|---:|---:|
| 0 | Do nothing | 0.00 | 0.00 | 0.00 | 133 |
| 1 | Steer left | 0.45 | 0.36 | 0.40 | 275 |
| 2 | Steer right | 0.50 | 0.68 | 0.58 | 406 |
| 3 | Accelerate (Gas) | 0.80 | 0.84 | 0.82 | 1,896 |
| 4 | Brake | 0.00 | 0.00 | 0.00 | 39 |
| **Overall** | **Accuracy / Weighted Avg** | **0.67** | **0.71** | **0.69** | **2,749** |

> **Note:** Overall validation accuracy is **71%**. Underrepresented classes (`Do nothing`, `Brake`) reflect the strong natural imbalance of expert racing demonstrations; future work includes class weighting / oversampling and closed-loop RL fine-tuning.

---

## Quickstart

### 1. Install dependencies
```bash
pip install "gymnasium[box2d]" tensorflow opencv-python numpy
```

### 2. Run the trained CNN policy in `CarRacing-v3`
```bash
# Default model (code/my_model.h5)
python code/play_policy_discrete.py

# Or pass a specific model file
python code/play_policy_discrete.py code/my_model_deep.h5
```

---

## Repository Structure

```text
play-videogame-car-with-CNN/
├── demo.gif                         # Preview clip of the CNN driving in CarRacing-v3
├── rl-video-episode-0.mp4           # Full 20s evaluation video (50 FPS)
├── Racing car with CNN.pdf          # Full technical report (dataset, CNN, confusion matrix)
├── LICENSE                          # MIT License
└── code/
    ├── HW2.ipynb                    # Data preprocessing, CNN training, and evaluation notebook
    ├── play_policy_discrete.py      # Closed-loop Gymnasium runner with discrete→continuous mapping
    ├── play_policy_template.py      # Base policy evaluation template
    ├── my_model.h5                  # Trained Keras CNN weights
    ├── my_model_deep.h5             # Deeper CNN checkpoint
    ├── train/                       # Training split (96×96 labeled frames)
    └── test/                        # Validation split
```

---

## Author

**Karim Laiti** — M.Sc. Control & Robotics Engineering, Sapienza University of Rome.
