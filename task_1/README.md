# Task 1: Basics of Computer Vision and Data Augmentation

## Part 1: Core Concepts

### 1. What is Computer Vision?
- **Computer vision (CV)** extracts meaning or decisions from images/video (e.g., naming objects or locating defects), unlike simple image editing/filtering which only changes pixel appearance without understanding content.
- **Main tasks:**
  - **Classification:** Assigning one label to an image (e.g., *"this photo is a sunflower"*).
  - **Detection:** Locating objects with bounding boxes and labels (e.g., drawing boxes around every car and pedestrian on a street).
  - **Segmentation:** Labeling every individual pixel by class/instance (e.g., outlining road vs. sidewalk vs. vehicles).
  - **Tracking:** Following detected objects across video frames with consistent IDs (e.g., tracking a football player across a match).
- **Why vision is hard:** Changes in **lighting**, **viewpoint**, **occlusion** (objects partially blocked), and **background clutter** drastically alter raw pixel numbers even when the object is the same.

### 2. Images as Data
- An image is a NumPy array of numbers. A colour image has shape **`(height, width, channels)`** — rows first, columns second, colour channel third.
- Standard images use **`uint8`** (integers from **0 to 255**): `0` means no intensity (black) and `255` means full intensity (white if all channels are 255).
- **BGR vs. RGB:** OpenCV loads colour images in **BGR** order (`[Blue, Green, Red]`), while Matplotlib expects **RGB** (`[Red, Green, Blue]`). Forgetting to convert swaps reds and blues.
- **Grayscale:** Drops from 3 channels to **1 channel** `(height, width)` by combining colour channels with luminance weights so human-perceived brightness is preserved.
- **HSV:** Separates colour info from brightness — **Hue** (colour angle), **Saturation** (colour richness), and **Value** (brightness). OpenCV uses **`H: 0–179`**, **`S: 0–255`**, **`V: 0–255`** (halving the 0–360° hue wheel so it fits in `uint8`). Separating colour from brightness makes targeted colour/lighting edits much easier than in RGB.

### 3. Preprocessing, Augmentation & Normalisation
- **Preprocessing** runs deterministically on *every* image (e.g., resizing, converting BGR to RGB, normalising). **Augmentation** adds *random* variation during training so models generalize to unseen lighting, angles, and framing.
- **Label safety:** Some augmentations change the true class — e.g., flipping text horizontally makes it unreadable, rotating a `6` by 180° turns it into a `9`, or drastically shifting hue on flowers can break colour-based species cues.
- **Normalisation:** Scaling to `[0, 1]` or standardising per channel `(x - mean) / std` keeps input numbers small and balanced. Images **must be cast to float first** (`float32`), otherwise integer math destroys precision and **`uint8` overflow** wraps values past 255 back to 0 (e.g., `240 + 60` wraps to `44`, turning bright sky/petals into dark patches).

## Files
- [`cv_task_1.ipynb`](./cv_task_1.ipynb) — Stages 1–4 implementation (inspect, channels/colour spaces, 8 custom augmentations + random pipeline + harmful example, normalisation & `uint8` overflow demo) with outputs saved.
- `data/` *(local, gitignored)* — [Flowers Recognition dataset on Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition).
