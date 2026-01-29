# Improving Stereo Block Matching via Consistency Constraints and Edge-Aware Filtering

This project extends a baseline stereo vision pipeline to improve disparity estimation and 3D reconstruction stability.
The baseline implementation is adapted from the open-source **CaliCam** framework.

We propose a refined stereo matching method based on Semi-Global Block Matching (SGBM) with additional geometric and edge-aware constraints.

---

## 1. Baseline System

The baseline system is adapted from:

**CaliCam – Stereo Camera Calibration and Visualization Framework**  
https://github.com/astar-ai/calicam

The original pipeline provides:
- Fisheye stereo calibration
- Image rectification
- Disparity visualization using block matching

However, the baseline disparity estimation suffers from:
- Noisy matches
- Geometrically inconsistent disparities
- Ray-like artifacts in 3D reconstruction

---

## 2. Input Images and Rectification

The original stereo images are captured using a fisheye camera setup.
Before disparity estimation, fisheye images are rectified into a perspective view using calibrated camera parameters.

### Original Fisheye Image
![Original Fisheye Image](images/fisheye_img.png)

### Rectified Image
![Rectified Image](images/rectified_img.png)

Rectification ensures that corresponding points in the stereo pair are approximately aligned along horizontal scanlines, enabling block-based stereo matching.

---

## 3. Proposed Method

We improve the baseline stereo matching by introducing:

- **Left–Right Consistency Check**  
  Removes geometrically invalid disparities that do not agree between left-to-right and right-to-left matching.

- **Edge-Aware Filtering**  
  Suppresses weak and noisy disparities near strong image edges while preserving valid depth discontinuities.

- **Selective Median Refinement**  
  Applies median filtering only to valid disparity regions to remove isolated outliers without oversmoothing the entire disparity map.

The goal is to trade some disparity density for **improved geometric stability** in 3D reconstruction.

---

## 4. Disparity Map Comparison

### Baseline Disparity (Block Matching)
![Baseline Disparity](images/original_disparity.png)

### Proposed Disparity (Consistency-Constrained SGBM)
![Proposed Disparity](images/improved_disparity.png)

The baseline disparity map contains significant noise and inconsistent regions.
The proposed method produces a cleaner disparity map with fewer mismatches, at the cost of removing unreliable regions.

---

## 5. 3D Reconstruction Results

### Baseline 3D Reconstruction
![Baseline 3D Reconstruction](images/original_3d.png)

### Proposed 3D Reconstruction
![Proposed 3D Reconstruction](images/improved_3d.png)

The baseline 3D reconstruction exhibits ray-like artifacts caused by incorrect disparities.
The proposed method significantly reduces these artifacts, resulting in a more stable and interpretable 3D point cloud.

---

## 6. Installation (Conda)

This project uses a Conda environment to ensure reproducibility.

### Create the environment

conda env create -f environment.yml

### Activate the environment

conda activate stereo-vision

## 7. Usage

Run the main script:

python calicam.py

### Controls
- Use the provided trackbars to adjust stereo and rectification parameters.
- Press **3** to visualize the 3D point cloud.
- Press **q** or **ESC** to exit.

## 8. References

- D. Scharstein and R. Szeliski, *A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms*, IJCV, 2002.
- H. Hirschmüller, *Stereo Processing by Semi-Global Matching and Mutual Information*, IEEE TPAMI, 2008.
- ASTAR AI Group, *CaliCam*, https://github.com/astar-ai/calicam

