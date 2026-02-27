# D2VP: Data Diagnosis & Visualization Platform

A visual-first platform for diagnosing **Data Distribution Mismatch (DDM)** toward reliable machine learning in materials science.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey" alt="Platform">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

## ✨ Key Features

| Module | Description |
|--------|-------------|
| **Global Visualization** | PCA · t-SNE · UMAP multi-lens projection of high-dimensional feature spaces |
| **Redundancy-Reduced Sampling** | Distill representative core subsets via cluster-based, diversity, or random strategies |
| **Exploration-Based Sampling** | Auto/manual detection of data voids with actionable experimental coordinates |
| **Split-Violin Diagnosis** | Feature-by-feature distributional comparison with Wasserstein distance annotation |
| **Comparative Distribution Plot** | Co-project training and prediction sets to assess extrapolation risk |
| **Sampling Efficiency** | Evaluate the trade-off between dataset size and model performance |
| **Augmented Data PCA** | Visualize newly generated supplementary points in the feature space |
| **Exploration Impact** | Quantify error reduction from targeted data acquisition |

## 🚀 Quick Start

### For Windows Users (Recommended)

1. Download `D2VP.exe` from the [Releases](https://github.com/Weijie-Yang/D2VP/releases) page.
2. Double-click to launch — no installation required.

### From Source

```bash
# Clone the repository
git clone https://github.com/Weijie-Yang/D2VP.git
cd D2VP

# Create virtual environment
python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run
python D2VP.py
```

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| pandas | Data handling and CSV I/O |
| numpy | Numerical operations |
| scikit-learn | PCA, t-SNE, KMeans, StandardScaler |
| matplotlib | Visualization engine |
| seaborn | Statistical plotting |
| scipy | Wasserstein distance, Delaunay triangulation |
| Pillow | Image processing |
| umap-learn | UMAP dimensionality reduction |
| xgboost | Exploration impact analysis |

## 🎬 Video Tutorials

Supplementary demonstration videos are available in the `subtitles/` directory and on the Releases page:

1. **Main Interface & Global Visualization**
2. **Redundancy-Reduced Sampling**
3. **Exploration-Based Sampling**
4. **Split-Violin Feature Diagnosis**
5. **Comparative Distribution Analysis**

## 📄 Citation

If you use D2VP in your research, please cite:

```bibtex
@article{shao2026d2vp,
  title={D2VP: A Visual-First Platform for Diagnosing Data Distribution Mismatch toward Reliable Machine Learning in Materials Science},
  author={Shao, Xuqiang and Dong, Zhaoyan and Yao, Tongao and Ma, Piao and Li, Hao and Yang, Weijie},
  year={2026}
}
```

## 📝 License

This project is licensed under the MIT License.
