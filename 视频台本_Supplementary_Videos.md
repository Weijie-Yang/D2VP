# D2VP 补充视频台本（Supplementary Videos 1-5）

> 本文档为五个补充视频的分镜台本。每个视频包含：场景编号、画面描述、操作步骤和预期时长。  
> 所有视频均为**无声录屏**，配以**字幕说明**和**鼠标指引**。  
> 推荐分辨率：1920×1080，帧率：30fps，格式：MP4

---

## Supplementary Video 1: Main Interface & Global Visualization

**对应论文章节：** S2.2.1 / Figure S1  
**视频描述：** A demonstration of the main interface and the "Global Visualization" module.  
**预计时长：** 2–3 分钟

| 场景 | 画面 / 操作 | 字幕文本 | 时长 |
|------|-------------|---------|------|
| 1.1 | 双击 D2VP.exe 启动程序，展示欢迎页面 | **"Launching the D2VP platform"** | 5s |
| 1.2 | 停留在 Welcome 页面，缓慢移动鼠标展示三张功能卡片 (Diagnose / Visualize / Sample) | **"The Welcome page provides an overview of D2VP's three core capabilities: Diagnose, Visualize, and Sample."** | 8s |
| 1.3 | 点击顶部导航栏 **"Global View"** 按钮，切换到全局可视化页面 | **"Navigate to the Global Visualization module from the top navigation bar."** | 5s |
| 1.4 | 点击左侧 **"Load Training Set"** 按钮 | **"Step 1: Load a training dataset in CSV format."** | 3s |
| 1.5 | 在文件选择对话框中选择示例数据集（如 `test_data.csv`），点击打开 | **"Select a CSV file. The platform accepts any tabular dataset with numerical features."** | 8s |
| 1.6 | 展示加载成功的弹窗信息（样本数、特征数） | **"The platform reports the number of samples and features. Missing values are automatically handled."** | 6s |
| 1.7 | 在左侧控制面板，展示 "Dimensionality Reduction" 下拉框，依次展开选项：t-SNE / PCA / UMAP | **"Step 2: Select a dimensionality reduction method. Three options are available: PCA, t-SNE, and UMAP."** | 8s |
| 1.8 | 选择 **t-SNE**，perplexity 保持默认 30，点击 **"Run Global Projection"** | **"Run the projection. For t-SNE, the perplexity parameter can be adjusted (default: 30)."** | 5s |
| 1.9 | 等待进度条完成，展示生成的 2D 散点图 | **"The high-dimensional feature space is projected into an intuitive 2D visualization."** | 10s |
| 1.10 | 将鼠标悬停在散点图上的不同点位，展示 tooltip 信息 | **"Hover over any point to inspect its feature values. This enables interactive data exploration."** | 10s |
| 1.11 | 切换下拉框为 **PCA**，重新点击 Run，展示 PCA 结果 | **"Switch to PCA for a global linear projection that captures the dominant variance structure."** | 10s |
| 1.12 | 切换下拉框为 **UMAP**，重新点击 Run，展示 UMAP 结果 | **"UMAP balances local and global topology, enabling scalable visualization of large datasets."** | 10s |
| 1.13 | 点击 **"Export Image"** 按钮，保存高分辨率图片 | **"Export publication-quality images (300 DPI) for use in reports or manuscripts."** | 8s |
| 1.14 | 回到全局视图，画面静止 2 秒 | **"The Global Visualization module provides the foundational analytical canvas for all subsequent analyses."** | 5s |

---

## Supplementary Video 2: Redundancy-Reduced Sampling

**对应论文章节：** S2.2.2 / Figure S2 / 主文 Figure 2  
**视频描述：** A walkthrough of the "Redundancy-Reduced Sampling" function for optimizing dataset size.  
**预计时长：** 2–3 分钟

| 场景 | 画面 / 操作 | 字幕文本 | 时长 |
|------|-------------|---------|------|
| 2.1 | 确保已加载数据并完成全局投影（承接 Video 1），点击导航栏 **"Reduce Sample"** | **"Navigate to the Redundancy-Reduced Sampling module."** | 5s |
| 2.2 | 展示当前页面布局：左侧控制面板、中央可视化区域、右侧数据表 | **"The module interface: controls (left), visualization (center), and selected samples table (right)."** | 6s |
| 2.3 | 在控制面板中设置采样数量（如 200），鼠标指向输入框 | **"Step 1: Specify the desired number of representative samples."** | 5s |
| 2.4 | 展示采样方法下拉框：Cluster-based / Diversity / Random，依次展开说明 | **"Step 2: Choose a sampling strategy. Cluster-based sampling partitions the space and selects centroids; Diversity sampling maximizes pairwise distances; Random sampling provides an unbiased baseline."** | 12s |
| 2.5 | 选择 **Cluster-based**，点击执行按钮 | **"Execute cluster-based sampling to identify a representative core subset."** | 3s |
| 2.6 | 展示结果：蓝色点（被选中）vs 灰色点（未选中）的散点图 | **"The selected core set (blue) is overlaid on the full dataset (grey). Note how the core preserves the topological structure of the original data."** | 10s |
| 2.7 | 鼠标滚动右侧数据表，展示被选中样本的特征值 | **"The table on the right provides a detailed list of selected data points for inspection."** | 8s |
| 2.8 | 切换采样方法为 **Diversity**，重新执行，展示不同结果 | **"Compare: Diversity sampling selects structurally distinct samples by maximizing coverage."** | 10s |
| 2.9 | 点击导出按钮，保存选中子集为 CSV | **"Export the selected subset as a CSV file for downstream model training."** | 6s |
| 2.10 | 画面静止 | **"Redundancy-reduced sampling enables a >60% reduction in dataset size with negligible impact on predictive accuracy."** | 6s |

---

## Supplementary Video 3: Exploration-Based Sampling

**对应论文章节：** S2.2.3 / Figure S3 / 主文 Figure 3  
**视频描述：** A demonstration of the "Exploration-Based Sampling" function for guiding new experiments.  
**预计时长：** 3–4 分钟

| 场景 | 画面 / 操作 | 字幕文本 | 时长 |
|------|-------------|---------|------|
| 3.1 | 点击导航栏 **"Explore Sample"** | **"Navigate to the Exploration-Based Sampling module."** | 5s |
| 3.2 | 展示页面布局：散点图上可见明显的"数据空洞（data voids）" | **"The visualization reveals sparse regions ('data voids') in the feature space where the model may be unreliable."** | 8s |
| **自动模式演示** | | | |
| 3.3 | 在控制面板中选择 **"Auto"** 模式 | **"Mode 1 — Automated: The platform uses Delaunay triangulation to detect the largest empty regions."** | 6s |
| 3.4 | 点击执行自动检测按钮 | **"Run automated void detection."** | 3s |
| 3.5 | 展示结果：红色星号标记出的候选补充点出现在空洞区域 | **"Candidate points (red stars) are automatically proposed in the largest data voids."** | 8s |
| 3.6 | 鼠标悬停在红色星号上，展示其高维特征向量坐标 | **"Each candidate provides a concrete quantitative coordinate for a new experiment or simulation."** | 8s |
| **手动模式演示** | | | |
| 3.7 | 切换为 **"Manual"** 模式 | **"Mode 2 — Manual: Domain experts can select anchor points based on their intuition."** | 5s |
| 3.8 | 在散点图上依次点击三个锚点（选择空洞边界处的点） | **"Step 1: Select three 'Anchor Points' that bound the target void on the plot."** | 10s |
| 3.9 | 展示三角形连线和计算出的重心（理论候选点） | **"Step 2: D2VP computes the barycenter of the anchors' high-dimensional feature vectors — the 'Theoretical Candidate'."** | 8s |
| 3.10 | 新的候选点出现在散点图上 | **"The resulting candidate provides a precise experimental target within the sparse region."** | 6s |
| 3.11 | 展示右侧表格中的所有补充点列表 | **"All proposed candidates are listed with their full feature vectors for export."** | 6s |
| 3.12 | 点击导出按钮，保存补充点 CSV | **"Export the recommended points to guide your next experimental campaign."** | 5s |
| 3.13 | 画面静止 | **"Exploration-based sampling translates visual insight into actionable experimental coordinates. Adding just 10% of targeted data can reduce model error by over 80%."** | 8s |

---

## Supplementary Video 4: Feature-Level Credibility Analysis (Split-Violin Diagnosis)

**对应论文章节：** S2.2.4 / Figure S4 / 主文 Figure 4  
**视频描述：** A guide to using the "Feature-Level Credibility Analysis" (Split-Violin Diagnosis) tool.  
**预计时长：** 2–3 分钟

| 场景 | 画面 / 操作 | 字幕文本 | 时长 |
|------|-------------|---------|------|
| 4.1 | 点击导航栏 **"Split-Violin"** | **"Navigate to the Split-Violin Diagnosis module for feature-level credibility analysis."** | 5s |
| 4.2 | 展示页面布局：左侧控制面板、中央空白可视化区域 | **"This module compares feature distributions between a training set and a prediction set."** | 5s |
| 4.3 | 点击 **"Load Training Set"** 按钮，选择训练集 CSV 文件 | **"Step 1: Load the training dataset."** | 8s |
| 4.4 | 点击 **"Load Prediction Set"** 按钮，选择预测集 CSV 文件 | **"Step 2: Load the prediction (or test) dataset for comparison."** | 8s |
| 4.5 | 点击 **"Generate Diagnosis"** 或类似执行按钮 | **"Step 3: Generate the feature-by-feature diagnostic report."** | 5s |
| 4.6 | 展示生成的分裂小提琴图矩阵：绿色（训练集）在左、蓝色（预测集）在右 | **"The platform generates split-violin plots for each feature. Training data (green, left) vs. Prediction data (blue, right)."** | 10s |
| 4.7 | 缓慢滚动或缩放图表，依次展示各特征的分布对比 | **"Each subplot contrasts one feature's distribution. Embedded box plots indicate interquartile range and median."** | 12s |
| 4.8 | 鼠标指向 Wasserstein Distance 标注值（如 W-dist = 0.5411） | **"The Wasserstein distance quantifies distributional divergence. A larger value indicates a more significant distributional shift."** | 8s |
| 4.9 | 高亮展示 W-dist 最大的特征（如 Al、Ni） | **"Features with the highest Wasserstein distances (e.g., Al: 0.5411, Ni: 0.2795) indicate severe distributional mismatch — flagging high-risk extrapolation."** | 10s |
| 4.10 | 画面静止 | **"Feature-level diagnosis pinpoints exactly which features contribute most to out-of-distribution risk, enabling targeted assessment of model reliability."** | 8s |

---

## Supplementary Video 5: Global Credibility Analysis (Comparative Distribution Plot)

**对应论文章节：** S2.2.5 / Figure S5 / 主文 Figure 5  
**视频描述：** A guide to using the "Global Credibility Analysis" (Comparative Distribution Plot) tool.  
**预计时长：** 2–3 分钟

| 场景 | 画面 / 操作 | 字幕文本 | 时长 |
|------|-------------|---------|------|
| 5.1 | 点击导航栏 **"Distribution"** | **"Navigate to the Comparative Distribution Plot module for global credibility analysis."** | 5s |
| 5.2 | 展示页面布局：已有训练集数据的全局投影（绿色点） | **"This module co-projects training and prediction sets into a shared low-dimensional space."** | 6s |
| 5.3 | 确保训练集已加载并完成降维。如果尚未完成，先在 Global View 中执行 | **"Prerequisite: Ensure a training set projection exists from the Global Visualization module."** | 5s |
| 5.4 | 点击 **"Load Prediction Set"** 按钮，选择预测集 CSV 文件 | **"Step 1: Load the prediction dataset to compare against the training distribution."** | 8s |
| 5.5 | 点击执行按钮，展示预测集叠加到训练集上的散点图 | **"The prediction set (blue) is co-projected onto the training set (green) within the same feature space."** | 8s |
| 5.6 | 展示典型的"高风险"场景：蓝色点和绿色点完全分离 | **"Scenario A — High Risk: Large-scale spatial separation indicates the model operates in a fundamentally dissimilar feature space (out-of-distribution)."** | 10s |
| 5.7 | （可选）加载另一组数据，展示"表面安全但实际有风险"的场景 | **"Scenario B — Hidden Risk: Even with apparent overlap, top candidates (red stars) may cluster at the feature-space periphery."** | 10s |
| 5.8 | 切换降维方法为 **PCA**，重新执行，展示不同视角 | **"Switch to PCA for a macroscopic view based on global variance."** | 8s |
| 5.9 | 切换降维方法为 **UMAP**，重新执行 | **"UMAP preserves both local and global topology for a balanced perspective."** | 8s |
| 5.10 | 切换降维方法为 **t-SNE**，重新执行 | **"t-SNE resolves fine-grained local clusters. Using all three methods provides a comprehensive multi-lens diagnostic."** | 8s |
| 5.11 | 点击 **"Export Image"**，保存结果 | **"Export the comparative distribution plot for your manuscript or report."** | 5s |
| 5.12 | 画面静止 | **"Global Credibility Analysis transforms the abstract challenge of defining a model's applicability domain into a straightforward, evidence-based visual task."** | 8s |

---

## 通用制作规范

### 录屏设置
- **分辨率**：1920 × 1080（全屏或窗口最大化）
- **帧率**：30 fps
- **格式**：MP4 (H.264)
- **工具推荐**：OBS Studio / ShareX / Bandicam

### 字幕规范
- 字体：Arial 或 Roboto，18-20pt，白色带深色描边
- 位置：底部居中，距底部约 10% 高度
- 显示时间：与操作同步，每条字幕至少停留 3-4 秒

### 鼠标操作规范
- 鼠标移动速度适中，避免急速跳动
- 点击前在目标按钮上停留 0.5-1 秒
- 重要操作前，鼠标做一个小幅"指向"动作引导视线

### 数据集建议
- Video 1-3：使用 `test_data.csv`（模拟数据集，四簇结构）
- Video 4-5：准备训练集 + 预测集两个文件（可使用 HEA 数据集或模拟数据）

### 命名规范
| 视频编号 | 文件名 | 时长 |
|---------|--------|------|
| Video 1 | `Supplementary_Video_1_Global_Visualization.mp4` | 2-3 min |
| Video 2 | `Supplementary_Video_2_Redundancy_Reduced_Sampling.mp4` | 2-3 min |
| Video 3 | `Supplementary_Video_3_Exploration_Based_Sampling.mp4` | 3-4 min |
| Video 4 | `Supplementary_Video_4_Split_Violin_Diagnosis.mp4` | 2-3 min |
| Video 5 | `Supplementary_Video_5_Comparative_Distribution.mp4` | 2-3 min |
