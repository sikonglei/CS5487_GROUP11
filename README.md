# CS5487 Group 11 · Handwritten Digit Recognition / 手写数字识别

Classify one handwritten digit (0–9). Draw it, upload an image, or select a sample from Digits4000. The demo displays predictions from the original pixel SVM and the optimized SVM side by side.

识别一个 0–9 的手写数字。可以在画板上写、上传图片，或直接选择 Digits4000 样本。界面会并排显示原始像素 SVM 和优化 SVM 的预测。

## Run the demo / 运行演示

Use Python 3.12. Run these commands in PowerShell from the project directory.

使用 Python 3.12，在项目目录下打开 PowerShell 并运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

Both trained models and example images are included. To browse all 4,000 images, put the course-provided `digits4000.mat` next to `demo.py` or select it when asked. The command below prints one digit.

仓库含两个训练好的模型和演示图片。要浏览全部 4,000 张图片，把课程提供的 `digits4000.mat` 放在 `demo.py` 旁边，或在弹出的对话框中选择。下面的命令只输出一个数字。

```powershell
.\.venv\Scripts\python.exe predict.py examples/digit_7.png
```

## Reproduce the experiments / 复现实验

```powershell
.\.venv\Scripts\python.exe train.py --data digits4000.mat --out reproduced
.\.venv\Scripts\python.exe optimize.py --data digits4000.mat --out reproduced_optimized
```

Each trial used its official training split for five-fold cross-validation and its held-out split for scoring. The feature comparison was a follow-up on the same official splits.

每组实验都在官方训练划分内做五折交叉验证，在留出测试集上评分。特征优化是使用相同官方划分的后续实验。

| Model / 模型 | Trial 1 / 实验 1 | Trial 2 / 实验 2 | Mean / 平均 |
| --- | ---: | ---: | ---: |
| Euclidean 1-NN / 欧氏距离基线 | 91.35% | 91.85% | 91.60% |
| Logistic regression / 逻辑回归 | 88.70% | 88.55% | 88.625% |
| PCA + k-NN | 92.40% | 92.20% | 92.30% |
| Pixel RBF-SVM / 原始像素 | 94.50% | 94.10% | 94.30% |
| Deskewed HOG + RBF-SVM / 去倾斜梯度特征 | 97.30% | 97.65% | 97.475% |
| Deskewed HOG + pixels + RBF-SVM / 去倾斜梯度与像素 | **97.65%** | **98.30%** | **97.975%** |

See [RESULTS.md](RESULTS.md) for timings, error analysis, and the exact settings. / 运行时间、错分分析和参数见 [RESULTS.md](RESULTS.md)。

| File / 文件 | Purpose / 用途 |
| --- | --- |
| `demo.py`, `dataset_browser.py` | Demo and dataset browser / 演示界面和数据集选图 |
| `digit_data.py`, `digit_features.py` | Data loading, preprocessing, and features / 读取数据、预处理和特征提取 |
| `train.py`, `optimize.py` | Original experiments and feature comparison / 原始实验和特征优化 |
| `predict.py` | Single-image command / 单张图片预测 |

HOG follows the descriptor from [Dalal and Triggs](https://doi.org/10.1109/CVPR.2005.177), adapted for 28 × 28 digits. Models use [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html). / HOG 根据 Dalal 和 Triggs 的方法调整至 28 × 28 图片，分类模型使用 scikit-learn。

