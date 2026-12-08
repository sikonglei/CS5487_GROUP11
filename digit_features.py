"""Stateless 28×28 deskewing and histogram-of-oriented-gradients descriptors."""

import numpy as np
from scipy.ndimage import map_coordinates


SIZE = 28
CELL = 7
BINS = 9
ROWS, COLS = np.indices((SIZE, SIZE), dtype=np.float32)


def deskew(vectors):
    """根据笔画的灰度矩估计倾斜程度，并用水平剪切校正。"""
    # 课程像素向量按列展开，交换两个坐标轴以恢复图片。
    images = np.asarray(vectors, dtype=np.float32).reshape(-1, SIZE, SIZE).swapaxes(1, 2)
    mass = images.sum(axis=(1, 2), keepdims=True).clip(1e-6)
    center_x = (images * COLS).sum(axis=(1, 2), keepdims=True) / mass
    center_y = (images * ROWS).sum(axis=(1, 2), keepdims=True) / mass
    vertical = ROWS - center_y
    covariance = (images * vertical * (COLS - center_x)).sum(axis=(1, 2), keepdims=True)
    variance = (images * vertical**2).sum(axis=(1, 2), keepdims=True)
    # 用 x 与 y 的协方差除以 y 方差估计斜率，限制剪切幅度。
    slant = np.clip(covariance / variance.clip(1e-6), -0.65, 0.65)
    source_x = COLS + slant * vertical
    indices = np.broadcast_to(np.arange(len(images), dtype=np.float32)[:, None, None], images.shape)
    return map_coordinates(images, (indices, np.broadcast_to(ROWS, images.shape), source_x),
                           order=1, mode="constant", prefilter=False)


def gradient_histogram(images):
    """返回每张去倾斜图的 324 维 HOG 描述。"""
    # 忽略梯度正负方向，并把每个像素的权重分给相邻两个方向桶。
    dy, dx = np.gradient(images, axis=(1, 2))
    magnitude = np.hypot(dx, dy)
    position = np.mod(np.arctan2(dy, dx), np.pi) * (BINS / np.pi)
    bin_floor = np.floor(position).astype(np.int16)
    fraction = position - bin_floor
    cells_per_side = SIZE // CELL
    cells = (ROWS.astype(int) // CELL) * cells_per_side + COLS.astype(int) // CELL
    offsets = ((np.arange(len(images))[:, None, None] * cells_per_side**2) + cells) * BINS
    length = len(images) * cells_per_side**2 * BINS
    hist = np.bincount((offsets + bin_floor % BINS).ravel(),
                       (magnitude * (1 - fraction)).ravel(), minlength=length)
    hist += np.bincount((offsets + (bin_floor + 1) % BINS).ravel(),
                        (magnitude * fraction).ravel(), minlength=length)
    hist = hist.reshape(-1, cells_per_side, cells_per_side, BINS)
    # 每四个相邻单元构成一个重叠块，执行 L2 归一化、截断和再次归一化。
    blocks = np.concatenate((hist[:, :-1, :-1], hist[:, :-1, 1:],
                             hist[:, 1:, :-1], hist[:, 1:, 1:]), axis=-1)
    blocks /= np.sqrt(np.sum(blocks**2, axis=-1, keepdims=True) + 1e-10)
    np.minimum(blocks, 0.2, out=blocks)
    blocks /= np.sqrt(np.sum(blocks**2, axis=-1, keepdims=True) + 1e-10)
    return blocks.reshape(len(images), -1)


def representation(vectors, mode="hybrid"):
    """Compute per-image features without learning statistics from any partition."""
    images = deskew(vectors)
    gradients = gradient_histogram(images)
    if mode == "hog":
        return gradients
    if mode != "hybrid":
        raise ValueError(f"Unknown feature representation: {mode}")
    pixels = images.reshape(len(images), -1)
    pixels = pixels / np.linalg.norm(pixels, axis=1, keepdims=True).clip(1e-6)
    # HOG 描述局部笔画方向，拼接的像素保留整体笔画位置。
    return np.hstack((gradients, 3 * pixels))
