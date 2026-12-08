"""Load the official Digits4000 text archive and preprocess input images."""

from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy.io import loadmat


DIGITS = np.arange(10)
IMAGE_SIZE = 28


def load_dataset(source):
    source = Path(source)
    if source.suffix.lower() == ".mat":
        mat = loadmat(source, variable_names=["digits_vec", "digits_labels", "trainset", "testset"])
        data = {
            "pixels": mat["digits_vec"].T.astype(np.float32),
            "labels": mat["digits_labels"].ravel().astype(np.int64),
            "train": mat["trainset"].T.astype(np.int64),
            "test": mat["testset"].T.astype(np.int64),
        }
    else:
        data = load_text_data(source)

    pixels, labels = data["pixels"], data["labels"]
    if pixels.shape != (4000, 784) or labels.shape != (4000,):
        raise ValueError("Expected 4,000 labeled 28×28 images.")
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
        raise ValueError("Expected finite pixels in [0, 255].")
    if not np.array_equal(np.sort(labels), np.repeat(DIGITS, 400)):
        raise ValueError("Expected 400 labels per digit.")

    trials = []
    train, test = data["train"], data["test"]
    if train.shape != (2000, 2) or test.shape != (2000, 2):
        raise ValueError("Expected two sets of 2,000 indices in each split.")
    # 课程索引从 1 开始。校验每组恰好覆盖全部样本后，再转为 Python 的零基索引。
    for training, testing in zip(train.T, test.T):
        if not np.array_equal(np.sort(np.r_[training, testing]), np.arange(1, 4001)):
            raise ValueError("Each split must partition the one-based image indices.")
        trials.append((training - 1, testing - 1))
    return pixels / 255.0, labels, trials


def load_text_data(source):
    files = {
        "pixels": "digits4000_digits_vec.txt",
        "labels": "digits4000_digits_labels.txt",
        "train": "digits4000_trainset.txt",
        "test": "digits4000_testset.txt",
    }
    with ExitStack() as stack:
        if source.is_dir():
            paths = {path.name: path for path in source.rglob("digits4000_*.txt")}
            locations = {key: paths.get(name) for key, name in files.items()}
            open_file = lambda path: path.open("rb")
        else:
            archive = stack.enter_context(ZipFile(source))
            paths = {PurePosixPath(name).name: name for name in archive.namelist()}
            locations = {key: paths.get(name) for key, name in files.items()}
            open_file = archive.open

        data = {}
        for key, location in locations.items():
            if location is None:
                raise ValueError(f"Missing {files[key]} in {source}")
            with open_file(location) as stream:
                dtype = np.float32 if key == "pixels" else np.int64
                data[key] = np.loadtxt(stream, dtype=dtype)

    return data


def vector_to_image(vector):
    """The released vectors store each image in MATLAB column-major order."""
    pixels = np.rint(np.clip(vector, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels.reshape((IMAGE_SIZE, IMAGE_SIZE), order="F"))


def preprocess(path):
    """Convert one image of an isolated digit into the model's feature order."""
    with Image.open(path) as source:
        return preprocess_image(source)


def preprocess_image(source):
    """Apply the same preprocessing to a drawing or a file."""
    image = ImageOps.exif_transpose(source).convert("RGBA")
    alpha = np.asarray(image.getchannel("A"))
    gray = np.asarray(image.convert("L"))
    background_color = "white"
    if np.median(np.r_[alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]) < 128:
        visible = gray[alpha >= 128]
        if visible.size and np.median(visible) >= 128:
            background_color = "black"
    background = Image.new("RGBA", image.size, background_color)
    gray = Image.alpha_composite(background, image).convert("L")

    pixels = np.asarray(gray)
    border = np.r_[pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]]
    # 外部图片常为白底黑字，统一成模型训练时的黑底亮笔画。
    if np.median(border) >= 128:
        gray = ImageOps.invert(gray)
    values = np.asarray(gray, dtype=np.float32)
    background_level = float(np.median(np.r_[values[0], values[-1], values[:, 0], values[:, -1]]))
    values = np.maximum(values - background_level, 0)
    peak = float(values.max())
    if peak < 20:
        raise ValueError("The image appears blank or has very low contrast.")
    if gray.size == (IMAGE_SIZE, IMAGE_SIZE) and background_level == 0:
        return values.ravel(order="F") / 255.0

    mask = values >= max(16, 0.15 * peak)
    ys, xs = np.nonzero(mask)
    ink = Image.fromarray(np.rint(values * (255 / peak)).astype(np.uint8))
    # 保持笔画宽高比，以笔画像素的灰度重心对齐 28×28 画布。
    glyph = ink.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    scale = 20 / max(glyph.size)
    glyph = glyph.resize(tuple(max(1, round(size * scale)) for size in glyph.size),
                         Image.Resampling.LANCZOS)
    mass = np.asarray(glyph, dtype=np.float64)
    y_grid, x_grid = np.indices(mass.shape)
    target = (IMAGE_SIZE - 1) / 2
    x = round(target - (x_grid * mass).sum() / mass.sum())
    y = round(target - (y_grid * mass).sum() / mass.sum())
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    canvas.paste(glyph, (max(0, min(x, IMAGE_SIZE - glyph.width)),
                         max(0, min(y, IMAGE_SIZE - glyph.height))))
    return np.asarray(canvas, dtype=np.float32).ravel(order="F") / 255.0
