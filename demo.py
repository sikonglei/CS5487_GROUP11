"""Interactive handwriting demo and experiment results for CS5487 Group 11."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, ttk
from zipfile import BadZipFile

import joblib
from PIL import Image, ImageDraw, ImageTk

from dataset_browser import DatasetBrowser
from digit_data import load_dataset, preprocess_image, vector_to_image


ROOT = Path(__file__).resolve().parent
BOARD = 240
INK = "#243cf1"
TEXT = "#152549"
MUTED = "#536583"
SURFACE = "#ffffff"
PAGE = "#edf3ff"


class Demo:
    def __init__(self, root, data_path=None):
        self.root = root
        self.data_path = data_path
        self.dataset = None
        self.dataset_browser = None
        self.base = joblib.load(ROOT / "results/digit_model.joblib")
        self.optimized = joblib.load(ROOT / "optimized/digit_model.joblib")
        self.base_metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
        self.opt_metrics = json.loads((ROOT / "optimized/metrics.json").read_text(encoding="utf-8"))
        self.root.title("手写数字识别 · CS5487 Group 11 · D 盘演示")
        self.root.geometry("960x625")
        self.root.minsize(800, 580)
        self.root.configure(bg=PAGE)

        header = tk.Frame(root, bg="#172a57", padx=28, pady=17)
        header.pack(fill="x")
        self.label(header, "手写数字识别", 22, "white", "#172a57", bold=True).pack(anchor="w")
        self.label(header, "CS5487  ·  Group 11  /  Digits4000", 10, "#cae0ff", "#172a57").pack(anchor="w")

        style = ttk.Style(root)
        style.configure("TNotebook", background=PAGE, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(17, 7), font=("Microsoft YaHei UI", 10))
        style.configure("Treeview", rowheight=34, font=("Microsoft YaHei UI", 10))
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, padx=22, pady=16)
        live = tk.Frame(tabs, bg=SURFACE, padx=24, pady=18)
        evidence = tk.Frame(tabs, bg=SURFACE, padx=24, pady=18)
        tabs.add(live, text="识别演示")
        tabs.add(evidence, text="实验结果")
        self.build_live(live)
        self.build_evidence(evidence)
        self.load_example()

    @staticmethod
    def label(parent, value, size=11, color=TEXT, bg=SURFACE, bold=False):
        return tk.Label(parent, text=value, fg=color, bg=bg,
                        font=("Microsoft YaHei UI", size, "bold" if bold else "normal"))

    def build_live(self, panel):
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        left = tk.Frame(panel, bg=SURFACE)
        left.grid(row=0, column=0, sticky="nw", padx=(0, 24))
        right = tk.Frame(panel, bg=SURFACE)
        right.grid(row=0, column=1, sticky="nsew")

        self.label(left, "输入一个数字", 15, bold=True).pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(left, width=BOARD, height=BOARD, bg="#f6f8fe", cursor="crosshair",
                                highlightbackground="#c4d0e8", highlightthickness=1)
        self.canvas.pack(anchor="w")
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.extend_stroke)
        self.canvas.bind("<ButtonRelease-1>", lambda _: self.recognize())
        controls = tk.Frame(left, bg=SURFACE)
        controls.pack(anchor="w", pady=(12, 5))
        ttk.Button(controls, text="识别", command=self.recognize).pack(side="left", padx=(0, 7))
        ttk.Button(controls, text="清空", command=self.clear).pack(side="left", padx=(0, 7))
        ttk.Button(controls, text="上传图片", command=self.choose_file).pack(side="left", padx=(0, 7))
        self.dataset_button = ttk.Button(controls, text="从数据集选图", command=self.open_dataset)
        self.dataset_button.pack(side="left")
        examples = tk.Frame(left, bg=SURFACE)
        examples.pack(anchor="w", pady=(6, 0))
        self.label(examples, "测试集样例", 10, MUTED).pack(side="left", padx=(0, 6))
        digits = ttk.Combobox(examples, values=tuple(range(10)), width=4, state="readonly")
        digits.current(7)
        digits.pack(side="left")
        digits.bind("<<ComboboxSelected>>", lambda _: self.load_example())
        self.digits = digits
        ttk.Button(examples, text="看改进样例", command=self.load_improvement).pack(side="left", padx=(9, 0))

        self.label(right, "识别结果", 15, bold=True).pack(anchor="w", pady=(0, 8))
        cards = tk.Frame(right, bg=SURFACE)
        cards.pack(fill="x")
        self.predictions = {}
        for column, (key, title, color) in enumerate(
            (("baseline", "原始像素 RBF‑SVM", "#eaf0fc"), ("optimized", "优化特征 RBF‑SVM", "#e5f7f1"))
        ):
            card = tk.Frame(cards, bg=color, padx=12, pady=10)
            card.grid(row=0, column=column, sticky="nsew", padx=(0, 8))
            cards.columnconfigure(column, weight=1)
            self.label(card, title, 10, MUTED, color, True).pack()
            self.predictions[key] = self.label(card, "—", 40, TEXT, color, True)
            self.predictions[key].pack()

        preview_line = tk.Frame(right, bg=SURFACE)
        preview_line.pack(anchor="w", pady=(19, 0))
        self.blank_preview = ImageTk.PhotoImage(Image.new("RGB", (84, 84), "#111831"))
        self.preview = tk.Label(preview_line, bg="#111831", image=self.blank_preview)
        self.preview.pack(side="left")
        self.label(preview_line, "  模型输入 · 28 × 28", 10, MUTED).pack(side="left")
        self.status = self.label(right, "", 10, MUTED)
        self.status.configure(justify="left", wraplength=350)
        self.status.pack(anchor="w", pady=(12, 0))
        self.clear()

    def build_evidence(self, panel):
        self.label(panel, "官方留出测试集", 15, bold=True).pack(anchor="w")
        self.label(panel, "每组 2,000 张。参数通过对应训练集的五折交叉验证选定。", 10, MUTED).pack(anchor="w", pady=(2, 10))
        table = ttk.Treeview(panel, columns=("method", "a", "b", "mean"), show="headings", height=6)
        for column, label, width in zip(("method", "a", "b", "mean"),
                                        ("模型", "实验 1", "实验 2", "平均准确率"),
                                        (310, 100, 100, 130)):
            table.heading(column, text=label)
            table.column(column, width=width, anchor="w" if column == "method" else "center",
                         stretch=column == "method")
        for method, name in (("baseline_1nn", "课程基线 · Euclidean 1‑NN"),
                             ("logistic", "多项逻辑回归"), ("pca100_knn", "100 维 PCA + k‑NN"),
                             ("rbf_svm", "原始像素 RBF‑SVM")):
            scores = [t["methods"][method]["accuracy"] for t in self.base_metrics["trials"]]
            table.insert("", "end", values=(name, *[f"{s:.2%}" for s in (*scores, sum(scores) / 2)]))
        for mode, name in (("hog", "去倾斜 + HOG + RBF‑SVM"),
                           ("hybrid", "去倾斜 + HOG 和像素 + RBF‑SVM")):
            scores = [t["methods"][mode]["accuracy"] for t in self.opt_metrics["trials"]]
            table.insert("", "end", values=(name, *[f"{s:.2%}" for s in (*scores, sum(scores) / 2)]))
        table.pack(fill="x")
        difference = (self.opt_metrics["mean_cv_selected_accuracy"]
                      - self.base_metrics["mean_accuracy"]["rbf_svm"]) * 100
        self.label(panel, f"按训练交叉验证选出的优化方案相对原始像素 SVM：{difference:+.2f} 个百分点",
                   11, "#15674e", bold=True).pack(anchor="w", pady=(14, 3))
        self.label(panel, "优化是复用官方测试划分的后续实验。识别演示用实验 1 的训练模型。",
                   10, MUTED).pack(anchor="w")

    def clear(self):
        self.canvas.delete("all")
        self.drawing = Image.new("L", (BOARD, BOARD), 255)
        self.input_image = None
        self.input_features = None
        self.source = "鼠标手写"
        self.last = None
        self.preview.configure(image=self.blank_preview)
        for label in self.predictions.values():
            label.configure(text="—")
        self.status.configure(text="在左侧画板写一个数字，松开鼠标即可识别。")

    def start_stroke(self, event):
        if self.input_image is not None:
            self.clear()
        self.last = (event.x, event.y)
        self.extend_stroke(event)

    def extend_stroke(self, event):
        point = (event.x, event.y)
        x, y = point
        radius = 7
        self.canvas.create_line(*self.last, *point, width=2 * radius, fill=INK, capstyle="round")
        self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=INK, outline="")
        drawing = ImageDraw.Draw(self.drawing)
        drawing.line((self.last, point), fill=0, width=2 * radius)
        drawing.ellipse((x-radius, y-radius, x+radius, y+radius), fill=0)
        self.last = point

    def choose_file(self):
        path = filedialog.askopenfilename(filetypes=[("PNG / JPEG / BMP", "*.png *.jpg *.jpeg *.bmp"),
                                                     ("所有文件", "*.*")])
        if path:
            self.load_image(Path(path), f"上传图片 · {Path(path).name}")

    def load_example(self):
        digit = self.digits.get()
        self.load_image(ROOT / "examples" / f"digit_{digit}.png", f"官方留出样例 · 标签 {digit}")

    def load_improvement(self):
        example = json.loads((ROOT / "examples/improved.json").read_text(encoding="utf-8"))
        self.load_image(ROOT / "examples/improved.png",
                        f"官方留出样例 #{example['index']} · 标签 {example['label']}")

    def open_dataset(self):
        if self.dataset_browser and self.dataset_browser.window.winfo_exists():
            self.dataset_browser.window.lift()
            return
        if self.dataset is None:
            path = self.data_path
            if path is None:
                candidates = [folder / name for folder in (ROOT.parent, ROOT)
                              for name in ("digits4000.mat", "digits4000_txt", "digits4000_txt.zip")]
                path = next((candidate for candidate in candidates if candidate.exists()), None)
            if path is None:
                filename = filedialog.askopenfilename(
                    title="选择 Digits4000 数据集",
                    filetypes=[("Digits4000 MAT 或 ZIP", "*.mat *.zip")],
                )
                if not filename:
                    return
                path = Path(filename)
            try:
                self.dataset = load_dataset(path)
            except (OSError, ValueError, KeyError, BadZipFile):
                self.status.configure(text=f"无法读取 Digits4000 数据集：{path}")
                return
        self.dataset_browser = DatasetBrowser(self.root, self.dataset, self.apply_dataset)

    def apply_dataset(self, features, index, digit, held_out):
        # 数据集向量已归一化，识别时直接使用原向量，避免二次缩放或反色。
        split = "实验 1 测试集" if held_out else "实验 1 训练集"
        self.show_image(vector_to_image(features),
                        f"Digits4000 #{index:04d} · 标签 {digit} · {split}", features)

    def load_image(self, path, source):
        try:
            with Image.open(path) as image:
                self.show_image(image.copy(), source)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.status.configure(text="无法打开这张图片，请换用 PNG 或 JPEG。")

    def show_image(self, image, source, features=None):
        self.clear()
        self.input_image = image
        self.input_features = features
        scale = (BOARD - 36) / max(image.size)
        size = tuple(max(1, round(length * scale)) for length in image.size)
        display = image.resize(size, Image.Resampling.LANCZOS)
        self.canvas_image = ImageTk.PhotoImage(display)
        self.canvas.create_image(BOARD // 2, BOARD // 2, image=self.canvas_image)
        self.source = source
        self.recognize()

    def recognize(self):
        try:
            features = self.input_features
            if features is None:
                image = self.input_image if self.input_image is not None else self.drawing
                features = preprocess_image(image)
        except ValueError:
            for label in self.predictions.values():
                label.configure(text="—")
            self.status.configure(text="画板为空或对比度过低。请写下一个数字或上传图片。")
            return
        image = vector_to_image(features).resize((84, 84), Image.Resampling.NEAREST)
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.preview_image)
        started = perf_counter()
        for name, model in (("baseline", self.base), ("optimized", self.optimized)):
            self.predictions[name].configure(text=str(int(model.predict(features[None, :])[0])))
        elapsed = (perf_counter() - started) * 1000
        self.status.configure(text=f"{self.source}  |  两个模型合计推理 {elapsed:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Official MAT, text folder, or ZIP")
    args = parser.parse_args()
    root = tk.Tk()
    Demo(root, args.data)
    root.mainloop()


if __name__ == "__main__":
    main()

