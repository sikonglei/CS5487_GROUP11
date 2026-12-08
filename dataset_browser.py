"""Browse official Digits4000 images without exporting image files."""

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from digit_data import vector_to_image


class DatasetBrowser:
    PAGE_SIZE = 12

    def __init__(self, parent, dataset, on_select):
        vectors, self.labels, trials = dataset
        self.vectors = vectors
        self.test_indices = sorted(int(index) for index in trials[0][1])
        self.test_members = set(self.test_indices)
        self.on_select = on_select
        self.page = 0
        self.thumbnails = []

        self.window = tk.Toplevel(parent)
        self.window.title("从 Digits4000 选择图片")
        self.window.transient(parent)
        self.window.resizable(False, False)
        self.window.bind("<Escape>", lambda _: self.window.destroy())

        panel = ttk.Frame(self.window, padding=16)
        panel.pack(fill="both", expand=True)
        filters = ttk.Frame(panel)
        filters.pack(fill="x", pady=(0, 10))
        ttk.Label(filters, text="范围").pack(side="left", padx=(0, 5))
        self.scope = ttk.Combobox(filters, values=("实验 1 测试集", "整个数据集"),
                                  state="readonly", width=15)
        self.scope.current(0)
        self.scope.pack(side="left", padx=(0, 14))
        ttk.Label(filters, text="数字").pack(side="left", padx=(0, 5))
        self.digit = ttk.Combobox(filters, values=("全部", *range(10)), state="readonly", width=6)
        self.digit.current(0)
        self.digit.pack(side="left")
        for field in (self.scope, self.digit):
            field.bind("<<ComboboxSelected>>", self.refresh_filter)

        self.grid = ttk.Frame(panel)
        self.grid.pack()
        navigation = ttk.Frame(panel)
        navigation.pack(fill="x", pady=(9, 12))
        self.previous_button = ttk.Button(navigation, text="上一页", command=lambda: self.go(-1))
        self.previous_button.pack(side="left")
        self.page_status = ttk.Label(navigation, anchor="center")
        self.page_status.pack(side="left", fill="x", expand=True)
        self.next_button = ttk.Button(navigation, text="下一页", command=lambda: self.go(1))
        self.next_button.pack(side="right")

        lookup = ttk.Frame(panel)
        lookup.pack(fill="x")
        ttk.Label(lookup, text=f"样本编号（1–{len(self.vectors)}）").pack(side="left", padx=(0, 5))
        self.index_field = ttk.Entry(lookup, width=8)
        self.index_field.pack(side="left", padx=(0, 6))
        self.index_field.bind("<Return>", lambda _: self.select_by_index())
        ttk.Button(lookup, text="加载并识别", command=self.select_by_index).pack(side="left")
        self.error = ttk.Label(panel, foreground="#a32121")
        self.error.pack(anchor="w", pady=(4, 0))

        self.refresh_filter()
        self.index_field.focus_set()

    def refresh_filter(self, _event=None):
        pool = self.test_indices if self.scope.current() == 0 else range(len(self.vectors))
        digit = self.digit.current() - 1
        self.filtered = [i for i in pool if digit == -1 or self.labels[i] == digit]
        self.page = 0
        self.render_page()

    def go(self, offset):
        self.page = max(0, min(self.pages - 1, self.page + offset))
        self.render_page()

    def render_page(self):
        for child in self.grid.winfo_children():
            child.destroy()
        self.thumbnails.clear()
        self.pages = max(1, (len(self.filtered) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        start = self.page * self.PAGE_SIZE
        for slot, index in enumerate(self.filtered[start:start + self.PAGE_SIZE]):
            image = vector_to_image(self.vectors[index]).resize((70, 70), Image.Resampling.NEAREST)
            thumbnail = ImageTk.PhotoImage(image, master=self.window)
            self.thumbnails.append(thumbnail)
            button = ttk.Button(self.grid, image=thumbnail, compound="top",
                                text=f"#{index + 1:04d} · 标签 {self.labels[index]}",
                                command=lambda i=index: self.select(i))
            button.grid(row=slot // 4, column=slot % 4, padx=4, pady=4, ipadx=5, ipady=2)
        self.page_status.configure(text=f"第 {self.page + 1} / {self.pages} 页 · {len(self.filtered)} 张")
        self.previous_button.state(["disabled"] if self.page == 0 else ["!disabled"])
        self.next_button.state(["disabled"] if self.page + 1 == self.pages else ["!disabled"])

    def select_by_index(self):
        try:
            index = int(self.index_field.get()) - 1
        except ValueError:
            index = -1
        if not 0 <= index < len(self.vectors):
            self.error.configure(text=f"请输入 1–{len(self.vectors)} 之间的整数编号。")
            return
        self.select(index)

    def select(self, index):
        self.on_select(self.vectors[index], index + 1, int(self.labels[index]),
                       index in self.test_members)
        self.window.destroy()

