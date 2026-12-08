"""Reproduce Group 11's two official Digits4000 experiments."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import warnings

import joblib
import numpy as np
import PIL
from PIL import Image, ImageDraw
import scipy
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_info, threadpool_limits

from digit_data import DIGITS, load_dataset, vector_to_image


BASELINE = (0.9135, 0.9185)
SEED = 42
TIMING_REPEATS = 5
METHODS = {
    "knn": (KNeighborsClassifier(metric="euclidean", algorithm="brute"),
            {"n_neighbors": [1, 3, 5, 7, 9]}),
    "logistic": (LogisticRegression(solver="lbfgs", max_iter=2500),
                 {"C": [0.01, 0.1, 1, 10]}),
    "rbf_svm": (SVC(kernel="rbf", decision_function_shape="ovo"),
                {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.01, "scale"]}),
}


def installed_memory_bytes():
    if os.name == "nt":
        from ctypes import byref, c_ulonglong, windll
        kib = c_ulonglong()
        return kib.value * 1024 if windll.kernel32.GetPhysicallyInstalledSystemMemory(byref(kib)) else None
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return None


def tune(trial, jobs, x_train, y_train):
    """在单个训练分区内调参，所有模型共享同一批五折划分。"""
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x_train, y_train))
    selected, scores = {}, []
    for name, (estimator, grid) in METHODS.items():
        print(f"Trial {trial}: cross-validating {name} ...", flush=True)
        search = GridSearchCV(estimator, grid, cv=folds, scoring="accuracy",
                              refit=False, n_jobs=jobs, error_score="raise")
        search.fit(x_train, y_train)
        selected[name] = clone(estimator).set_params(**search.best_params_)
        best_index = int(search.best_index_)
        for i, params in enumerate(search.cv_results_["params"]):
            scores.append({
                "trial": trial, "method": name, "params": params,
                "mean_cv_accuracy": float(search.cv_results_["mean_test_score"][i]),
                "std_cv_accuracy": float(search.cv_results_["std_test_score"][i]),
                "selected": i == best_index,
            })
    k = selected["knn"].n_neighbors
    # PCA 放在 Pipeline 中，使每个验证折使用仅由该折训练部分拟合的投影。
    pca_knn = make_pipeline(PCA(n_components=100, svd_solver="randomized", random_state=SEED),
                            clone(selected["knn"]))
    pca_scores = cross_val_score(pca_knn, x_train, y_train, cv=folds, scoring="accuracy",
                                 n_jobs=jobs, error_score="raise")
    scores.append({"trial": trial, "method": "pca100_knn",
                   "params": {"n_neighbors": k, "n_components": 100},
                   "mean_cv_accuracy": float(pca_scores.mean()),
                   "std_cv_accuracy": float(pca_scores.std()), "selected": True})
    return {"baseline_1nn": clone(METHODS["knn"][0]).set_params(n_neighbors=1),
            **selected, "pca100_knn": pca_knn}, scores


def evaluate(estimator, x_train, y_train, x_test, y_test):
    fit_times, predict_times = [], []
    for _ in range(TIMING_REPEATS):
        model = clone(estimator)
        start = perf_counter()
        model.fit(x_train, y_train)
        fit_times.append(perf_counter() - start)
        start = perf_counter()
        predicted = model.predict(x_test)
        predict_times.append(perf_counter() - start)
    matrix = confusion_matrix(y_test, predicted, labels=DIGITS)
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    ranked_pairs = sorted(
        ((int(mistakes[i, j]), int(i), int(j)) for i in DIGITS for j in DIGITS),
        reverse=True,
    )
    results = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "recall_by_digit": recall_score(y_test, predicted, labels=DIGITS,
                                        average=None, zero_division=0).tolist(),
        "confusion_matrix": matrix.tolist(),
        "common_confusions": [{"true": i, "predicted": j, "count": count}
                              for count, i, j in ranked_pairs[:5] if count],
        "median_fit_seconds": median(fit_times),
        "median_predict_2000_seconds": median(predict_times),
    }
    if isinstance(model, LogisticRegression):
        results["solver_iterations"] = model.n_iter_.tolist()
    if "pca" in getattr(model, "named_steps", {}):
        results["pca_retained_variance"] = float(
            model.named_steps["pca"].explained_variance_ratio_.sum()
        )
    return model, predicted, results


def image_grid(rows, captions, target):
    """Save labeled sample, reconstruction, and error images."""
    width, height = 88, 76
    sheet = Image.new("RGB", (max(map(len, rows)) * width, len(rows) * height), "white")
    draw = ImageDraw.Draw(sheet)
    for row_id, (row, labels) in enumerate(zip(rows, captions)):
        for col_id, (vector, caption) in enumerate(zip(row, labels)):
            x, y = col_id * width, row_id * height
            sheet.paste(vector_to_image(vector).resize((56, 56)), (x + 16, y))
            draw.text((x + 44, y + 57), caption, fill="black", anchor="mt")
    sheet.save(target)


def save_trial_images(out, x_train, y_train, x_test, y_test, fitted):
    samples = np.array([x_train[np.flatnonzero(y_train == digit)[0]] for digit in DIGITS])
    means = [x_train[y_train == digit].mean(axis=0) for digit in DIGITS]
    variance = x_train.var(axis=0)
    pca = fitted["pca100_knn"][0].named_steps["pca"]
    reconstructions = pca.inverse_transform(pca.transform(samples))
    image_grid([samples, means, reconstructions, [variance / variance.max()]],
               [[f"{title} {i}" for i in DIGITS] for title in ("Input", "Mean", "PCA")]
               + [["Variance"]],
               out / "training_features.png")

    for name, (_, predicted) in fitted.items():
        successes = np.flatnonzero(predicted == y_test)[:5]
        frequencies = Counter(zip(y_test[predicted != y_test], predicted[predicted != y_test]))
        failures = [np.flatnonzero((y_test == actual) & (predicted == guess))[0]
                    for (actual, guess), _ in frequencies.most_common(5)]
        rows = [indices for indices in (successes, failures) if len(indices)]
        captions = [[f"{y_test[i]} -> {predicted[i]}" for i in indices] for indices in rows]
        image_grid([x_test[indices] for indices in rows], captions, out / f"{name}_examples.png")


def save_cv(out, records):
    with (out / "cv_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow({**record, "params": json.dumps(record["params"])})

    # Draw one validation-score plot per model family, with the same scale for both trials.
    for method in METHODS:
        rows = [r for r in records if r["method"] == method]
        first, second = ([r for r in rows if r["trial"] == trial] for trial in (1, 2))
        low = min(r["mean_cv_accuracy"] for r in rows)
        high = max(r["mean_cv_accuracy"] for r in rows)
        low, high = max(0, low - 0.02), min(1, high + 0.02)
        width, height = 850, 45 + len(first) * 22
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((10, 7), f"{method}: mean five-fold validation accuracy", fill="black")
        draw.text((465, 7), "Blue: trial 1    Orange: trial 2", fill="black")
        for i, (a, b) in enumerate(zip(first, second)):
            y = 29 + i * 22
            draw.text((10, y), json.dumps(a["params"]), fill="black")
            draw.line((276, y + 7, 675, y + 7), fill="#dddddd")
            for record, color, offset in ((a, "#155abd", -3), (b, "#b34a18", 3)):
                x = 276 + (record["mean_cv_accuracy"] - low) / (high - low) * 399
                draw.ellipse((x - 3, y + 4 + offset, x + 3, y + 10 + offset), fill=color)
            draw.text((690, y), f'{a["mean_cv_accuracy"]:.2%} / {b["mean_cv_accuracy"]:.2%}',
                      fill="black")
        image.save(out / f"{method}_validation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Official MAT, text ZIP, or directory")
    parser.add_argument("--out", default=Path("results"), type=Path)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                        help="Number of parallel validation jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    args.out.mkdir(parents=True, exist_ok=True)
    x, y, splits = load_dataset(args.data)
    summary = {
        "seed": SEED, "cv_folds": 5, "timing_repeats": TIMING_REPEATS,
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
                        "logical_cpus": os.cpu_count(), "installed_ram_bytes": installed_memory_bytes(),
                        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                        "scipy": scipy.__version__, "pillow": PIL.__version__, "joblib": joblib.__version__,
                        "cv_jobs": args.jobs, "native_threads": 1},
        "trials": [],
    }
    tuned, records = [], []
    with warnings.catch_warnings(), threadpool_limits(1), joblib.parallel_backend("loky", inner_max_num_threads=1):
        warnings.simplefilter("error", ConvergenceWarning)
        summary["environment"]["thread_pools"] = [
            {key: pool[key] for key in ("internal_api", "num_threads", "version")}
            for pool in threadpool_info()
        ]
        for trial, (train, _) in enumerate(splits, 1):
            start = perf_counter()
            models, scores = tune(trial, args.jobs, x[train], y[train])
            tuned.append((models, perf_counter() - start))
            records.extend(scores)

        # Select the demonstration model from trial 1 training CV before scoring any test set.
        demo_choice = max((r for r in records if r["trial"] == 1 and r["method"] in METHODS),
                          key=lambda r: r["mean_cv_accuracy"])
        summary["demo_model"] = {**demo_choice, "training_images": len(splits[0][0])}
        for trial, ((train, test), (models, search_seconds)) in enumerate(zip(splits, tuned), 1):
            x_train, y_train, x_test, y_test = x[train], y[train], x[test], y[test]
            trial_out = args.out / f"trial_{trial}"
            trial_out.mkdir(exist_ok=True)
            trial_summary = {"trial": trial, "training_count": len(train), "test_count": len(test),
                             "published_1nn_accuracy": BASELINE[trial - 1],
                             "validation_seconds": search_seconds, "methods": {}}
            fitted = {}
            for name, estimator in models.items():
                model, predicted, results = evaluate(estimator, x_train, y_train, x_test, y_test)
                fitted[name] = (model, predicted)
                trial_summary["methods"][name] = results
                print(f'Trial {trial}: {name} test accuracy {results["accuracy"]:.2%}', flush=True)
            summary["trials"].append(trial_summary)
            save_trial_images(trial_out, x_train, y_train, x_test, y_test, fitted)
            if trial == 1:
                joblib.dump(fitted[demo_choice["method"]][0], args.out / "digit_model.joblib", compress=3)
            np.savetxt(trial_out / "test_predictions.csv",
                       np.column_stack([test + 1, y_test, *[pair[1] for pair in fitted.values()]]),
                       fmt="%d", delimiter=",", header="index,true," + ",".join(fitted), comments="")

    summary["mean_accuracy"] = {
        name: float(np.mean([trial["methods"][name]["accuracy"] for trial in summary["trials"]]))
        for name in summary["trials"][0]["methods"]
    }
    save_cv(args.out, records)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

