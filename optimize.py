"""Evaluate the exploratory deskewed HOG experiment on the official splits."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from digit_data import DIGITS, load_dataset, vector_to_image
from digit_features import representation
from train import SEED, evaluate, image_grid


MODES = ("hog", "hybrid")
GRID = {"C": [3, 10, 30], "gamma": ["scale", 0.1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default=Path("optimized"), type=Path)
    parser.add_argument("--examples", type=Path, help="Optional directory for ten held-out demo examples")
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    args.out.mkdir(parents=True, exist_ok=True)
    x, y, splits = load_dataset(args.data)
    cv_rows, plans, trials = [], [], []
    with threadpool_limits(1), joblib.parallel_backend("loky", inner_max_num_threads=1):
        for trial, (training, _) in enumerate(splits, 1):
            x_train, y_train = x[training], y[training]
            folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x_train, y_train))
            selected = {}
            start = perf_counter()
            for mode in MODES:
                # These features use per-image statistics only. Compute each training
                # image's descriptor once and reuse it across every candidate/fold.
                features = representation(x_train, mode)
                search = GridSearchCV(SVC(), GRID, cv=folds, scoring="accuracy",
                                      n_jobs=args.jobs, refit=False, error_score="raise")
                search.fit(features, y_train)
                selected[mode] = float(search.best_score_), search.best_params_
                for i, parameters in enumerate(search.cv_results_["params"]):
                    cv_rows.append({"trial": trial, "features": mode, **parameters,
                                    "cv_accuracy": float(search.cv_results_["mean_test_score"][i]),
                                    "cv_std": float(search.cv_results_["std_test_score"][i]),
                                    "selected_for_representation": i == int(search.best_index_)})
                print(f"Trial {trial}, {mode}: training CV {search.best_score_:.2%}", flush=True)
            choice = max(selected, key=lambda mode: selected[mode][0])
            plans.append((selected, choice, perf_counter() - start))

        # 两组的特征与参数都已选定，现在才用各自留出的测试集计分。
        for trial, ((train, test), (selected, choice, seconds)) in enumerate(zip(splits, plans), 1):
            results, predictions = {}, {}
            for mode, (score, params) in selected.items():
                estimator = make_pipeline(
                    FunctionTransformer(representation, kw_args={"mode": mode}),
                    SVC(**params),
                )
                model, guesses, metrics = evaluate(estimator, x[train], y[train], x[test], y[test])
                results[mode] = {**metrics, "cv_accuracy": score, "params": params}
                predictions[mode] = guesses
                print(f"Trial {trial}, {mode}: held-out {metrics['accuracy']:.2%}", flush=True)
                if trial == 1 and mode == choice:
                    joblib.dump(model, args.out / "digit_model.joblib", compress=3)
            chosen = predictions[choice]
            correct = np.flatnonzero(chosen == y[test])[:6]
            mistakes = np.flatnonzero(chosen != y[test])[:6]
            rows = [ids for ids in (correct, mistakes) if len(ids)]
            image_grid([x[test[ids]] for ids in rows],
                       [[f"{y[test[i]]} -> {chosen[i]}" for i in ids] for ids in rows],
                       args.out / f"trial_{trial}_examples.png")
            np.savetxt(args.out / f"trial_{trial}_predictions.csv",
                       np.column_stack([test + 1, y[test], *predictions.values()]),
                       fmt="%d", delimiter=",", header="index,true," + ",".join(predictions), comments="")
            trials.append({"trial": trial, "cv_selected_features": choice, "search_seconds": seconds,
                           "test_count": len(test), "methods": results})

    summary = {
        "scope": "Exploratory follow-up using the previously reported official test partitions.",
        "demo_model": {"trial": 1, "features": plans[0][1], "training_count": len(splits[0][0])},
        "trials": trials,
        "mean_accuracy": {mode: float(np.mean([t["methods"][mode]["accuracy"] for t in trials]))
                          for mode in MODES},
        "mean_cv_selected_accuracy": float(np.mean(
            [t["methods"][t["cv_selected_features"]]["accuracy"] for t in trials]
        )),
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out / "cv_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cv_rows[0]))
        writer.writeheader()
        writer.writerows(cv_rows)
    if args.examples:
        args.examples.mkdir(parents=True, exist_ok=True)
        held_out = splits[0][1]
        for digit in DIGITS:
            index = held_out[y[held_out] == digit][0]
            vector_to_image(x[index]).save(args.examples / f"digit_{digit}.png")


if __name__ == "__main__":
    main()
