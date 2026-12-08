# Results on the official Digits4000 splits

All parameters were chosen using the training partition of the corresponding trial. The final test scores each cover 2,000 images from held-out writers.

| Method | Trial 1 | Trial 2 | Mean | Difference from course baseline |
| --- | ---: | ---: | ---: | ---: |
| Fixed Euclidean 1-NN | 91.35% | 91.85% | 91.60% | 0.00 pp |
| Tuned Euclidean k-NN | 91.35% | 91.85% | 91.60% | 0.00 pp |
| L2 multinomial logistic regression | 88.70% | 88.55% | 88.625% | −2.975 pp |
| RBF SVM | **94.50%** | **94.10%** | **94.30%** | **+2.70 pp** |
| 100-component PCA + k-NN | 92.40% | 92.20% | 92.30% | +0.70 pp |

## Parameter sensitivity

Both trials chose k = 1, C = 0.1 for logistic regression, and C = 10 with gamma set to `scale` for RBF SVM. For SVM, C = 0.1 and gamma = 0.001 gave validation accuracies of 69.70% and 73.45%. C = 10 and gamma set to `scale` raised these to 94.55% and 94.00%. Raising C from 10 to 100 at the selected gamma tied the validation scores. Candidate ordering resolved the tie in favor of C = 10. The final logistic fits converged in 98 and 92 L-BFGS iterations.

## PCA and CPU time

The first 100 components retained 91.96% and 92.26% of training variance. With k held fixed, PCA increased test accuracy in both trials. It reduced total prediction time for 2,000 examples, including projection, by about 5.9× in Trial 1 and 4.5× in Trial 2. The PCA fit increased training time. Logistic regression had the lowest batch prediction time, while the RBF SVM gave the highest held-out accuracy.

| Method | Trial 1 fit (ms) | Trial 1 predict (ms) | Trial 2 fit (ms) | Trial 2 predict (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tuned Euclidean k-NN | 1.64 | 155.97 | 0.82 | 118.78 |
| L2 multinomial logistic regression | 604.18 | 3.62 | 173.04 | 1.59 |
| RBF SVM | 215.31 | 664.37 | 180.70 | 521.37 |
| 100-component PCA + k-NN | 47.48 | 26.39 | 48.59 | 26.60 |

Times are medians over five runs on Windows 11 with an AMD Ryzen 9 8945HX, 32 GiB RAM, and one native compute thread per run. The validation searches ran with eight workers and took 14.66 and 9.26 seconds, including the PCA validation folds. Python, library, and thread-pool versions are in `results/metrics.json`.

## Where the classifiers made mistakes

Across both trials, raw k-NN mistook a 4 for a 9 or a 9 for a 4 on 49 images. RBF SVM reduced this total to 21. The corresponding 3/5 totals were 26 and 19. In Trial 2, SVM still classified eight 5s as 3s, its largest directed confusion in that trial. The labeled error images allow those stroke shapes to be inspected alongside correct predictions. These comparisons describe the two provided splits. Accuracy on phone photos or new digit images was not measured by this benchmark.

The single-image command was checked with an official held-out 7 and larger JPEG and transparent PNG variants of that image. The CSV files preserve all predictions, and the JSON contains recall for each digit and both confusion matrices for every method.

## Exploratory feature optimization

| SVM input features | Trial 1 | Trial 2 | Mean |
| --- | ---: | ---: | ---: |
| Original normalized pixels | 94.50% | 94.10% | 94.30% |
| Deskewed HOG | 97.30% | 97.65% | 97.475% |
| **Deskewed HOG plus normalized pixels** | **97.65%** | **98.30%** | **97.975%** |

The selected hybrid improved on raw-pixel SVM by 3.675 percentage points and reduced the error count from 228 to 81 across the 4,000 test examples. The HOG-only result shows that local stroke direction accounts for much of the improvement. Combining it with normalized deskewed pixels preserves global stroke placement. The hybrid's median prediction time for 2,000 images was 764 ms and 742 ms, including feature extraction.

Deskewing estimates horizontal slant from each image's intensity-weighted second moments and applies a bounded shear. HOG uses 7 × 7 cells, nine unsigned orientation bins, and overlapping 2 × 2 blocks with L2-Hys normalization. It yields 324 values. The hybrid appends 784 L2-normalized deskewed pixels with fixed weight 3. Both transforms are deterministic per image, which allows training descriptors to be reused across validation candidates without learning from validation images.

The hybrid scored 98.10% and 98.15% in five-fold training CV. Trial 1 selected C = 10 and Trial 2 selected C = 3, both with gamma set to scale. The demo uses the model fitted on Trial 1 training data. This is an exploratory follow-up on the same official test splits after the original benchmark. The new feature and SVM settings were selected on training folds, and generalization to independently collected handwriting was not quantified.

In the live demo, the improvement example is official Trial 1 sample #2209. Its true label is 1, the raw-pixel SVM predicts 8, and the optimized model predicts 1.
