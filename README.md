# MC Dropout and Grad-CAM for Colon-Pathology Tissue Classification (PathMNIST)

Student ID:c6039219 

Name:Shreya Lingala

Google Colab:https://colab.research.google.com/drive/1ki-TUkRh6Hp8vuuSHcCHOFjKvB6TAOa4?usp=sharing

Data Set:https://medmnist.com/

**Summary.** PathMNIST (9-class colon histology, test images from another hospital) a tuned CNN is better than Week-6 'SimpleCNN' baseline with an accuracy of 89.3% at test time compared to 81.2%. MC Dropout T=30 does not change accuracy at 89.5%, reduces ECE from 0.058 to 0.040, and decreases NLL from 0.550 to 0.502 while providing an error detection AUROC of 0.83 for mistake identification. When the model is limited to only 80% of its predictions being correct, its accuracy for those cases goes up to **95.7%**. MC Dropout has some advantages compared to a no-dropout CNN; it is much better than ECE, but there are also similarities between NLL, AUROC and selective prediction results due to randomness (3 seeds).

## Reproducibility

```bash
pip install -r requirements.txt
python experiments.py            # full run: tuning, 3 seeds, figures, results/results.md
python experiments.py --quick    # tiny smoke test on a data subset 
```

Running 'python experiments.py' reproduces every number and figure below. PathMNIST is downloaded automatically to "data/" folder from this program called 'medmnist". All of them - seeds, learning rate grid, drop out grids, epochs and MC pass - are defined by config file named "config. The GPU was highly recommended for this purpose, results were produced on a Google Colab Tesla T4. The exact amount may vary depending upon different types of computers/libraries.

`main.ipynb` is the main experimental notebook. It contains the same code as `experiments.py`. With `RUN_TRAINING = False` (default) it loads the saved models and results from `results/` and the `.pth` files and re-creates all tables and figures. With `RUN_TRAINING = True` it retrains everything. Trained weights are saved as `pathmnist_<seed>_labbaseline.pth`, `pathmnist_<seed>_improvedcnn.pth` and `pathmnist_<seed>_mcdropout.pth` for seeds 0, 1 and 2.

## 1. Introduction

**Problem**. A medical professional should not only provide an estimated prediction but also clearly communicate the associated uncertainties and limitations.  Can Monte Carlo Dropout improve the calibration of a tissue classification CNN and provide an informative uncertainty signal to indicate when a prediction is unreliable and should be referred for human review, particularly when applied to data from a hospital different from the one used for training?

**Dataset**. PathMNIST is a subset of MedMNIST v2 that includes 28x28 RGB colon pathology patch images for each of the nine tissue types such as adipose, lymphocyte, mucus, smooth muscle, normal colon mucosa and colorectal adenocarcinoma epithelium. The model is trained on 90,000 samples for training purposes, 10,000 for validation purposes and 7,200 for testing purposes. This is because this dataset was collected at another hospital where there are some differences between patients' health statuses which leads to an imbalance of class ratios among them. For this task we needed a MedMNIST set aside from Pneumonia; PathMNIST as it is multilabeled, colorized and has that inherent bias making calibration and uncertainty relevant here.

**Baselines.**

1. **Week-6 lab baseline.** The given model is called SimpleCNN which consists of two convolutional layers with 16 and 32 channels plus a 128 unit fully connected layer; it was trained using the original recipe, Adam, lr 0.001, batch size 64, 5 epochs, without any data augmentation or hyperparameter tuning for three inputs and nine classes. This is an initial step that demonstrates how much better it would be without modification of a laboratory experiment.
2. **Improved CNN, no dropout.** A more powerful CNN with batch normalization, data augmentation, an optimized learning rate, a cosine annealing schedule and early stopping. Shows what kind of improvement can be achieved by architecture and training recipes alone[1].
3. **Improved CNN + MC Dropout (proposed).**  Same network with dropout and Monte Carlo inference. Model comparison between model 2 and model 3 isolates the effect of MC Dropout. Able to distinguish between "training with dropout" and "sampling at test time" is an ablation study of a dropout trained CNN model.

**Hypothesis.** Before running the experiments I expected that 
(i) an improved CNN would outperform the laboratory baseline regarding accuracy.
(ii) MC Dropout would result in lower ECE and NLL compared to no dropout CNN during the hospital shift since averaging random passes reduces overconfidence of predictions.
(iii) it has higher predictive entropy for incorrect predictions which means referring uncertain cases to a doctor will improve accuracy on other cases.

## 2. Methodology

**Improved CNN.** Both of the initial two stages feature two conv-BatchNorm-ReLU layers and a max-pool (32 and 64 channels, 28x28 to 7x7). This is followed by a final conv block (128 channels, 7x7) then global average pooling and two-layer head (128 hidden units). This provides a depth over the lab baseline and BatchNorm to learn more steadily, as well as global pooling, which causes the final conv block to be an intrinsic Grad-CAM objective. Each pooling step and the head are dropped with probability p, which is set to 0 to obtain the no-dropout CNN.

**MC Dropout** . Test time dropout remains active, but BatchNorm remains in evaluation mode (so it does not distract running statistics). The network T processes each image 30 times; the average of the softmax outputs is the prediction and its predictive entropy is the uncertainty score. Mutual information (epistemic component) is also calculated. This converts a single deterministic network to a trained approximate Bayesian ensemble without additional training of models.

**Grad-CAM**. A gradient-weighted activation map of the final conv block (7x7), upsampled to the image, depicts which parts of the tissue generated each prediction.

**Selective prediction.**  Cases get ranked by likelihood; the model chooses the most likely fraction (the coverage) and forwards the rest to a clinician. The accuracy against coverage curve demonstrates you can use the uncertainty score.

**Design decisions.** Flips and 90-degree rotations would be valid as histology does not have a canonical orientation. Validation is a proper scoring rule designed to spur both accuracy and calibration, used early to detect hyperparameter selections, as well as to select a final model during validation[2]. The tuning of the Lab baseline is left at a constant undesirable level so that it acts as a just reference.

## 3. Experimental Setup

- **Hardware and software.** Google Colab, NVIDIA Tesla T4 GPU; Python 3.13, PyTorch 2.14.1 (CUDA 13), scikit-learn 1.6.1, MedMNIST 3.0.2.
- **Splits.** Official MedMNIST train, validation and test splits. The test set is used once, for final evaluation only.
- **Preprocessing.** Pixels scaled to [-1, 1]. Training augmentation (improved models only): random horizontal and vertical flips and 90-degree rotations.
- **Training of improved models.** Adam, cosine learning-rate schedule, weight decay 1e-4, batch size 128, up to 25 epochs, early stopping with patience 5 on validation NLL, best-validation weights kept.
- **Hyperparameter selection.** Grid search on the validation set only (seed 0, 8 epochs per run). For the improved CNN: learning rate in {0.01, 0.001, 0.0001}. For the proposed model: learning rate in {0.01, 0.001, 0.0001} crossed with dropout *p* in {0.1, 0.3, 0.5}. The configuration with the lowest validation NLL (using each model's own inference mode, with 10 MC passes for dropout models) was chosen. The test set played no role in selection.
- **Final evaluation.** The selected configurations were retrained with seeds 0, 1 and 2 and evaluated once on the test set (T = 30 MC passes); results are mean ± standard deviation over seeds.
- **Metrics.** Accuracy, macro-F1, macro one-vs-rest AUC, NLL, Brier score, ECE (15 bins), error-detection AUROC (does uncertainty separate wrong from correct predictions?) and accuracy at coverage levels 1.0 to 0.5.

## 4. Results and Discussion

**Hyperparameter search (validation, seed 0).**

| Model | LR | Dropout p | Val acc | Val NLL |
|---|---|---|---|---|
| Improved CNN | 0.01 | 0 | 0.9765 | 0.0705 |
| Improved CNN | **0.001** | 0 | 0.9845 | **0.0500** |
| Improved CNN | 0.0001 | 0 | 0.9542 | 0.1354 |
| Proposed | 0.01 | 0.1 / 0.3 / 0.5 | 0.9751 / 0.9679 / 0.9581 | 0.0779 / 0.1039 / 0.1373 |
| Proposed | **0.001** | **0.1** / 0.3 / 0.5 | 0.9824 / 0.9746 / 0.9594 | **0.0610** / 0.0878 / 0.1359 |
| Proposed | 0.0001 | 0.1 / 0.3 / 0.5 | 0.9488 / 0.9282 / 0.8915 | 0.1639 / 0.2325 / 0.3467 |

Learning rate 0.001 was best for both models. Larger dropout and the smallest learning rate were consistently worse, most likely because heavy regularisation underfits within the 8-epoch search budget. Selected: improved CNN lr 0.001; proposed lr 0.001, p = 0.1.

**Main results (test set, mean ± std over 3 seeds).**

| Method | Accuracy | Macro-F1 | AUC | NLL | ECE | Brier |
|---|---|---|---|---|---|---|
| Week-6 lab baseline | 0.812 ± 0.013 | 0.761 ± 0.017 | 0.966 ± 0.005 | 0.722 ± 0.092 | 0.049 ± 0.008 | 0.282 ± 0.015 |
| Improved CNN (no dropout) | 0.893 ± 0.012 | 0.869 ± 0.014 | 0.980 ± 0.002 | 0.550 ± 0.041 | 0.058 ± 0.008 | 0.173 ± 0.018 |
| Dropout CNN, deterministic | 0.895 ± 0.008 | 0.867 ± 0.005 | 0.977 ± 0.002 | 0.569 ± 0.040 | 0.056 ± 0.005 | 0.168 ± 0.013 |
| **Improved CNN + MC Dropout (T=30)** | 0.895 ± 0.009 | 0.868 ± 0.007 | 0.978 ± 0.002 | **0.502 ± 0.037** | **0.040 ± 0.005** | **0.162 ± 0.012** |

**Does uncertainty flag errors? (test set)**

| Method | Mean unc. correct | Mean unc. wrong | Error-detection AUROC |
|---|---|---|---|
| Lab baseline | 0.295 ± 0.019 | 0.722 ± 0.002 | 0.810 ± 0.020 |
| Improved CNN | 0.094 ± 0.009 | 0.463 ± 0.014 | 0.819 ± 0.038 |
| MC Dropout | 0.135 ± 0.006 | 0.569 ± 0.009 | 0.833 ± 0.024 |

**Selective prediction (accuracy on retained cases).**

| Method | Cov. 1.0 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|---|
| Lab baseline | 0.812 | 0.850 | 0.885 | 0.915 | 0.939 | 0.952 |
| Improved CNN | 0.893 | 0.934 | 0.955 | 0.965 | 0.971 | 0.974 |
| MC Dropout | 0.895 | 0.936 | 0.957 | 0.966 | 0.972 | 0.976 |

**Validation versus test (distribution shift).**

| Method | Val acc | Test acc | Val ECE | Test ECE |
|---|---|---|---|---|
| Lab baseline | 0.878 | 0.812 | 0.012 | 0.049 |
| Improved CNN | 0.993 | 0.893 | 0.002 | 0.058 |
| MC Dropout | 0.993 | 0.895 | 0.006 | 0.040 |

Figures: `figures/reliability.png`, `figures/uncertainty_hist.png`, `figures/selective_prediction.png` and `figures/gradcam.png` (these show seed 0 only, e.g. ECE 0.054 / 0.048 / 0.036 in the reliability plot; all tables are 3-seed means). Full tables are in `results/results.md`; the code that produces them is `experiments.py` (`tune`, `train_and_evaluate`, `make_figures`).

**Discussion.**

- **Most of the accuracy gain comes from the architecture and training recipe, not from MC Dropout.** The lab baseline to the improved CNN adds 8.1 points of accuracy and 0.108 macro-F1. This bundles several changes (BatchNorm, depth, augmentation, tuning, longer training), so it cannot be credited to one component.
- **The hypothesis is partly supported.** MC Dropout has the lowest ECE (0.040 vs 0.058, which is larger than the seed standard deviation of 0.005-0.008) and highest NLL and Brier score. The difference between the NLLs (0.502 and 0.550) are however, too near the noise level, and the progresses in error-detection AUC (0.833 and 0.819) and selective prediction (Positive) are all in the noise. When 3 seeds were used no formal test of significance was performed and therefore only improvement in ECE can be said clear.
- **Why: test-time averaging, not dropout training.** With virtually identical ECE, the deterministic dropout model (0.056 versus 0.058) has identical performance as no dropout CNNs. The advantage is only seen when the 30 passes are averaged, which smoothes over-confident predictions in an ensemble-like manner.
- **The distribution shift is real.** The validation accuracy is 99.3 and test accuracy is 89.3 and ECE increases by 0.002 to 0.058: the model turns over-confident on the other hospital. This shift cannot be detected by validation-based tuning.
- **ECE alone can mislead.** The ECE of the lab baseline (0.049) is less than the higher-quality CNN (0.058) despite being significantly worse in accuracy because it is under-trained and under-confident; its NLL (0.722) and Brier score (0.282) are much lower. There are a number of measurements required.
- **Uncertainty is useful.** In all models the entropy of the incorrect prediction is far greater than that of correct prediction (MC Dropout: 0.569 and 0.135). Referring the 20% most uncertain cases raises accuracy from 89.5% to 95.7% (lab baseline: 81.2% to 88.5%).
- **Grad-CAM** (`figures/gradcam.png`, seed 0). In certain sure cases of normal colon normally, the heat is on gland and crypts, natural tissue structure. The false alarms are primarily pale and low-contrast areas (mucus forecasted to be smooth muscle or adipose) with their heat at the extremities of the image, predictive entropy 1.6-1.8 (maximum ln 9 = 2.2), hence uncertainty would have sounded an alarm. Among the four cases where certainty was most unknowledgeable, one of them happened to be right. A plausibility check (not evidence of the reasoning behind the model) is that at 28x28, the map is only 7x7.
- **Limitations.** Three seeds; a single architecture and a single dataset; small, 28x28, images; in-distribution validation; no discussion with more powerful calibration, like deep ensembles or temperature scaling.

**Responsible AI.** Uncertainty based referrals keep humans involved while having an 89.5% accuracy rate which isn't enough for clinical purposes and false negatives (missed cancer tissue) can be expensive. Overconfidence of models at center shifts, as well as staining/scanner variations pose fairness and robustness risks. Data is available to everyone but anonymous. It is an experimental model rather than a diagnostic instrument.

## 5. Conclusion

The tuned CNN is better than the Week-6 baseline (89.3% vs 81.2%). MC Dropout adds a modest but consistent calibration gain (ECE 0.058 to 0.040) and an uncertainty score that identifies errors (AUROC 0.83) at no cost in accuracy, allowing the most uncertain 20% of cases to be referred so that accuracy on the rest reaches 95.7%. The expected improvement on an unseeded model compared to a plain softmax is not supported by statistical analysis using three seeds; instead it seems due to test time averaging rather than dropout training. The limitation is a limited amount of seeds and low-resolution images. Future work: deep ensembles and temperature scaling as better baselines, more seeds, higher resolution images, and other MedMNIST

## Files

| File | Purpose |
|---|---|
| `experiments.py` | All code: data, models, tuning, training, metrics, Grad-CAM, figures |
| `main.ipynb` | Main experimental notebook (runs or loads the experiment and shows results) |
| `config.yaml` | Hyperparameters and experiment configuration |
| `pathmnist_<seed>_labbaseline.pth`, `_improvedcnn.pth`, `_mcdropout.pth` | Trained models (seeds 0-2) |
| `requirements.txt` | Python dependencies |




## Bibliography
[1]S. Balasubramaniam, Yuvarajan Velmurugan, Dhayanithi Jaganathan, and Seshathiri Dhanasekaran, “A Modified LeNet CNN for Breast Cancer Diagnosis in Ultrasound Images,” Diagnostics, vol. 13, no. 17, pp. 2746–2746, Aug. 2023, doi: https: https://doi.org/10.3390/diagnostics13172746.
[2]D. S. Soper, “Greed Is Good: Rapid Hyperparameter Optimization and Model Selection Using Greedy k-Fold Cross Validation,” Electronics, vol. 10, no. 16, p. 1973, Aug. 2021, doi: https://doi.org/10.3390/electronics10161973.
