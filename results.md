### Test-set results (mean ± std over seeds [0, 1, 2])

| Method | Accuracy | Macro-F1 | AUC | NLL | ECE | Brier |
|---|---|---|---|---|---|---|
| Week-6 lab baseline (SimpleCNN) | 0.812 ± 0.013 | 0.761 ± 0.017 | 0.966 ± 0.005 | 0.722 ± 0.092 | 0.049 ± 0.008 | 0.282 ± 0.015 |
| Improved CNN (no dropout) | 0.893 ± 0.012 | 0.869 ± 0.014 | 0.980 ± 0.002 | 0.550 ± 0.041 | 0.058 ± 0.008 | 0.173 ± 0.018 |
| Improved CNN + dropout, deterministic inference | 0.895 ± 0.008 | 0.867 ± 0.005 | 0.977 ± 0.002 | 0.569 ± 0.040 | 0.056 ± 0.005 | 0.168 ± 0.013 |
| Improved CNN + MC Dropout (T=30) | 0.895 ± 0.009 | 0.868 ± 0.007 | 0.978 ± 0.002 | 0.502 ± 0.037 | 0.040 ± 0.005 | 0.162 ± 0.012 |

### Does uncertainty flag errors? (test set)

| Method | Mean unc. (correct) | Mean unc. (wrong) | Error-detection AUROC |
|---|---|---|---|
| Week-6 lab baseline (SimpleCNN) | 0.295 ± 0.019 | 0.722 ± 0.002 | 0.810 ± 0.020 |
| Improved CNN (no dropout) | 0.094 ± 0.009 | 0.463 ± 0.014 | 0.819 ± 0.038 |
| Improved CNN + MC Dropout (T=30) | 0.135 ± 0.006 | 0.569 ± 0.009 | 0.833 ± 0.024 |

### Selective prediction: accuracy on retained cases (test set)

| Method | coverage 1.0 | coverage 0.9 | coverage 0.8 | coverage 0.7 | coverage 0.6 | coverage 0.5 |
|---|---|---|---|---|---|---|
| Week-6 lab baseline (SimpleCNN) | 0.812 ± 0.013 | 0.850 ± 0.012 | 0.885 ± 0.011 | 0.915 ± 0.011 | 0.939 ± 0.011 | 0.952 ± 0.013 |
| Improved CNN (no dropout) | 0.893 ± 0.012 | 0.934 ± 0.011 | 0.955 ± 0.008 | 0.965 ± 0.004 | 0.971 ± 0.007 | 0.974 ± 0.010 |
| Improved CNN + MC Dropout (T=30) | 0.895 ± 0.009 | 0.936 ± 0.008 | 0.957 ± 0.006 | 0.966 ± 0.005 | 0.972 ± 0.007 | 0.976 ± 0.008 |

### Validation vs test (distribution shift check)

| Method | Val accuracy | Test accuracy | Val ECE | Test ECE |
|---|---|---|---|---|
| Week-6 lab baseline (SimpleCNN) | 0.878 ± 0.006 | 0.812 ± 0.013 | 0.012 ± 0.002 | 0.049 ± 0.008 |
| Improved CNN (no dropout) | 0.993 ± 0.000 | 0.893 ± 0.012 | 0.002 ± 0.000 | 0.058 ± 0.008 |
| Improved CNN + dropout, deterministic inference | 0.992 ± 0.000 | 0.895 ± 0.008 | 0.002 ± 0.001 | 0.056 ± 0.005 |
| Improved CNN + MC Dropout (T=30) | 0.993 ± 0.001 | 0.895 ± 0.009 | 0.006 ± 0.001 | 0.040 ± 0.005 |

### Hyperparameter search (validation set, seed 0, 8 epochs per run)

| Model | LR | Dropout p | Val acc | Val macro-F1 | Val NLL | Val ECE |
|---|---|---|---|---|---|---|
| improved_cnn | 0.01 | 0.0 | 0.9765 | 0.9767 | 0.0705 | 0.0030 |
| improved_cnn | 0.001 | 0.0 | 0.9845 | 0.9846 | 0.0500 | 0.0043 |
| improved_cnn | 0.0001 | 0.0 | 0.9542 | 0.9545 | 0.1354 | 0.0124 |
| proposed | 0.01 | 0.1 | 0.9751 | 0.9751 | 0.0779 | 0.0089 |
| proposed | 0.01 | 0.3 | 0.9679 | 0.9680 | 0.1039 | 0.0200 |
| proposed | 0.01 | 0.5 | 0.9581 | 0.9579 | 0.1373 | 0.0298 |
| proposed | 0.001 | 0.1 | 0.9824 | 0.9825 | 0.0610 | 0.0108 |
| proposed | 0.001 | 0.3 | 0.9746 | 0.9746 | 0.0878 | 0.0217 |
| proposed | 0.001 | 0.5 | 0.9594 | 0.9593 | 0.1359 | 0.0361 |
| proposed | 0.0001 | 0.1 | 0.9488 | 0.9489 | 0.1639 | 0.0297 |
| proposed | 0.0001 | 0.3 | 0.9282 | 0.9282 | 0.2325 | 0.0498 |
| proposed | 0.0001 | 0.5 | 0.8915 | 0.8910 | 0.3467 | 0.0763 |

Selected: improved_cnn {'lr': 0.001, 'dropout': 0.0}, proposed {'lr': 0.001, 'dropout': 0.1}
(Week-6 lab baseline is NOT tuned: fixed recipe {'lr': 0.001, 'epochs': 5, 'batch_size': 64})

### Environment

`{"python": "3.13.18", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torch": "2.14.1+cu130", "device": "cuda", "gpu": "Tesla T4", "cpu": "x86_64", "cpu_count": 2, "sklearn": "1.6.1", "medmnist": "3.0.2"}`