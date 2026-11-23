| String model | AUROC | F1 at 0.5 | Precision | Recall |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (fine-tuned, 22.7M) | 0.941 [0.920, 0.961] | 0.847 [0.803, 0.878] | 0.847 | 0.847 |
| char 2-5-gram LR | 0.911 [0.883, 0.947] | 0.730 [0.655, 0.810] | 0.815 | 0.660 |
| length/entropy LR (control) | 0.782 [0.699, 0.843] | 0.683 [0.540, 0.787] | 0.734 | 0.639 |

String test items: 1400 (DGA test families never seen in training; hard negatives included).
