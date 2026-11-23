| String model | AUROC | F1 at 0.5 | Precision | Recall |
|---|---|---|---|---|
| ModernBERT-base + LoRA | 0.950 [0.925, 0.967] | 0.853 [0.793, 0.893] | 0.834 | 0.873 |
| char 2-5-gram LR | 0.911 [0.881, 0.947] | 0.734 [0.655, 0.822] | 0.827 | 0.659 |
| length/entropy LR (control) | 0.789 [0.691, 0.856] | 0.697 [0.546, 0.806] | 0.746 | 0.654 |

String test items: 1350 (DGA test families never seen in training; hard negatives included).
