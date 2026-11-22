| String model | AUROC | F1 at 0.5 | Precision | Recall |
|---|---|---|---|---|
| ModernBERT-base + LoRA | 0.969 [0.950, 0.983] | 0.889 [0.837, 0.930] | 0.931 | 0.851 |
| char 2-5-gram LR | 0.930 [0.897, 0.962] | 0.804 [0.723, 0.878] | 0.905 | 0.723 |
| length/entropy LR (control) | 0.805 [0.749, 0.853] | 0.727 [0.641, 0.797] | 0.731 | 0.723 |

String test items: 1200 (DGA test families never seen in training).
