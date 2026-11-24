| String model | AUROC | F1 at 0.5 | Precision | Recall |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (fine-tuned, 22.7M) | 0.952 [0.934, 0.967] | 0.864 [0.818, 0.894] | 0.851 | 0.876 |
| char 2-5-gram LR | 0.912 [0.884, 0.949] | 0.729 [0.653, 0.815] | 0.821 | 0.655 |
| length/entropy LR (control) | 0.784 [0.701, 0.841] | 0.679 [0.542, 0.788] | 0.748 | 0.622 |

String test items: 1430 (DGA test families never seen in training; hard negatives included).
