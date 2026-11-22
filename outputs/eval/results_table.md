| System | Known macro-F1 | Unknown→normal leakage % (primary) | Benign false-escalation % | Held-out http benign escalated % | OOD AUROC (held-out fam.) | Cost / 1,000 windows | Escalations / 1,000 |
|---|---|---|---|---|---|---|---|
| TriLens (conn + strings + Tier 0) | 0.826 [0.712, 0.878] | 34.9 [21.9, 54.6] | 1.4 [0.9, 2.0] | 2.1 [0.8, 3.7] | 0.872 [0.831, 0.908] | 1963.8 [1304.6, 2779.2] | 163 |
| Conn Transformer only | 0.826 [0.712, 0.878] | 34.9 [21.9, 54.6] | 0.5 [0.2, 0.9] | 0.2 [0.0, 0.7] | 0.872 [0.831, 0.908] | 1952.7 [1289.4, 2770.7] | 156 |
| HGB on window aggregates (LightGBM-class baseline) | 0.954 [0.820, 0.987] | 35.3 [25.2, 50.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.972 [0.950, 0.986] | 1839.5 [1298.1, 2478.3] | 153 |
| HGB + max-probability threshold (proposal's original rule) | 0.954 [0.820, 0.987] | 27.7 [17.6, 43.5] | 0.1 [0.0, 0.3] | 0.2 [0.0, 0.7] | 0.972 [0.950, 0.986] | 1481.4 [1020.3, 2027.2] | 162 |
| Event-count rule (control) | 0.158 [0.154, 0.161] | 29.0 [18.4, 44.5] | 2.4 [0.7, 4.8] | 8.9 [2.1, 18.2] | 0.717 [0.595, 0.796] | 2395.1 [1588.5, 3322.3] | 163 |
| Identifier-only HGB (control) | 0.266 [0.164, 0.330] | 65.5 [45.2, 79.2] | 4.2 [2.3, 6.7] | 4.3 [0.7, 10.4] | 0.550 [0.418, 0.707] | 3427.2 [1788.2, 5170.3] | 158 |
| View-presence-only HGB (control) | 0.023 [0.010, 0.039] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.387 [0.321, 0.446] | 9458.4 [7205.6, 12009.6] | 0 |
| Shuffled-label HGB (control) | 0.152 [0.148, 0.155] | 100.0 [100.0, 100.0] | 1.2 [0.8, 1.8] | 0.0 [0.0, 0.0] | 0.406 [0.351, 0.471] | 9448.7 [7183.1, 12015.5] | 11 |

report_test windows: 2474; 95% cluster-bootstrap intervals (host x hour, 1000 resamples); thresholds chosen on validation.
