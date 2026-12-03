# Sleep Stage Classification from EEG

Can a single EEG channel (Fpz-Cz) tell which sleep stage a person is in?
Each 30 s epoch is classified as W, N1, N2, N3 or REM.

**Data:** [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/) (PhysioNet), first night of each subject.

## Run
```bash
pip install -r requirements.txt
python -m src.prepare_data --subjects 20
python -m src.plot_hypnogram
python -m src.train_baseline
python -m src.train_cnn
```

## Methods
- **Baseline:** relative band powers + Random Forest, 5-fold subject-wise cross-validation
- **CNN:** 1D CNN on the raw signal, subject-wise train/validation/test split

## Results
| Model | Evaluation | Accuracy | Macro-F1 | Kappa |
|---|---|---|---|---|
| Random Forest | 5-fold CV | TBD | TBD | TBD |
| 1D CNN | held-out subjects | TBD | TBD | TBD |

The two rows use different test sets, so they are not directly comparable.

## Limitations
Small subset, one channel, no temporal context. Not a diagnostic tool.
