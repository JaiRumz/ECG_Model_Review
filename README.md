# ECG Transformer: MI Classification and Prediction Review

ECE 592 / CSC 591 project — Jai Pavan Ramani, NC State University.

The project predicts MI-related PTB-XL annotations and ranks predictions for human review. It compares confidence alone with recording-problem prediction, original–filtered disagreement, and their combination. Review flags select predictions to check.

## Repository organization

| File | Purpose |
|---|---|
| `ECE592_PTBXL_Final_Review_Experiment.ipynb` | Complete mild-filter experiment: 40 Hz low-pass view, paired training, fold-9 selection, fold-10 testing, and performance reporting. |
| `ECE592_PTBXL_Final_Review_Experiment_Aggressive_Filter.ipynb` | Same pipeline with a 25 Hz cutoff throughout training and evaluation, a separately trained model, and a separate output directory. |
| `README.md` | Setup, implementation guide, experiment commands, and results. |

## Data and experiment design

Download [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). Both notebooks require `ptbxl_database.csv`, `scp_statements.csv`, and the 100 Hz waveform files under `records100/`. Keep the waveform paths and accompanying `.hea`/`.dat` files intact.

The default `DATA_ROOT` is:

```python
PROJECT_DIR = Path.cwd()
DATA_ROOT = PROJECT_DIR / 'ptb-xl-1.0.3' / 'ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
```

Change `DATA_ROOT` in each notebook if your extracted dataset has a different location. It must point directly to the directory containing the two CSVs and `records100/`.

- **Folds 1–8:** training, 17,418 ECGs.
- **Fold 9:** validation, 2,183 ECGs; selects the checkpoint, MI cutoff, and review weights.
- **Fold 10:** testing, 2,198 ECGs; applies frozen choices.
- Every patient stays in one split. Per-lead normalization uses original training recordings only.
- MI label: any present diagnostic code mapped to the MI superclass, without an extra likelihood cutoff.
- Recording-problem label: any nonempty selected noise, drift, or electrode annotation. An absent tag is not proof of a clean recording.

## Setup

Python 3.11 or 3.12 is suitable. The recorded runs used PyTorch 2.5.1 and NumPy 2.0.1. A CUDA-capable GPU is recommended for training; the notebooks automatically select CUDA when available and otherwise use CPU.

Create an environment from the repository directory. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 numpy==2.0.1 pandas scipy scikit-learn matplotlib wfdb tqdm jupyter nbconvert ipykernel
python -m ipykernel install --user --name ecg-review --display-name "ECG Review"
```

On macOS/Linux, activate with `source .venv/bin/activate` instead. GPU installations may require a platform-specific PyTorch wheel; use the [official installer](https://pytorch.org/get-started/locally/) if CUDA is not detected. The other dependencies are not version-locked by the saved experiment metadata.

Check the environment:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Run the experiments

From the repository directory, set `DATA_ROOT` and use a fresh `RUN_NAME` for each new training experiment. The defaults are `paired_transformer_seed592_v1` and `paired_transformer_seed592_aggressive25hz_v1`. Each saves beneath `outputs/<RUN_NAME>/`.

Run each command below as one line:

```powershell
python -m jupyter nbconvert --to notebook --execute ECE592_PTBXL_Final_Review_Experiment.ipynb --ExecutePreprocessor.kernel_name=ecg-review --ExecutePreprocessor.timeout=-1 --output mild_executed.ipynb
python -m jupyter nbconvert --to notebook --execute ECE592_PTBXL_Final_Review_Experiment_Aggressive_Filter.ipynb --ExecutePreprocessor.kernel_name=ecg-review --ExecutePreprocessor.timeout=-1 --output stronger_executed.ipynb
```

Alternatively, open each notebook in VS Code or Jupyter, select the ECG Review kernel, and run all cells in order. `RUN_FINAL_TEST = True` enables the complete fold-10 evaluation. Both notebooks train independently; neither needs the other notebook's model.

The training cell intentionally stops if the same output directory already contains `test_evaluation_identity.json`. Restarting the kernel does not remove that file. For a new experiment, change `RUN_NAME`; do not overwrite an evaluated run accidentally.

### Main settings

| Setting | Value |
|---|---|
| Filter | Second-order Butterworth, forward/backward per lead; cutoff 40 Hz or 25 Hz per pass |
| Input | 12 leads × 1,000 samples; 40 patches of 25 samples |
| Transformer | Embedding 64; 3 layers; 4 attention heads; feed-forward width 128; dropout 0.1 |
| Optimizer | AdamW; learning rate 0.001; weight decay 0.0001 |
| Training | Batch 64 original/filtered pairs; maximum 30 epochs; patience 7; seed 592 |
| Loss | Average original/filtered MI BCE + 0.25 × original recording-problem BCE |
| Checkpoint | Highest original-view MI average precision on fold 9 |
| MI cutoff | Highest cutoff achieving at least 90% fold-9 sensitivity |
| Review weights | Nonnegative, sum to 1, grid spacing 0.1; selected on fold 9 at 10% review |
| Evaluation | 0%, 10%, and 20% review; paired patient bootstrap with 1,000 resamples |

## Project-specific implementation

I developed the project-specific pipeline in both notebooks, including:
- Data preparation: creating the MI and recording-problem labels, separating patients across training/validation/test folds, and calculating training-only normalization.
- Paired ECG processing: loading each recording and generating its original and filtered views, with separate experiments using 40 Hz and 25 Hz filters.
- Model and training: configuring the compact waveform transformer, implementing patch embedding and the two prediction heads, and combining MI and recording-problem losses.
- Review selection: calculating uncertainty, disagreement, and quality scores; selecting their weights on validation data; and flagging recordings within fixed review budgets.
- Evaluation: testing frozen settings on fold 10, comparing review rules, generating performance tables and plots, and calculating patient-bootstrap confidence intervals.

Standard components come from **PyTorch** (linear/transformer layers, losses, optimizer, and loaders), **SciPy** (`butter`, `sosfiltfilt`, and `sosfreqz`), **WFDB** (waveform reading), **scikit-learn** (classification metrics and curves), **NumPy/pandas** (arrays and tables), and **Matplotlib** (plots). PTB-XL supplies waveforms and annotations. The confidence ranking follows established maximum-probability error detection; the controlled comparison of additional clues is the project experiment.

### Classes

| Class / method | What the project code does |
|---|---|
| `PairedECGDataset.__init__` | Stores a split's metadata and training-derived normalization. |
| `PairedECGDataset.__len__` | Returns the split's number of ECGs. |
| `PairedECGDataset.__getitem__` | Reads an original ECG, creates the filtered view, normalizes both, and returns tensors, targets, and ECG ID. |
| `ReviewTransformer.__init__` | Defines the patch projection, learned positions, encoder, pooling normalization, and MI/recording-problem heads. |
| `ReviewTransformer.forward` | Embeds all-lead time patches, applies the encoder and mean pooling, and returns two logits per recording. |

### Functions

Both notebooks define the same functions.

| Function | Purpose |
|---|---|
| `annotation_present` | Converts a selected metadata field into an annotation-present flag. |
| `read_waveform` | Loads and checks an ECG, then orders leads consistently. |
| `filtered_view` | Applies the configured low-pass filter along time for every lead. |
| `safe_ratio` | Calculates a ratio, returning NaN for an empty denominator. |
| `classification_metrics` | Computes AUROC, AP, sensitivity, specificity, accuracy, and confusion counts. |
| `classification_summary` | Displays the four supporting MI metrics with plain-language labels. |
| `predict_pairs` | Runs both views through the same model and collects `p0`, `p1`, `q`, labels, IDs, and loss. |
| `choose_mi_cutoff` | Selects the validation MI cutoff for the sensitivity target. |
| `review_components` | Calculates uncertainty `U`, disagreement `D`, and predicted problem score `Q`. |
| `retained_mask` | Selects predictions to keep without review, using score order and ECG ID for ties. |
| `review_statistics` | Counts selected/remaining errors and calculates review precision and recall. |
| `evaluate_rules` | Applies each fixed weight vector at each requested review budget. |
| `select_review_weights` | Searches allowed weight combinations on fold 9; minimizes remaining errors at 10% review. |
| `review_summary` | Builds the main performance table: budget, selected count, total errors, flagged errors, precision, and recall. |
| `error_breakdown` | Separates selected errors into false alarms and missed MI cases, alongside their totals. |
| `show_performance` | Displays the main table and supporting error breakdown. |
| `plot_review_results` | Plots errors flagged, review precision, and error-detection recall at equal budgets. |
| `file_sha256` | Hashes a saved file for experiment identity checks. |
| `object_sha256` | Hashes the frozen experiment configuration. |
| `bootstrap_review` | Resamples patients jointly across rules and returns intervals and paired differences. |

Notebook-level cells construct labels and splits, fit normalization, optimize the model, save settings, evaluate fold 10, and export subgroup/case analyses. The training loop is a notebook cell rather than a separate function.

## Scores and outputs

`p0` is the original MI score and determines classification. `p1` is the same model's MI score on the filtered view. `q` is its predicted recording-problem score on the original view; higher means more likely to have an annotated problem.

```python
U = 1 - abs(2 * p0 - 1)
D = abs(p0 - p1)
Q = q
review_priority = a * U + b * D + c * Q
```

The highest-priority recordings are flagged. Weights are selected after training on fold 9, not learned by backpropagation. Zero weights are allowed. Uncertainty is centered at 0.5 even when the selected classification cutoff is lower.

The main result files under each run are:

| Output | Contents |
|---|---|
| `best_model.pt`, `normalization.npz` | Selected model weights and training normalization. |
| `frozen_choices.json`, `test_evaluation_identity.json` | Experiment settings and identity checks for saved test predictions. |
| `training_history.csv`, `label_split_manifest.csv` | Learning history and split/label metadata. |
| `selected_review_weights.csv`, `validation_weight_search.csv` | Selected review weights and validation search results. |
| `validation_performance_summary.csv`, `test_performance_summary.csv` | Main performance tables. |
| `test_MI_performance_summary.csv` | Original/filtered MI AUROC, AP, sensitivity, and specificity. |
| `test_error_breakdown.csv` | Selected false alarms and missed MI cases with total counts. |
| `test_performance_improvements.csv` | Improvements over confidence alone and patient-bootstrap intervals. |
| `test_predictions.csv`, `test_review_decisions.csv` | Per-recording scores and decisions. |
| `test_review_comparison.png` | Main performance charts at both review budgets. |
| `test_quality_subgroups.csv`, `test_case_analysis.csv` | Optional subgroup and individual-case details. |

Errors flagged is the main measure. Review precision is errors flagged divided by ECGs selected; error-detection recall is errors flagged divided by all classification errors. Compare rules at the same budget.

## Main test results

All methods select 220 ECGs at 10% review and 440 at 20% review.

| Pipeline | Review budget | Confidence-only errors flagged | Disagreement errors flagged | Disagreement precision | Disagreement error recall |
|---|---:|---:|---:|---:|---:|
| Mild, 40 Hz | 10% | 89 | 121 | 55.00% | 18.22% |
| Mild, 40 Hz | 20% | 192 | 238 | 54.09% | 35.84% |
| Stronger, 25 Hz | 10% | 101 | 121 | 55.00% | 17.87% |
| Stronger, 25 Hz | 20% | 216 | 249 | 56.59% | 36.78% |

## References

- [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [Strodthoff et al., Deep Learning for ECG Analysis](https://doi.org/10.1109/JBHI.2020.3022989)
- [Hendrycks and Gimpel, confidence-based error detection](https://arxiv.org/abs/1610.02136)
- [Geifman and El-Yaniv, selective classification](https://arxiv.org/abs/1705.08500)
- [Vranken et al., uncertainty estimation for ECG analysis](https://doi.org/10.1093/ehjdh/ztab045)
- [Clifford et al., ECG signal-quality assessment](https://doi.org/10.1088/0967-3334/33/9/1419)
