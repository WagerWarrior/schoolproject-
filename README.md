# Student Dropout Classification

ITEC 3040 Group I investigates one question: does adding first-semester progress
improve classification of recorded dropout outcomes compared with enrollment
information alone? A uses 11 enrollment inputs; B adds six semester-one inputs.
Dropout is 1; Enrolled and Graduate are 0. This is a classroom demonstration.

## Quick start

Download and extract the source ZIP, or clone
[the repository](https://github.com/WagerWarrior/schoolproject-).
Open a terminal **inside the project folder**. Use Python 3.12.

### 1. Create the environment and install packages

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run commands using `.\.venv\Scripts\python.exe`
in place of `python`; activation is only a convenience. Python 3.12 must already
be installed. Check the active version with `python --version`.

### 2. Download the assigned data

Download `dataset.csv` from the
[Kaggle dataset page](https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention)
(a free sign-in may be required). Extract it if downloaded as a ZIP, create
`data/raw` in the project folder, and place the file at `data/raw/dataset.csv`.
Use the assigned file with **4,424 rows and 35 columns**, including `Target`.
The original UCI version has different category codes and additional columns;
it is not a replacement for this assigned CSV.

### 3. Prepare the data and build the app model

Run these commands in order in the activated environment:

```bash
python 01_clean_unknown_codes.py
python 02_check_numeric_columns.py
python 03_check_enrollment_categories.py
python 04_split_data.py
python 19_build_app_model.py
```

Steps 01–03 check and decode the data. Step 04 saves the training/test membership.
Step 19 learns the already-selected model from training rows only; it does not
choose new settings or evaluate the test set. If it says the model already exists,
no rebuild is needed. Do not delete the existing model just to run setup again.

### 4. Check and open the app

```bash
python check_app.py
python -m streamlit run app.py
```

Open http://127.0.0.1:8501. Stop the app with Ctrl+C in the terminal.
Next time, activate the same environment and run the Streamlit command again.
You do not need to repeat data preparation or model building.

The app has three pages:

- **Results:** compares saved validation results and shows final test results separately.
- **What mattered:** shows which inputs the model relied on in validation.
- **Try a made-up profile:** scores a fictional student using the saved pipeline and cutoff 0.3.

For Alex, keep the defaults: score **0.400**. Change only courses passed from
4 to 6 and calculate again: score **0.117**. This illustrates model behavior,
not a calibrated probability or proof that a change causes a real outcome.
Inputs are not saved. The app runs locally; GitHub hosts its source code.

The Results and What mattered pages work from tracked aggregate files even when
the local model is missing. The fictional-profile page and `check_app.py` need
the model from step 19. Raw data, fitted models, environments and row-level
predictions are excluded from Git; they must be created locally as above.

## Where to start reading

Read `Code Guide.txt` for definitions and the purpose of each script. Start with
`feature_plan.json`, `04_split_data.py`, `preprocessing.py`,
`08_train_first_models.py`, then the scoring block in `app.py`.
`submission/Requirements Walkthrough.txt` maps every requirement to its evidence.
The report and intake are in `report/`; current submission status is in
`submission/Submission Checklist.txt`.

## Current status: final B model evaluated

Interpretation completed in step 18 using final-model coefficients and
training-only validation permutation importance. No final settings changed.

We locked logistic regression B, C=1, cutoff 0.3 before opening the held-out
test data. We fitted a fresh preprocessing/model pipeline on all 3,539 training
rows and evaluated once on the 885 test rows. No settings changed afterward.

| Final test metric | Value |
| --- | ---: |
| Accuracy | 0.8102 |
| Precision | 0.6835 |
| Recall | 0.7606 |
| F1 | 0.7200 |
| ROC-AUC | 0.8851 |
| Average precision | 0.8255 |
| PR-AUC (trapezoidal) | 0.8250 |

Test counts: 216 caught dropouts, 68 missed dropouts, 100 false alarms and 501
correct other outcomes. There were 284 actual dropouts and 601 other outcomes.
The model flagged 316 students. These results are for B only; our A/B comparison
remains based on validation, not a held-out comparison of A and B.

Configuration: `final_model_config.json`; results: `results/final_test_metrics.json`.
The local `models/final_logistic_b.joblib` stores the pipeline, input columns and
cutoff together. Its scores are not established to be calibrated probabilities.
The app must apply cutoff 0.3 to `predict_proba(... )[:, 1]`, rather than relying
on the classifier's default `predict()` cutoff. Model and individual test
prediction files are excluded from Git. The script refuses to overwrite an
existing evaluation. Do not tune on these test results.

The sections below document earlier experiments and their decisions at the time.

ITEC 3040 course project comparing enrollment information (A) with enrollment
plus first-semester results (B). Dropout is 1; Enrolled and Graduate are 0.

The project includes data checks, training-only exploration, encoding, scaling,
a baseline, three classification methods, tuning, the final B evaluation,
model interpretation, and a local Streamlit app. See Requirements Review.txt
for the remaining submission work and Code Guide.txt for a simple reading order.

## Reproduce the experiments (optional for running the app)

The quick start above is enough for the app. The commands below regenerate the
research outputs and can replace existing validation summaries. Use a separate
copy of the project if you want to preserve the supplied results unchanged.

```bash
python 01_clean_unknown_codes.py
python 02_check_numeric_columns.py
python 03_check_enrollment_categories.py
python 04_split_data.py
python 05_explore_training_data.py
python 06_preview_one_hot_encoding.py
python 07_preview_scaling.py
python 08_train_first_models.py
python 09_review_errors.py
python 10_train_decision_tree.py
python 11_train_random_forest.py
python 12_try_tree_depth5.py
python 13_try_tree_depth7.py
python 14_tune_logistic_c.py
python 15_tune_forest_leaf.py
python 16_compare_cutoffs.py
```

After locking the model settings, the final evaluation was run with
`python 17_evaluate_final_model.py`. Read the saved results rather than rerunning
it to guide further tuning. The application is built; the final report draft still needs team review and completion.

After the final artifact exists, `python 18_explain_model.py` explains weights
and original-column importance using training-only folds. It does not rerun
the test evaluation or overwrite the final model.

## What the model learned

We shuffled each original column in validation data and measured the drop in
average precision, repeating five times in each of five folds. This evaluates
the locked model setup using training-only refits. Bigger drops mean that
the model relied more on that column in this check.

| Original column | Mean average-precision drop |
| --- | ---: |
| First-semester courses passed | 0.4582 |
| First-semester courses enrolled | 0.0672 |
| First-semester credited courses | 0.0447 |
| Degree program | 0.0267 |
| Application mode | 0.0130 |
| Age at enrollment | 0.0098 |

These are metric decreases, not percentages of total importance. They do not
sum to one. The courses-passed coefficient is negative: holding other inputs
fixed, more passed courses lowers the model's dropout score. Numerical weights
are per one training standard deviation, not per original unit. Category
coefficients are conditional contributions, not standalone risk rankings.

Average grade's mean importance decrease was 0.0014 with repeat/fold spread
0.0024. Related columns can share information. Low incremental importance does
not mean grades never matter. Shuffling related counts can also create impossible
combinations (such as passed greater than enrolled), potentially exaggerating
importance. Treat this as a diagnostic, not a causal ranking or a reason to
change features after testing. All features and final settings remain unchanged.
See `results/column_importance_summary.csv` and `results/final_numeric_weights.csv`.

The preview scripts explain preprocessing; their fitted transformations must
not be reused for cross-validation. The training scripts fit new pipelines
within each training fold.

## Initial validation experiments (historical)

These bullets describe the initial experiments, before tuning and final testing.
The completed final evaluation is documented at the top of this README.

- Stratified 80/20 split, seed 42: 3,539 training students and 885 test students.
- Identical five-fold training-only validation for A and B.
- Initial prediction cutoff 0.5; no tuning or class weighting yet.
- Logistic regression uses one-hot encoding and numerical standardization.
- Trees use one-hot encoding without scaling, maximum depth 3, seed 42.
- Random forests use one-hot encoding without scaling, 100 trees, seed 42,
  default unrestricted depth, bootstrap sampling and random feature subsets.
- Results are validation results, not final test results. Test data was reserved at this stage.
- Average precision and trapezoidal PR-AUC are recorded separately. Trapezoidal
  PR-AUC can be misleading for constant-score baselines because of interpolation.

| Initial model | Mean validation F1 | Mean validation accuracy |
| --- | ---: | ---: |
| Baseline | 0.000 | 67.9% |
| Logistic A | 0.459 | 72.3% |
| Logistic B | 0.702 | 82.9% |
| Tree A | 0.503 | 70.5% |
| Tree B | 0.642 | 80.1% |
| Forest A | 0.466 | 72.0% |
| Forest B | 0.667 | 81.2% |

Saved full-training models and tree rules are provisional, not selected final models.
See `Learning Notes.txt` for explanations and `Project Decision Log.txt` for decisions.

## First tuning comparison: depth 3 versus 5

Only tree depth changed; folds, features, seed and cutoff remained the same.
Depth-3 results are preserved. See `results/tree_depth_comparison.csv`.

| Inputs | Depth-3 mean F1 | Depth-5 mean F1 |
| --- | ---: | ---: |
| A: enrollment | 0.503 | 0.491 |
| B: plus semester one | 0.642 | 0.675 |

Depth 5 improved B in four of five folds, but not A. B caught 700 dropouts
versus 637, with 233 false alarms versus 206. Its F1 standard deviation across
folds rose from 0.025 to 0.033. Logistic B still has a higher initial mean F1
(0.702). No final model had been selected at that stage.

## Depth-7 comparison

We also tried depth 7 with the same folds, seed, input sets and cutoff.

| Inputs | Depth 3 F1 | Depth 5 F1 | Depth 7 F1 |
| --- | ---: | ---: | ---: |
| A: enrollment | 0.503 | 0.491 | 0.496 |
| B: plus semester one | 0.642 | 0.675 | 0.651 |

Depth 5 remains B's best tested depth by mean validation F1; depth 3 remains
A's best. Increasing depth to 7 did not improve B. This alone does not prove
overfitting. Logistic B still leads these candidates on mean validation F1.
The test group was still reserved at that stage. Run step 13 after steps 10 and 12 to rebuild
the complete three-depth comparison.

## Logistic regression C comparison

We compared `C=0.1`, `1` and `10` with the same folds and cutoff 0.5.
Smaller C applies a stronger penalty on large weights. Encoding and scaling
were fitted separately within each training fold. Only C changed.

| Inputs | C=0.1 mean F1 | C=1 mean F1 | C=10 mean F1 |
| --- | ---: | ---: | ---: |
| A: enrollment | 0.4121 | 0.4585 | 0.4676 |
| B: plus semester one | 0.6954 | 0.7017 | 0.7014 |

For B, C=1 and C=10 are effectively tied at this precision; the tiny difference
is not evidence of a meaningful improvement. We retained C=1 as the B
candidate. C=10 leads A on mean F1 at cutoff 0.5, but not on every metric.
These are tuning results, not unbiased final performance estimates. At this stage no final
model had been selected or tested. See `results/logistic_c_summary.csv` for fold
means and standard deviations.

## Random forest leaf-size comparison

We compared random forest `min_samples_leaf=1,5,10` with 100 trees, seed 42,
the same five folds and cutoff 0.5. Larger leaves require more training samples
in each endpoint. Encoding is fitted within each fold; no scaling is used.

| Inputs | Leaf size 1 F1 | Leaf size 5 F1 | Leaf size 10 F1 |
| --- | ---: | ---: | ---: |
| A: enrollment | 0.4661 | 0.4191 | 0.3927 |
| B: plus semester one | 0.6667 | 0.6536 | 0.6494 |

Leaf size 1 retains the highest mean F1 at cutoff 0.5 for both input sets.
Larger leaves improved precision but reduced recall. They did not improve all
metrics together. These tuning results do not establish final test performance.
See `results/forest_leaf_summary.csv` for all metrics and fold variation.

## Validation cutoff comparison

We compared score cutoffs 0.3, 0.4, 0.5 and 0.6 using saved out-of-fold
logistic predictions: A with C=10 and B with C=1. No retraining or test data.
These are separately tuned candidates; their differences do not isolate the
feature effect as strictly as the earlier matched-setting A/B comparisons.

| B cutoff | Mean precision | Mean recall | Mean F1 | Caught dropouts | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.666 | 0.779 | 0.718 | 886 | 445 |
| 0.4 | 0.735 | 0.696 | 0.714 | 791 | 288 |
| 0.5 | 0.798 | 0.627 | 0.702 | 713 | 181 |
| 0.6 | 0.845 | 0.565 | 0.677 | 642 | 119 |

Lower cutoffs flag more students, catching more dropouts and creating more false
alarms. Cutoff 0.3 has the highest mean F1 in this limited grid, but the error
trade-off needed justification before selection. We subsequently locked 0.3;
see the final model section above for the completed evaluation.
ROC-AUC, average precision and PR-AUC are unchanged because scores are unchanged.
See `results/cutoff_comparison.csv` for both candidates and all counts.

## Limitations

This is retrospective classification of recorded outcomes at one Portuguese
institution. No dropout dates are available to establish future dropout after
semester one. Still enrolled does not guarantee eventual graduation. Results
describe associations, not causes. Application order has a documented source
ambiguity. Parental information can act as a socioeconomic proxy and requires
fairness review. This is an educational project, not a system for real student
admission, funding or intervention decisions.

### Guided fictional example

On **Try a made-up profile**, keep the defaults and calculate: score **0.400**, above the **0.3** cutoff. Change only **Courses passed** from 4 to 6: score **0.117**, below the cutoff. These illustrate model behavior, not calibrated probabilities or causal effects. The in-app walkthrough explains each step. Styling is in `app.css`.

## Subgroup review and report draft

Run `python 20_review_subgroup_errors.py` after steps 01–04 and 14. It uses saved
validation scores for B, C=1 and reapplies cutoff 0.3. It does not retrain or load
test predictions. The output is `results/subgroup_validation_summary.csv`.
Groups below 30 students have outcome counts/rates withheld; rates with denominators
below 20 are blank. These are reporting choices, not guarantees of reliability or privacy.
Binary audit groups retain source codes pending confirmation of descriptive labels.
Gender code 0/1 false-positive rates were 15.2%/26.9%, with recall 73.2%/82.9%.
This post-selection validation review does not establish fairness or causation.

`report/Student Dropout Report Draft.docx` covers the three methods, EDA, preparation,
validation, final testing, interpretation, subgroup review, app and limitations.
The report includes the EDA plot and agreed team responsibilities. Andrew’s assigned
work remains pending; members must confirm completed contributions before submission.
Include the updated intake/dictionary and retain the original proposal timeline. The November 30 code review and checks are recorded in
`submission/Code Review.txt`.

The updated shared presentation and proposed team rehearsal sections are linked in
`submission/Presentation Review.txt` and `submission/Team Presentation Plan.txt`.

## Updated intake and data dictionary

The current intake is in `report/Group I Intake and Data Dictionary Updated.docx`.
It explains the project choices, evidence, limitations and changes from the proposal.
`resources/data_dictionary.csv` covers all 35 source columns and the derived target;
`resources/verified_code_mappings.json` supplies the complete category code keys.
See `submission/Submission Checklist.txt` for checked upload requirements and remaining
team contribution statements. Prepared files have not been uploaded to eClass.
