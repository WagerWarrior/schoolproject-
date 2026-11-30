"""Rebuild the locked app artifact from training data only, without test evaluation."""
from pathlib import Path
import json
import warnings
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from preprocessing import make_preprocessor

folder = Path(__file__).resolve().parent
destination = folder / 'models/final_logistic_b.joblib'
# Avoid replacing a model that has already been built.
if destination.exists():
    raise SystemExit('The model already exists; no rebuild needed.')
# Read the settings chosen before final testing; do not choose new settings here.
config = json.loads((folder / 'final_model_config.json').read_text())
plan = json.loads((folder / 'feature_plan.json').read_text())
columns = plan['model_b_columns']
# X holds the inputs and y holds the answers, using only the training students.
X = pd.read_csv(folder / 'data/split/X_train.csv', index_col='source_row_index')
y = pd.read_csv(folder / 'data/split/y_train.csv', index_col='source_row_index')['dropout']
# Check that every input row lines up with the correct student's answer.
assert X.index.equals(y.index)
# Refuse an incomplete or mixed split instead of silently saving a different model.
manifest = pd.read_csv(folder / 'data/split/split_manifest.csv', index_col='source_row_index')
training_ids = manifest.index[manifest['split'].eq('train')]
assert config['feature_set'] == 'B'
assert X.index.is_unique and len(X) == 3539
assert set(X.index) == set(training_ids)
assert y.isin([0, 1]).all()
# Match the final training script: do not save weights if learning fails to converge.
warnings.simplefilter('error', ConvergenceWarning)
# First encode and scale the inputs, then train logistic regression.
model = Pipeline([
    ('prepare', make_preprocessor('B')),
    ('classifier', LogisticRegression(C=config['C'], max_iter=config['max_iter'])),
])
# Learn from the training rows; the reserved test data is never loaded.
model.fit(X[columns], y)
destination.parent.mkdir(exist_ok=True)
# Save preparation, classifier, input order, and cutoff together for the app.
joblib.dump({'pipeline': model, 'cutoff': config['cutoff'],
             'input_columns': columns, 'config': config}, destination)
print('Saved the locked app model using training data only. No test evaluation.')
