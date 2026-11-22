"""Export saved aggregate results and the locked model's parameters for web/.

Run: python 20_export_web_data.py [path/to/final_logistic_b.joblib]

Writes web/data.js. It contains only aggregate result files and fitted model
parameters (category lists, scaler means/scales, weights, intercept). No
student rows are exported. The script checks that the plain logistic
regression math the web page uses matches predict_proba before saving.
"""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else folder / 'models/final_logistic_b.joblib'
results = folder / 'results'

artifact = joblib.load(model_path)
pipeline = artifact['pipeline']
prepare = pipeline.named_steps['prepare']
classifier = pipeline.named_steps['classifier']
encoder = prepare.named_transformers_['categories']
scaler = prepare.named_transformers_['numbers']
groups = {name: list(columns) for name, _, columns in prepare.transformers_}
weights = classifier.coef_[0]

# Split the flat weight vector back into the three transformer groups.
position = 0
category_weights = {}
for column, categories in zip(encoder.feature_names_in_, encoder.categories_):
    category_weights[column] = weights[position:position + len(categories)].tolist()
    position += len(categories)
numeric_weights = weights[position:position + len(groups['numbers'])].tolist()
position += len(groups['numbers'])
binary_weights = weights[position:position + len(groups['binary'])].tolist()
assert position + len(groups['binary']) == len(weights)

model = {
    'input_columns': artifact['input_columns'],
    'cutoff': artifact['cutoff'],
    'intercept': float(classifier.intercept_[0]),
    'categories': {c: [str(v) for v in cats] for c, cats in zip(encoder.feature_names_in_, encoder.categories_)},
    'category_weights': category_weights,
    'numeric_columns': groups['numbers'],
    'numeric_mean': scaler.mean_.tolist(),
    'numeric_scale': scaler.scale_.tolist(),
    'numeric_weights': numeric_weights,
    'binary_columns': groups['binary'],
    'binary_weights': binary_weights,
}


def manual_score(profile):
    z = model['intercept']
    for column, categories in model['categories'].items():
        if profile[column] in categories:
            z += model['category_weights'][column][categories.index(profile[column])]
    for i, column in enumerate(model['numeric_columns']):
        z += model['numeric_weights'][i] * (profile[column] - model['numeric_mean'][i]) / model['numeric_scale'][i]
    for i, column in enumerate(model['binary_columns']):
        z += model['binary_weights'][i] * profile[column]
    return 1 / (1 + np.exp(-z))


# Check the web math against sklearn on random made-up profiles.
rng = np.random.default_rng(0)
for _ in range(200):
    profile = {c: rng.choice(cats) for c, cats in model['categories'].items()}
    for column in model['numeric_columns']:
        profile[column] = float(rng.integers(0, 20))
    for column in model['binary_columns']:
        profile[column] = int(rng.integers(0, 2))
    row = pd.DataFrame([profile])[model['input_columns']]
    expected = pipeline.predict_proba(row)[0, 1]
    assert abs(manual_score(profile) - expected) < 1e-9, 'web math does not match the pipeline'

alex = {
    'Course': 'Nursing', 'Application mode': model['categories']['Application mode'][0],
    'Previous qualification': 'Secondary education',
    "Mother's qualification": 'Unknown', "Father's qualification": 'Unknown',
    "Mother's occupation": 'Not specified (source blank)',
    "Father's occupation": 'Not specified (source blank)',
    'Age at enrollment': 20, 'Application order': 1,
    'Daytime/evening attendance': 1, 'Displaced': 0,
    'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6,
    'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': 4,
    'Curricular units 1st sem (grade)': 12.0, 'Curricular units 1st sem (without evaluations)': 0,
}
alex_score = float(pipeline.predict_proba(pd.DataFrame([alex])[model['input_columns']])[0, 1])

folds = pd.concat([pd.read_csv(results / name) for name in
                   ['first_models_folds.csv', 'decision_tree_folds.csv', 'random_forest_folds.csv']])
comparison = folds.groupby('model', sort=False)[['accuracy', 'precision', 'recall', 'F1']].mean()
cutoffs = pd.read_csv(results / 'cutoff_summary.csv', header=[0, 1], index_col=[0, 1, 2])
importance = pd.read_csv(results / 'column_importance_summary.csv')

data = {
    'metrics': json.loads((results / 'final_test_metrics.json').read_text()),
    'comparison': [{'model': m, **row.round(4).to_dict()} for m, row in comparison.iterrows()],
    'cutoffs': [{'version': v, 'C': int(c), 'cutoff': float(k),
                 **{metric: round(float(cutoffs.loc[(v, c, k), (metric, 'mean')]), 4)
                    for metric in ['accuracy', 'precision', 'recall', 'F1']}}
                for v, c, k in cutoffs.index],
    'importance': [{'column': r.column, 'mean': round(r.mean, 5), 'std': round(r.std, 5)}
                   for r in importance.itertuples()],
    'model': model,
    'alex': {'profile': alex, 'score': alex_score},
}
destination = folder / 'web/data.js'
destination.parent.mkdir(exist_ok=True)
destination.write_text('// Generated by 20_export_web_data.py. Aggregate results and model parameters only.\n'
                       'window.PROJECT = ' + json.dumps(data, indent=1) + ';\n')
print(f'Web math matches the pipeline on 200 random profiles. Alex score: {alex_score:.4f}')
print(f'Saved {destination.relative_to(folder)}')
