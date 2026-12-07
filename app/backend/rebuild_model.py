"""Rebuild delay_model.joblib locally when the shared Drive copy is missing.

Follows Stephen's model_feature_schema.json: random forest, "plus_weather" feature set
(24 features), target DELAYED, trained on SPLIT == 'train' (Jan-Sep 2024) only.
History-rate features are rebuilt as "strictly prior calendar-date outcomes": for each
training flight, the delay rate of that group (route / carrier / origin-hour) on the most
recent earlier date that had flights, matching history_rate_lookup.json's convention.

This is a local stand-in. Probabilities will be close to, not identical with, the numbers
on the slides (those came from Stephen's original export).

Usage, from final_project/app/backend:
    python rebuild_model.py
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = os.environ.get('FLIGHTSENSE_BASE') or os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
RESULTS = os.path.join(BASE, '05_results')
DATA = os.path.join(BASE, '02_data_clean', 'flights_2024_model_ready.parquet')
OUT = os.path.join(RESULTS, 'delay_model.joblib')

schema = json.load(open(os.path.join(RESULTS, 'model_feature_schema.json'), encoding='utf-8'))
lookup = json.load(open(os.path.join(RESULTS, 'history_rate_lookup.json'), encoding='utf-8'))
FEATURES: list[str] = schema['features']
TARGET = schema['target']
CATS = ['OP_UNIQUE_CARRIER', 'ORIGIN', 'DEST']
NUMS = [f for f in FEATURES if f not in CATS]
FALLBACK = float(lookup['global_fallback_rate'])

df = pd.read_parquet(DATA)
df['FL_DATE'] = pd.to_datetime(df['FL_DATE'])
train = df[df['SPLIT'] == 'train'].copy()
test = df[df['SPLIT'] == 'test'].copy()
print(f'train {len(train):,}  test {len(test):,}  late rate train {train[TARGET].mean():.3f}')


def prior_day_rate(frame: pd.DataFrame, keys: list[str], name: str) -> pd.Series:
    """Delay rate of the group's most recent earlier date, per flight (train rows only)."""
    daily = (frame.groupby(keys + ['FL_DATE'])[TARGET].agg(['sum', 'count']).reset_index())
    daily['rate'] = daily['sum'] / daily['count']
    daily = daily.sort_values('FL_DATE')
    # shift so that each date sees the rate of the previous date in its group
    daily['prior_rate'] = daily.groupby(keys)['rate'].shift(1)
    daily = daily[keys + ['FL_DATE', 'prior_rate']]
    left = frame[keys + ['FL_DATE']].reset_index()
    merged = pd.merge_asof(left.sort_values('FL_DATE'), daily.sort_values('FL_DATE'),
                           on='FL_DATE', by=keys, direction='backward')
    out = merged.set_index('index')['prior_rate'].reindex(frame.index)
    # merge_asof backward includes same-date rows; those already carry the *previous* date's
    # rate through the shift above, so no leakage from the same day.
    return out.fillna(FALLBACK).rename(name)


train['HIST_ROUTE_DELAY_RATE'] = prior_day_rate(train, ['ORIGIN', 'DEST'], 'HIST_ROUTE_DELAY_RATE')
train['HIST_AIRLINE_DELAY_RATE'] = prior_day_rate(train, ['OP_UNIQUE_CARRIER'], 'HIST_AIRLINE_DELAY_RATE')
train['HIST_ORIGIN_HOUR_DELAY_RATE'] = prior_day_rate(train, ['ORIGIN', 'DEP_HOUR'], 'HIST_ORIGIN_HOUR_DELAY_RATE')

# Test rows: apply the same lookup model_tools.py uses at inference time.
def apply_lookup(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame['HIST_ROUTE_DELAY_RATE'] = [lookup['route_rates'].get(f'{o}|{d}', FALLBACK)
                                      for o, d in zip(frame['ORIGIN'], frame['DEST'])]
    frame['HIST_AIRLINE_DELAY_RATE'] = [lookup['carrier_rates'].get(str(c), FALLBACK)
                                        for c in frame['OP_UNIQUE_CARRIER']]
    frame['HIST_ORIGIN_HOUR_DELAY_RATE'] = [lookup['origin_hour_rates'].get(f'{o}|{int(h)}', FALLBACK)
                                            for o, h in zip(frame['ORIGIN'], frame['DEP_HOUR'])]
    return frame

test = apply_lookup(test)

pre = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), CATS),
    ('num', SimpleImputer(strategy='median'), NUMS),
])
model = Pipeline([
    ('pre', pre),
    # RF_TREES lets a small host (e.g. Render free tier) build a lighter model.
    ('rf', RandomForestClassifier(n_estimators=int(os.environ.get('RF_TREES', 400)),
                                  min_samples_leaf=10, max_features='sqrt',
                                  n_jobs=-1, random_state=42)),
])
model.fit(train[FEATURES], train[TARGET].astype(int))

p = model.predict_proba(test[FEATURES])[:, 1]
y = test[TARGET].astype(int)
print(f'test ROC-AUC {roc_auc_score(y, p):.3f}  (slides: 0.66)')
print(f'test avg precision {average_precision_score(y, p):.3f}  (slides: 0.32)')
flag = p >= schema['threshold']
print(f'precision at {schema["threshold"]}: {y[flag].mean():.2f}  recall {flag[y == 1].mean():.2f}  (slides: 0.40 / 0.18)')

for fid, label in [('UA1778_2024-11-03_DFWORD_1229', 'stormy UA1778, slides 25%'),
                   ('AA328_2024-11-12_DFWORD_0835', 'calm AA328, slides 10%')]:
    m = test[(test['OP_CARRIER_FL_NUM'] == float(fid.split('_')[0][2:])) &
             (test['FL_DATE'] == pd.Timestamp(fid.split('_')[1]))]
    m = m[m['ORIGIN'] == fid.split('_')[2][:3]]
    if len(m):
        print(f'{label}: {model.predict_proba(m[FEATURES])[0, 1]:.1%}')

joblib.dump(model, OUT)
print('saved', OUT)
