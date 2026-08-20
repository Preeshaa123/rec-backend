from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

base = Path('data/bronze')

hcp = pd.read_csv(base / 'hcp_master.csv')
attendance = pd.read_csv(base / 'event_attendance.csv')
events = pd.read_csv(base / 'events.csv')
rx = pd.read_csv(base / 'hcp_rx_monthly.csv')
marketing = pd.read_csv(base / 'marketing_activity.csv')

# treatment = verified attendance at a completed event
completed = events.loc[events['status'].eq('Completed'), ['event_id']]
treated_hcp = attendance.merge(completed, on='event_id', how='inner')
treated_hcp = treated_hcp.loc[treated_hcp['verified_attended'].eq(1), ['hcp_id']].drop_duplicates()

treated_hcp['treatment'] = 1
all_hcp = hcp[['hcp_id','specialty','region','segment','active_flag']].copy()
all_hcp = all_hcp.merge(treated_hcp, on='hcp_id', how='left')
all_hcp['treatment'] = all_hcp['treatment'].fillna(0).astype(int)

# baseline Rx trends
rx['month'] = pd.to_datetime(rx['month'].astype(str) + '-01')
rx_pre = rx.sort_values('month').copy()
rx_pre = rx_pre[rx_pre['month'] < pd.Timestamp('2025-06-01')].copy()
pre = rx_pre.groupby('hcp_id').agg(
    avg_nrx_pre=('nrx', 'mean'),
    avg_trx_pre=('trx', 'mean'),
    nrx_trend_pre=('nrx', lambda s: (s.iloc[-3:] if len(s) >= 3 else s).mean() - (s.iloc[:3] if len(s) >= 3 else s).mean()),
)
# use a simpler, valid trend
pre['nrx_trend_pre'] = rx_pre.groupby('hcp_id')['nrx'].transform(lambda s: s.iloc[-3:].mean() - s.iloc[:3].mean())
pre = pre.groupby(level=0).first().reset_index()

post = rx.loc[rx['month'] >= pd.Timestamp('2025-06-01')].groupby('hcp_id').agg(
    avg_nrx_post=('nrx', 'mean'),
    avg_trx_post=('trx', 'mean'),
    total_nrx_post=('nrx', 'sum'),
)

marketing['date'] = pd.to_datetime(marketing['date'])
marketing_agg = marketing.groupby('hcp_id').agg(
    avg_rep_calls=('rep_calls', 'mean'),
    avg_emails=('emails', 'mean'),
    avg_samples=('samples', 'mean'),
    avg_other_events=('other_events', 'mean'),
)

analysis = all_hcp.merge(pre, on='hcp_id', how='left').merge(post, on='hcp_id', how='left').merge(marketing_agg, on='hcp_id', how='left')
analysis['avg_nrx_pre'] = analysis['avg_nrx_pre'].fillna(0)
analysis['avg_trx_pre'] = analysis['avg_trx_pre'].fillna(0)
analysis['nrx_trend_pre'] = analysis['nrx_trend_pre'].fillna(0)
analysis['avg_nrx_post'] = analysis['avg_nrx_post'].fillna(0)
analysis['avg_trx_post'] = analysis['avg_trx_post'].fillna(0)
analysis['avg_rep_calls'] = analysis['avg_rep_calls'].fillna(0)
analysis['avg_emails'] = analysis['avg_emails'].fillna(0)
analysis['avg_samples'] = analysis['avg_samples'].fillna(0)
analysis['avg_other_events'] = analysis['avg_other_events'].fillna(0)
analysis['outcome_delta_nrx'] = analysis['avg_nrx_post'] - analysis['avg_nrx_pre']

feature_cols = ['specialty','region','segment','active_flag','avg_nrx_pre','avg_trx_pre','nrx_trend_pre','avg_rep_calls','avg_emails','avg_samples','avg_other_events']
X = pd.get_dummies(analysis[feature_cols], columns=['specialty','region','segment'], dtype=float)
X = X.fillna(X.median(numeric_only=True))
y = analysis['treatment'].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    objective='binary:logistic',
    eval_metric='auc',
    random_state=42,
)
model.fit(X_train, y_train)
ps = model.predict_proba(X)[:,1]
analysis['propensity_score'] = ps
auc = roc_auc_score(y, ps)

# matching
tr = analysis.loc[analysis['treatment'].eq(1)].copy()
ct = analysis.loc[analysis['treatment'].eq(0)].copy()
used = set()
matched = []
for _, row in tr.sort_values('propensity_score').iterrows():
    cand = ct.loc[~ct.index.isin(used), 'propensity_score']
    if cand.empty:
        continue
    diff = (cand - row['propensity_score']).abs()
    idx = diff.idxmin()
    if diff.loc[idx] <= 0.10:
        used.add(idx)
        matched.append({
            'treated_hcp_id': row['hcp_id'],
            'control_hcp_id': ct.loc[idx, 'hcp_id'],
            'treated_outcome': row['outcome_delta_nrx'],
            'control_outcome': ct.loc[idx, 'outcome_delta_nrx'],
            'ite_nrx': row['outcome_delta_nrx'] - ct.loc[idx, 'outcome_delta_nrx'],
        })

matched = pd.DataFrame(matched)
att = matched['ite_nrx'].mean() if not matched.empty else 0.0

# bootstrap CI
rng = np.random.default_rng(42)
if not matched.empty:
    vals = matched['ite_nrx'].to_numpy()
    boot = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(400)]
    ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
else:
    ci_low = ci_high = 0.0

summary = {
    'treatment_hcp_count': int(analysis['treatment'].sum()),
    'control_hcp_count': int((analysis['treatment']==0).sum()),
    'matched_hcp_count': int(matched['treated_hcp_id'].nunique()) if not matched.empty else 0,
    'matched_pair_count': int(len(matched)),
    'propensity_auc': float(auc),
    'att': float(att),
    'att_ci': [float(ci_low), float(ci_high)],
    'top_features': model.get_booster().get_score(fmap='', importance_type='gain'),
    'treatment_rate': float(analysis['treatment'].mean()),
}
Path('real_causal_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
