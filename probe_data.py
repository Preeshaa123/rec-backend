import json
from pathlib import Path

import pandas as pd

base = Path('data/bronze')
summary = {}
for name in ['hcp_master.csv','events.csv','event_attendance.csv','event_invitations.csv','hcp_rx_monthly.csv','marketing_activity.csv','market_factors.csv','identity_crosswalk.csv','ground_truth.csv']:
    df = pd.read_csv(base / name)
    rec = {
        'rows': int(len(df)),
        'columns': list(df.columns),
        'head': df.head(3).to_dict(orient='records'),
    }
    if 'status' in df.columns:
        rec['status_counts'] = df['status'].value_counts(dropna=False).to_dict()
    if 'verified_attended' in df.columns:
        rec['verified_attended_counts'] = df['verified_attended'].value_counts(dropna=False).to_dict()
    if 'active_flag' in df.columns:
        rec['active_flag_counts'] = df['active_flag'].value_counts(dropna=False).to_dict()
    if 'month' in df.columns:
        rec['month_min'] = str(df['month'].min())
        rec['month_max'] = str(df['month'].max())
    summary[name] = rec

Path('probe_data_output.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('WROTE', 'probe_data_output.json')
