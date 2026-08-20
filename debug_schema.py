import pandas as pd
from pathlib import Path

base = Path('data/bronze')
for name in ['hcp_master.csv','events.csv','event_attendance.csv','event_invitations.csv','hcp_rx_monthly.csv','marketing_activity.csv','market_factors.csv','identity_crosswalk.csv','ground_truth.csv']:
    df = pd.read_csv(base / name)
    print(f'FILE={name}')
    print('rows=', len(df))
    print('cols=', list(df.columns))
    if 'status' in df.columns:
        print('status_counts=', df['status'].value_counts(dropna=False).to_dict())
    if 'verified_attended' in df.columns:
        print('verified_attended_counts=', df['verified_attended'].value_counts(dropna=False).to_dict())
    if 'active_flag' in df.columns:
        print('active_flag_counts=', df['active_flag'].value_counts(dropna=False).to_dict())
    if 'month' in df.columns:
        print('month_min=', df['month'].min(), 'month_max=', df['month'].max())
    print('head=', df.head(3).to_dict(orient='records'))
    print('---')
