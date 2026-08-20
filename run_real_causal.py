import json
from pathlib import Path

from app.services.causal_service import CausalService

out_dir = Path('data/gold')
out_dir.mkdir(parents=True, exist_ok=True)

result = CausalService().run_pipeline()
summary = {
    'treatment_hcp_count': result['treatment_hcp_count'],
    'control_hcp_count': result['control_hcp_count'],
    'matched_hcp_count': result['matched_hcp_count'],
    'propensity_auc': result['propensity_auc'],
    'brier_score': result['brier_score'],
    'att': result['att'],
    'att_ci': result['att_ci'],
    'matched_pair_count': result['matched_pair_count'],
    'top_attendance_factors': result['top_attendance_factors'],
    'balance_before_after': result['balance_before_after'],
}
out_path = out_dir / 'pipeline_execution_summary.json'
out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
