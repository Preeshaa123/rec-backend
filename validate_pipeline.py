from app.services.causal_service import CausalService

result = CausalService().run_pipeline()
print('TREATMENT_HCP_COUNT', result['treatment_hcp_count'])
print('CONTROL_HCP_COUNT', result['control_hcp_count'])
print('MATCHED_HCP_COUNT', result['matched_hcp_count'])
print('MATCHED_PAIR_COUNT', result['matched_pair_count'])
print('PROPENSITY_AUC', round(result['propensity_auc'], 6))
print('BRIER_SCORE', round(result['brier_score'], 6))
print('ATT', round(result['att'], 6))
print('ATT_CI', [round(x, 6) for x in result['att_ci']])
print('TOP_FACTORS', {k: round(float(v), 6) for k, v in list(result['top_attendance_factors'].items())[:5]})
