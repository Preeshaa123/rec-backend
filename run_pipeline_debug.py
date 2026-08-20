from app.services.causal_service import CausalService

result = CausalService().run_pipeline()
print('TREATMENT_HCP_COUNT', result['treatment_hcp_count'])
print('CONTROL_HCP_COUNT', result['control_hcp_count'])
print('MATCHED_HCP_COUNT', result['matched_hcp_count'])
print('PROPENSITY_AUC', result['propensity_auc'])
print('BRIER_SCORE', result['brier_score'])
print('ATT', result['att'])
print('ATT_CI', result['att_ci'])
print('MATCHED_PAIR_COUNT', result['matched_pair_count'])
print('TOP_FACTORS', result['top_attendance_factors'])
