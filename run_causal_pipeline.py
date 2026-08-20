from app.services.causal_service import CausalService, get_gold_dir

service = CausalService()
report = service.run_pipeline()
report_path = get_gold_dir() / 'causal_effect_report.json'
print(f'REPORT_PATH={report_path}')
print(f'REPORT_EXISTS={report_path.exists()}')
print(f'ATT={report["att"]}')
print(f'TREATED={report["treatment_hcp_count"]}')
print(f'CONTROL={report["control_hcp_count"]}')
print(f'MATCHED={report["matched_hcp_count"]}')
