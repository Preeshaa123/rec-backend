import traceback
from app.services.causal_service import CausalService

try:
    result = CausalService().run_pipeline()
    print('SUCCESS')
    print(result.get('matched_hcp_count'))
    print(result.get('propensity_auc'))
    print(result.get('att'))
except Exception:
    with open('debug_pipeline_exception.txt', 'w', encoding='utf-8') as fh:
        traceback.print_exc(file=fh)
    raise
