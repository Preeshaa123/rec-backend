import json
import os
import unittest
from pathlib import Path

from app.services.causal_service import CausalService, get_project_root


class CausalPipelineReportTest(unittest.TestCase):
    def test_report_written_under_project_data_gold(self):
        service = CausalService()
        result = service.run_pipeline()
        report_path = get_project_root() / "data" / "gold" / "causal_effect_report.json"
        self.assertTrue(report_path.exists(), f"Missing report: {report_path}")
        self.assertGreater(report_path.stat().st_size, 0)
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("att", payload)
        self.assertIn("treatment_hcp_count", payload)
        self.assertIn("matched_hcp_count", payload)
        self.assertGreater(result["matched_pair_count"], 0)


if __name__ == "__main__":
    unittest.main()
