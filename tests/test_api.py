import csv
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services.causal_service import get_gold_dir
from app.services.artifact_service import ArtifactService


class CausalApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.gold_dir = get_gold_dir()
        with (cls.gold_dir / "propensity_scores.csv").open(newline="", encoding="utf-8") as handle:
            cls.known_hcp_id = next(csv.DictReader(handle))["hcp_id"]

    def test_health(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_summary_uses_real_report(self):
        response = self.client.get("/api/v1/ml/summary")
        self.assertEqual(response.status_code, 200)
        expected = json.loads((self.gold_dir / "causal_effect_report.json").read_text(encoding="utf-8"))
        self.assertEqual(response.json()["treatment_hcp_count"], expected["treatment_hcp_count"])
        self.assertEqual(response.json()["att"], expected["att"])

    def test_real_artifact_endpoints(self):
        for path in [
            "/api/v1/ml/causal-effect",
            "/api/v1/ml/top-factors",
            "/api/v1/ml/heterogeneous-effects?limit=2",
            "/api/v1/ml/balance",
            f"/api/v1/ml/hcp/{self.known_hcp_id}",
        ]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_unknown_hcp_is_404(self):
        response = self.client.get("/api/v1/ml/hcp/UNKNOWN-HCP")
        self.assertEqual(response.status_code, 404)

    def test_missing_artifact_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ArtifactService(Path(directory))
            with self.assertRaises(FileNotFoundError):
                missing.report()


if __name__ == "__main__":
    unittest.main()
