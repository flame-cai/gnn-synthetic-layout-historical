import sys
import unittest
from pathlib import Path


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recognition.line_segmentation.strategy_config import (
    get_benchmark_strategy_name,
    get_proposed_strategy_name,
    get_production_strategy_name,
    get_strategy_role_config,
    normalize_strategy_role_config_payload,
    validate_strategy_role_config_payload_roles,
)
from recognition.line_segmentation.registry import (
    validate_production_role_strategy,
    validate_research_role_strategy,
)
from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS


class StrategyRoleConfigUnitTest(unittest.TestCase):
    def test_checked_in_strategy_role_config_records_research_promotion(self):
        payload = get_strategy_role_config()

        self.assertEqual(payload["benchmark_strategy_name"], "local_polygons_stable_unwrap_v1")
        self.assertIsNone(payload["proposed_strategy_name"])
        self.assertEqual(payload["production_strategy_name"], "local_polygons_stable_unwrap_v3")
        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")
        self.assertEqual(len(payload["research_promotion_history"]), 3)
        self.assertEqual(payload["research_promotion_history"][0]["promoted_strategy_name"], "local_tangent_band_v1")
        self.assertEqual(
            payload["research_promotion_history"][0]["previous_benchmark_strategy_name"],
            "legacy_axis_bound_v1",
        )
        self.assertEqual(payload["research_promotion_history"][1]["promoted_strategy_name"], "local_polygons_v1")
        self.assertEqual(
            payload["research_promotion_history"][1]["previous_benchmark_strategy_name"],
            "local_tangent_band_v1",
        )
        self.assertEqual(
            payload["research_promotion_history"][2]["promoted_strategy_name"],
            "local_polygons_stable_unwrap_v1",
        )
        self.assertEqual(
            payload["research_promotion_history"][2]["previous_benchmark_strategy_name"],
            "local_polygons_v1",
        )
        self.assertEqual(len(payload["production_adoption_history"]), 4)
        self.assertEqual(
            payload["production_adoption_history"][0]["adopted_strategy_name"],
            "local_polygons_v1",
        )
        self.assertEqual(
            payload["production_adoption_history"][0]["previous_production_strategy_name"],
            "legacy_axis_bound_v1",
        )
        self.assertEqual(
            payload["production_adoption_history"][1]["adopted_strategy_name"],
            "local_polygons_stable_unwrap_v1",
        )
        self.assertEqual(
            payload["production_adoption_history"][1]["previous_production_strategy_name"],
            "local_polygons_v1",
        )
        self.assertEqual(
            payload["production_adoption_history"][2]["adopted_strategy_name"],
            "local_polygons_stable_unwrap_v2",
        )
        self.assertEqual(
            payload["production_adoption_history"][2]["previous_production_strategy_name"],
            "local_polygons_stable_unwrap_v1",
        )
        self.assertEqual(
            payload["production_adoption_history"][3]["adopted_strategy_name"],
            "local_polygons_stable_unwrap_v3",
        )
        self.assertEqual(
            payload["production_adoption_history"][3]["previous_production_strategy_name"],
            "local_polygons_stable_unwrap_v2",
        )

    def test_strategy_role_config_allows_research_and_production_to_diverge(self):
        research_promoted_payload = normalize_strategy_role_config_payload(
            {
                "benchmark_strategy_name": "local_tangent_band_v1",
                "proposed_strategy_name": None,
                "production_strategy_name": "legacy_axis_bound_v1",
                "research_promotion_history": [{"promoted_strategy_name": "local_tangent_band_v1"}],
                "production_adoption_history": [],
            }
        )
        production_adopted_payload = normalize_strategy_role_config_payload(
            {
                "benchmark_strategy_name": "legacy_axis_bound_v1",
                "proposed_strategy_name": "local_tangent_band_v1",
                "production_strategy_name": "local_tangent_band_v1",
                "research_promotion_history": [],
                "production_adoption_history": [{"adopted_strategy_name": "local_tangent_band_v1"}],
            }
        )

        self.assertEqual(research_promoted_payload["benchmark_strategy_name"], "local_tangent_band_v1")
        self.assertEqual(research_promoted_payload["production_strategy_name"], "legacy_axis_bound_v1")
        self.assertEqual(production_adopted_payload["benchmark_strategy_name"], "legacy_axis_bound_v1")
        self.assertEqual(production_adopted_payload["production_strategy_name"], "local_tangent_band_v1")

    def test_legacy_promotion_history_key_normalizes_to_research_history(self):
        payload = normalize_strategy_role_config_payload(
            {
                "benchmark_strategy_name": "legacy_axis_bound_v1",
                "proposed_strategy_name": "local_tangent_band_v1",
                "promotion_history": [{"promoted_strategy_name": "legacy_axis_bound_v1"}],
            }
        )

        self.assertEqual(payload["production_strategy_name"], "legacy_axis_bound_v1")
        self.assertEqual(payload["research_promotion_history"], [{"promoted_strategy_name": "legacy_axis_bound_v1"}])
        self.assertEqual(payload["production_adoption_history"], [])

    def test_current_research_and_production_roles_are_independent_implementations(self):
        validate_strategy_role_config_payload_roles(get_strategy_role_config())
        validate_research_role_strategy(get_benchmark_strategy_name(), role_label="Research benchmark")
        proposed_strategy = get_proposed_strategy_name()
        if proposed_strategy is not None:
            validate_research_role_strategy(proposed_strategy, role_label="Research proposed")
        validate_production_role_strategy(get_production_strategy_name(), role_label="Production app")
        self.assertIn(get_production_strategy_name(), PRODUCTION_STRATEGY_RUNTIME_CONFIGS)

    def test_delegate_strategies_are_not_allowed_in_research_roles(self):
        with self.assertRaisesRegex(ValueError, "must not delegate"):
            validate_research_role_strategy(
                "local_polygons_hstraight_smooth_unwrap_v1",
                role_label="Research proposed",
            )

    def test_role_config_validator_blocks_delegate_research_or_production_pins(self):
        with self.assertRaisesRegex(ValueError, "Research proposed strategy"):
            validate_strategy_role_config_payload_roles(
                {
                    "benchmark_strategy_name": "legacy_axis_bound_v1",
                    "proposed_strategy_name": "local_polygons_hstraight_smooth_unwrap_v1",
                    "production_strategy_name": "local_polygons_v1",
                }
            )

        with self.assertRaisesRegex(ValueError, "Production app strategy"):
            validate_strategy_role_config_payload_roles(
                {
                    "benchmark_strategy_name": "legacy_axis_bound_v1",
                    "proposed_strategy_name": "local_polygons_v1",
                    "production_strategy_name": "local_tangent_band_v1",
                }
            )

if __name__ == "__main__":
    unittest.main()
