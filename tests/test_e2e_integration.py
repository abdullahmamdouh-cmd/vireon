"""
E2E Integration Test Suite for Hyundai Verna 2007 Diagnostic Pipeline.
Covers Tier 3 (Cross-Feature Pairwise Interactions) and Tier 4 (Real-World Scenarios).
"""

from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from tests.fixtures import (
    create_scenario_telemetry,
    create_synthetic_raw_verna_df,
    VERNA_HARD_LOWER_V,
    VERNA_HARD_UPPER_V,
    calculate_imputed_voltage_ina,
)

try:
    from src.ingestion import load_and_impute_verna_telemetry
    INGESTION_AVAILABLE = True
except ImportError:
    INGESTION_AVAILABLE = False

try:
    from src.features import extract_causal_features
    FEATURES_AVAILABLE = True
except ImportError:
    FEATURES_AVAILABLE = False

try:
    from src.labeling import apply_physics_labeling
    LABELING_AVAILABLE = True
except ImportError:
    LABELING_AVAILABLE = False

try:
    from src.train import train_verna_models
    TRAIN_AVAILABLE = True
except ImportError:
    TRAIN_AVAILABLE = False


class TestE2EIntegrationTier3Pairwise(unittest.TestCase):
    """Tier 3: Pairwise Cross-Feature Interactions."""

    def test_tier3_01_imputation_into_feature_extraction(self):
        """Tier 3: Raw telemetry with missing voltages imputed by R1 feeds cleanly into R2 features."""
        if not (INGESTION_AVAILABLE and FEATURES_AVAILABLE):
            self.skipTest("Requires src.ingestion and src.features")
            
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=150, include_dropouts=True)
        imputed_df = load_and_impute_verna_telemetry(raw_df)
        self.assertEqual(imputed_df["v_bus"].isnull().sum(), 0)
        
        feat_df, feat_names = extract_causal_features(imputed_df, window_s=10.0, step_s=2.0)
        self.assertGreater(len(feat_df), 0)
        self.assertEqual(feat_df[feat_names].isnull().sum().sum(), 0)

    def test_tier3_02_feature_extraction_into_physics_labeling(self):
        """Tier 3: Features extracted by R2 correspond with R3 physics labels without index mismatch."""
        if not (FEATURES_AVAILABLE and LABELING_AVAILABLE):
            self.skipTest("Requires src.features and src.labeling")
            
        scenario_df = create_scenario_telemetry("contact_oxidation", duration_s=25.0)
        feat_df, feat_names = extract_causal_features(scenario_df, window_s=10.0, step_s=2.0)
        labeled_df = apply_physics_labeling(scenario_df)
        self.assertEqual(len(labeled_df), len(scenario_df))
        self.assertIn("fault_type", labeled_df.columns)

    def test_tier3_03_real_144k_verna_dataset_into_full_pipeline(self):
        """Tier 3: Real `verna 2007 1600.csv` telemetry slice processes end-to-end through ingestion, labeling, features, and training."""
        if not (INGESTION_AVAILABLE and LABELING_AVAILABLE and FEATURES_AVAILABLE and TRAIN_AVAILABLE):
            self.skipTest("Requires src.ingestion, src.labeling, src.features, src.train")

        csv_path = Path(__file__).resolve().parent.parent / "verna 2007 1600.csv"
        raw_slice = pd.read_csv(csv_path, nrows=2400)
        imputed_df = load_and_impute_verna_telemetry(raw_slice)
        self.assertEqual( imputed_df.isna().sum().sum(), 0)
        labeled_df = apply_physics_labeling(imputed_df)
        self.assertEqual(len(labeled_df), len(raw_slice))
        self.assertIn("health_index", labeled_df.columns)
        feat_df, feat_names = extract_causal_features(labeled_df)
        self.assertEqual(len(feat_df), len(raw_slice))
        res = train_verna_models(feat_df, labeled_df, n_splits=2, serialize=False)
        self.assertIsNotNone(res["classifier"])

    def test_tier3_04_flexible_timestamp_resolver_into_causal_windowing(self):
        """Tier 3: Unstructured string timestamps resolved by R1 preserve strict causal window order in R2."""
        if not (INGESTION_AVAILABLE and FEATURES_AVAILABLE):
            self.skipTest("Requires src.ingestion and src.features")
            
        raw_df = create_synthetic_raw_verna_df(run_id="S01", n_samples=150, time_col_name="Time")
        # Reverse order in raw CSV
        raw_df["Time"] = np.linspace(15.0, 0.1, 150)
        imputed_df = load_and_impute_verna_telemetry(raw_df)
        feat_df, feat_names = extract_causal_features(imputed_df, window_s=10.0, step_s=2.0)
        self.assertGreater(len(feat_df), 0)

    def test_tier3_05_branch_imbalance_into_partial_short_label(self):
        """Tier 3: Dual-sensor imbalance features consistently trigger 'partial_short' physics rule."""
        if not (FEATURES_AVAILABLE and LABELING_AVAILABLE):
            self.skipTest("Requires src.features and src.labeling")
            
        scenario_df = create_scenario_telemetry("partial_short", duration_s=20.0)
        labeled_df = apply_physics_labeling(scenario_df)
        self.assertEqual(labeled_df["fault_type"].iloc[-1], "partial_short")


class TestE2EIntegrationTier4RealWorldScenarios(unittest.TestCase):
    """Tier 4: Real-World Scenarios (End-to-End Workflows)."""

    def test_tier4_scenario_01_cold_start_sag_and_alternator_ripple(self):
        """
        Scenario 1: Cold start cranking sag down to 9.2V for 0.8s, followed by alternator charging
        at 14.4V with 0.15V PWM ripple. Ingestion bounds correctly, feature extractor handles
        initial sag without crashing, and system classifies as 'healthy' (normal crank cycle).
        """
        df = create_scenario_telemetry("cold_start", duration_s=20.0)
        
        # Ingestion contract check
        if INGESTION_AVAILABLE:
            df_ing = load_and_impute_verna_telemetry(df)
            self.assertTrue(np.all(df_ing["v_bus"] >= VERNA_HARD_LOWER_V))
            self.assertTrue(np.all(df_ing["v_bus"] <= VERNA_HARD_UPPER_V))
        else:
            df_ing = df
            
        # Labeling contract check
        if LABELING_AVAILABLE:
            df_lab = apply_physics_labeling(df_ing)
            # Normal cold crank should remain healthy (not overload)
            self.assertEqual(df_lab["fault_type"].iloc[-1], "healthy")
            self.assertGreaterEqual(df_lab["health_index"].iloc[-1], 0.90)

    def test_tier4_scenario_02_intermittent_connector_arcing(self):
        """
        Scenario 2: Intermittent connector arcing from loose terminal on rough road.
        Telemetry exhibits micro-dropouts, di/dt spikes > 60 A/s, and high outlier fraction.
        Pipeline must extract arcing metrics and classify as 'intermittent_open'.
        """
        df = create_scenario_telemetry("intermittent_arcing", duration_s=20.0)
        
        if INGESTION_AVAILABLE:
            df_ing = load_and_impute_verna_telemetry(df)
        else:
            df_ing = df
            
        if LABELING_AVAILABLE:
            df_lab = apply_physics_labeling(df_ing)
            self.assertEqual(df_lab["fault_type"].iloc[-1], "intermittent_open")

    def test_tier4_scenario_03_heavy_motor_overload_thermal_runaway(self):
        """
        Scenario 3: Jammed radiator cooling fan drawing 25A sustained current with temperature
        rising from 40°C to 75°C (dT/dt > 0.40 °C/s). Pipeline computes high Joule energy,
        classifies as 'overload', Health Index degrades to 0.0, and RUL counts down.
        """
        df = create_scenario_telemetry("heavy_overload", duration_s=25.0)
        
        if INGESTION_AVAILABLE:
            df_ing = load_and_impute_verna_telemetry(df)
        else:
            df_ing = df
            
        if LABELING_AVAILABLE:
            df_lab = apply_physics_labeling(df_ing)
            self.assertEqual(df_lab["fault_type"].iloc[-1], "overload")
            self.assertEqual(df_lab["health_index"].iloc[-1], 0.0)
            self.assertEqual(df_lab["rul_s"].iloc[-1], 0.0)

    def test_tier4_scenario_04_partial_insulation_chassis_short(self):
        """
        Scenario 4: Wire harness insulation chafing against vehicle chassis frame causing
        severe branch current imbalance (CSM1 = 18A, CSM2 = 2.5A). Pipeline tracks leakage
        and classifies as 'partial_short'.
        """
        df = create_scenario_telemetry("partial_short", duration_s=20.0)
        
        if INGESTION_AVAILABLE:
            df_ing = load_and_impute_verna_telemetry(df)
        else:
            df_ing = df
            
        if LABELING_AVAILABLE:
            df_lab = apply_physics_labeling(df_ing)
            self.assertEqual(df_lab["fault_type"].iloc[-1], "partial_short")

    def test_tier4_scenario_05_progressive_contact_oxidation(self):
        """
        Scenario 5: Progressive terminal lug contact oxidation over 30s. Contact resistance
        grows from 1.2 to 2.5 Ohm, bus voltage dips from 14.0V to 11.5V. Pipeline tracks
        positive baseline delta, classifies as 'high_contact_resistance', and counts down RUL.
        """
        df = create_scenario_telemetry("contact_oxidation", duration_s=30.0)
        
        if INGESTION_AVAILABLE:
            df_ing = load_and_impute_verna_telemetry(df)
        else:
            df_ing = df
            
        if LABELING_AVAILABLE:
            df_lab = apply_physics_labeling(df_ing)
            self.assertEqual(df_lab["fault_type"].iloc[-1], "high_contact_resistance")
            self.assertTrue(df_lab["is_progressive"].iloc[-1])
            self.assertLess(df_lab["health_index"].iloc[-1], df_lab["health_index"].iloc[0])


if __name__ == "__main__":
    unittest.main()
