#!/usr/bin/env python3
"""
Standalone E2E Test Suite Runner for Hyundai Verna 2007 Diagnostic Pipeline.

Features:
- Executes across Tiers 1-4 with tier-by-tier reporting.
- Supports module filtering (--module) and tier filtering (--tier).
- Includes harness verification mode (--check-harness).
- Handles Windows UTF-8 stdout safely.
- Exits with clean status code (0 for success/pending, 1 for assertion failures).

Usage:
    python tests/run_e2e_suite.py
    python tests/run_e2e_suite.py --tier 1
    python tests/run_e2e_suite.py --module ingestion
    python tests/run_e2e_suite.py --check-harness
"""

import sys
import os
import time
import unittest
import argparse
from typing import List, Dict, Any

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Windows console encoding safeguard
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class TierAwareTestResult(unittest.TestResult):
    """Custom TestResult collecting detailed tier metrics and clean skip descriptions."""

    def __init__(self, stream=None, descriptions=None, verbosity=1):
        super().__init__(stream, descriptions, verbosity)
        self.successes: List[unittest.TestCase] = []
        self.verbosity = verbosity

    def addSuccess(self, test):
        super().addSuccess(test)
        self.successes.append(test)
        if self.verbosity >= 2:
            sys.stdout.write(f"  [PASS] {test._testMethodName} ({test.__class__.__name__})\n")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        if self.verbosity >= 1:
            sys.stdout.write(f"  [FAIL] {test._testMethodName} ({test.__class__.__name__})\n")

    def addError(self, test, err):
        super().addError(test, err)
        if self.verbosity >= 1:
            sys.stdout.write(f"  [ERROR] {test._testMethodName} ({test.__class__.__name__})\n")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        if self.verbosity >= 2:
            sys.stdout.write(f"  [SKIP] {test._testMethodName} - {reason}\n")


def build_suite_for_filter(tier_filter: str = "all", module_filter: str = "all") -> unittest.TestSuite:
    """Build test suite filtered by tier and module."""
    from tests.test_e2e_ingestion import TestE2EIngestionTier1HappyPath, TestE2EIngestionTier2BoundaryCases
    from tests.test_e2e_features import TestE2EFeaturesTier1HappyPath, TestE2EFeaturesTier2BoundaryCases
    from tests.test_e2e_labeling import TestE2ELabelingTier1HappyPath, TestE2ELabelingTier2BoundaryCases
    from tests.test_e2e_integration import TestE2EIntegrationTier3Pairwise, TestE2EIntegrationTier4RealWorldScenarios
    from tests.test_train_unit import (
        TestTrainFunctionContract,
        TestAntiLeakageGuarantees,
        TestModelArchitecturesAndHyperparameters,
        TestMetricCalculations,
        TestRULRegressorBehavior,
        TestSerializationAndExecutionSpeed,
    )

    suite_map = {
        "ingestion": {
            "1": [TestE2EIngestionTier1HappyPath],
            "2": [TestE2EIngestionTier2BoundaryCases],
        },
        "features": {
            "1": [TestE2EFeaturesTier1HappyPath],
            "2": [TestE2EFeaturesTier2BoundaryCases],
        },
        "labeling": {
            "1": [TestE2ELabelingTier1HappyPath],
            "2": [TestE2ELabelingTier2BoundaryCases],
        },
        "train": {
            "1": [
                TestTrainFunctionContract,
                TestAntiLeakageGuarantees,
                TestModelArchitecturesAndHyperparameters,
                TestMetricCalculations,
            ],
            "2": [
                TestRULRegressorBehavior,
                TestSerializationAndExecutionSpeed,
            ],
        },
        "integration": {
            "3": [TestE2EIntegrationTier3Pairwise],
            "4": [TestE2EIntegrationTier4RealWorldScenarios],
        },
    }

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    selected_modules = [module_filter] if module_filter != "all" else list(suite_map.keys())

    for mod in selected_modules:
        if mod not in suite_map:
            continue
        tiers_for_mod = suite_map[mod]
        for t_key, test_classes in tiers_for_mod.items():
            if tier_filter != "all" and tier_filter != t_key:
                continue
            for tc in test_classes:
                suite.addTests(loader.loadTestsFromTestCase(tc))

    return suite


def verify_test_harness_integrity() -> bool:
    """Self-check asserting all test suites compile, import fixtures, and define expected test count."""
    print("\n--- Running Test Harness Self-Verification ---")
    all_suite = build_suite_for_filter("all", "all")
    test_count = all_suite.countTestCases()
    print(f"Total discovered test cases across Tiers 1-4: {test_count}")
    assert test_count >= 150, f"Expected at least 150 tests in suite, found {test_count}"
    
    # Test fixture math verification
    from tests.fixtures import (
        calculate_imputed_voltage_ina,
        calculate_imputed_voltage_ohms,
        adc_to_csm_current,
        create_scenario_telemetry,
    )
    v_imp = calculate_imputed_voltage_ina(power_w=6.13, ina_i_ma=461.87)
    assert 13.0 <= v_imp <= 13.5, f"Unexpected fixture voltage {v_imp}"
    
    # Check scenario generations
    for sc in ["cold_start", "intermittent_arcing", "heavy_overload", "partial_short", "contact_oxidation"]:
        df = create_scenario_telemetry(sc, duration_s=5.0)
        assert len(df) == 50, f"Scenario {sc} length mismatch"
        assert "v_bus" in df.columns
        
    print("Test Harness Self-Verification: PASS (Harness integrity verified)")
    return True


def run_e2e_suite(tier: str = "all", module: str = "all", verbose: int = 1) -> int:
    """Execute test suite and print structured diagnostic report."""
    print("=" * 80)
    print("  HYUNDAI VERNA 2007 (12V) E2E DIAGNOSTIC PIPELINE TEST RUNNER")
    print("=" * 80)
    print(f"  Python Version : {sys.version.split()[0]}")
    print(f"  Project Root   : {PROJECT_ROOT}")
    print(f"  Target Filter  : Tier='{tier}', Module='{module}'")
    print(f"  Timestamp      : {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    print("=" * 80)

    # Check module availability
    module_status = {}
    for mod_name, import_target in [
        ("src.ingestion", "src.ingestion"),
        ("src.features", "src.features"),
        ("src.labeling", "src.labeling"),
        ("src.train", "src.train"),
    ]:
        try:
            __import__(import_target)
            module_status[mod_name] = "AVAILABLE"
        except ImportError:
            module_status[mod_name] = "PENDING IMPLEMENTATION"

    print("\n[MODULE STATUS]")
    for mod_name, status in module_status.items():
        symbol = "[+]" if status == "AVAILABLE" else "[-]"
        print(f"  {symbol} {mod_name:<20}: {status}")

    suite = build_suite_for_filter(tier, module)
    total_tests = suite.countTestCases()
    print(f"\n[EXECUTION] Running {total_tests} tests...")

    start_time = time.time()
    result = TierAwareTestResult(verbosity=verbose)
    suite.run(result)
    duration = time.time() - start_time

    passed = len(result.successes)
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)

    print("\n" + "=" * 80)
    print("  E2E TEST SUITE EXECUTION SUMMARY")
    print("=" * 80)
    print(f"  Total Tests Executed : {total_tests}")
    print(f"  Passed Tests         : {passed}")
    print(f"  Skipped (Pending M#) : {skipped}")
    print(f"  Failed Tests         : {failed}")
    print(f"  Execution Errors     : {errors}")
    print(f"  Total Duration       : {duration:.2f} seconds")
    print("=" * 80)

    if failed > 0 or errors > 0:
        print("\n[FAILURES & ERRORS]")
        for test, traceback_str in result.failures:
            print(f"\n--- Failure: {test} ---\n{traceback_str}")
        for test, traceback_str in result.errors:
            print(f"\n--- Error: {test} ---\n{traceback_str}")
        print("\nOVERALL VERDICT: FAILED (Defects detected)")
        return 1
    else:
        if total_tests > 0 and passed == total_tests:
            print("\nOVERALL VERDICT: ALL TESTS PASSED (100% Green)")
        elif skipped > 0 and (passed + skipped == total_tests):
            print("\nOVERALL VERDICT: PASS WITH PENDING MILESTONES (Harness Ready)")
        else:
            print("\nOVERALL VERDICT: PASS")
        return 0


def main():
    parser = argparse.ArgumentParser(description="Hyundai Verna 2007 E2E Test Suite Runner")
    parser.add_argument("--tier", choices=["1", "2", "3", "4", "all"], default="all", help="Test tier to run")
    parser.add_argument(
        "--module",
        choices=["ingestion", "features", "labeling", "train", "integration", "all"],
        default="all",
        help="Pipeline module to test",
    )
    parser.add_argument("--check-harness", action="store_true", help="Run harness self-verification")
    parser.add_argument("-v", "--verbose", action="count", default=1, help="Verbosity level (-v or -vv)")

    args = parser.parse_args()

    if args.check_harness:
        verify_test_harness_integrity()

    exit_code = run_e2e_suite(tier=args.tier, module=args.module, verbose=args.verbose)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
