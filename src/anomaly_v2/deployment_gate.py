import math


def evaluate_deployment(macro, micro, latency):

    specifications = [

        ("macro_precision", macro["precision"], ">=", 0.60),

        ("macro_recall", macro["recall"], ">=", 0.70),

        ("macro_f1", macro["f1_score"], ">=", 0.65),

        ("macro_roc_auc", macro["roc_auc"], ">=", 0.85),

        ("macro_event_recall", macro["event_recall"], ">=", 0.80),

        ("macro_fpr", macro["false_positive_rate"], "<=", 0.02),

        ("micro_recall", micro["recall"], ">=", 0.70),

        ("micro_event_recall", micro["event_recall"], ">=", 0.80),

        ("micro_fpr", micro["false_positive_rate"], "<=", 0.02),

        ("p95_latency_ms", latency["p95_ms"], "<=", 100.0)
    ]

    checks = {}

    for name, actual, operator, target in specifications:

        valid = (

            actual is not None

            and math.isfinite(actual)
        )

        passed = valid and (

            actual >= target

            if operator == ">="

            else actual <= target
        )

        checks[name] = {

            "actual": actual,

            "operator": operator,

            "target": target,

            "passed": bool(passed)
        }

    passed_count = sum(

        check["passed"]

        for check in checks.values()
    )

    accepted = passed_count == len(checks)

    return {

        "criteria_passed": passed_count,

        "criteria_total": len(checks),

        "benchmark_accepted": accepted,

        "recommendation": (

            "eligible_for_further_operational_validation"

            if accepted

            else "experimental_only"
        ),

        "deployment_approved": False,

        "automatic_remediation_allowed": False,

        "checks": checks
    }
