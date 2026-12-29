ACCEPTANCE_CRITERIA = {
    "precision": {
        "minimum": 0.20
    },
    "recall": {
        "minimum": 0.40
    },
    "roc_auc": {
        "minimum": 0.75
    },
    "event_recall": {
        "minimum": 0.50
    },
    "mean_lead_time": {
        "minimum": 3
    },
    "false_alerts_per_1000": {
        "maximum": 10
    }
}


def evaluate_acceptance(metrics):

    checks = {}

    for metric, rule in ACCEPTANCE_CRITERIA.items():

        actual = metrics.get(metric)

        if "minimum" in rule:

            target = rule["minimum"]

            passed = (
                actual is not None
                and actual >= target
            )

            operator = ">="

        else:

            target = rule["maximum"]

            passed = (
                actual is not None
                and actual <= target
            )

            operator = "<="

        checks[metric] = {
            "actual": actual,
            "target": target,
            "operator": operator,
            "passed": bool(passed)
        }

    passed_count = sum(
        check["passed"]
        for check in checks.values()
    )

    accepted = (
        passed_count == len(checks)
    )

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
        "checks": checks
    }
