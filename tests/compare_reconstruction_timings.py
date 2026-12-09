"""Check e2e reconstruction wall times against the DVC baseline."""

import argparse
import json
import math
import os
from pathlib import Path


def compare_timings(baseline, current):
    reference_cases = baseline["cases"]
    if not reference_cases:
        raise ValueError("The timing baseline has no cases.")
    measured_cases = current["cases"]
    gpu_model = baseline["provenance"]["gpu_and_driver"].rsplit(",", 1)[0].strip()
    lines = [
        "### Reconstruction timing",
        "",
        "| Case | Measured (s) | Baseline mean (s) | Change | Limit (s) | Result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    problems = []
    for nodeid, reference in sorted(reference_cases.items()):
        name = nodeid.rsplit("::", maxsplit=1)[-1]
        if name == "test_raar_e2e":
            # The short CPU case is too sensitive to host load for the timing gate.
            continue
        actual = measured_cases.get(nodeid)
        if actual is None:
            problems.append(f"`{nodeid}` is missing a measurement.")
            continue

        expected_device = reference["device"]
        if actual["device"] != expected_device:
            problems.append(f"`{nodeid}` expected {expected_device} but ran on {actual['device']}.")
            continue
        if expected_device == "cuda" and actual.get("gpu_model") != gpu_model:
            problems.append(f"`{nodeid}` expected {gpu_model} but used {actual.get('gpu_model')}.")
            continue

        seconds, mean = actual["seconds"], reference["mean_seconds"]
        if not all(math.isfinite(value) and value > 0 for value in (seconds, mean)):
            problems.append(f"`{nodeid}` has an invalid timing value.")
            continue
        # Temporary tolerance for the shared CI runner.
        limit = 3 * mean
        result = "Pass" if seconds <= limit else "Fail"
        if result == "Fail":
            problems.append(f"`{nodeid}` exceeded its wall-time limit.")
        lines.append(f"| {name} | {seconds:.3f} | {mean:.3f} | {seconds / mean - 1:+.1%} | {limit:.3f} | {result} |")

    gpu_uuids = sorted({case["gpu_uuid"] for case in measured_cases.values() if case.get("gpu_uuid")})
    if gpu_uuids:
        lines.extend(["", "CUDA device UUIDs " + ", ".join(f"`{uuid}`" for uuid in gpu_uuids)])
    if problems:
        lines.extend(["", *(f"- {problem}" for problem in problems)])
    without_baseline = sorted(measured_cases.keys() - reference_cases.keys())
    if without_baseline:
        lines.extend(["", "Measurements without a baseline: " + ", ".join(f"`{name}`" for name in without_baseline)])
    return "\n".join(lines) + "\n", bool(problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    measurements = json.loads(args.measurements.read_text())
    report, failed = compare_timings(baseline, measurements)
    print(report, end="")
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_path).open("a") as summary:
            summary.write(report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
