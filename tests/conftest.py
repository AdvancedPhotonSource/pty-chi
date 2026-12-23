import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pytest

from ptychi.timing.io import get_timestamp_for_timing_files


reconstruction_timings = pytest.StashKey[dict]()


def pytest_addoption(parser):
    parser.addoption(
        "--high-tol", action="store_true", help="Use high tolerance for certain tests."
    )
    parser.addoption("--all", action="store_true", help="Run all tests.")
    parser.addoption("--local-only", action="store_true", help="Just run local-only test cases.")
    parser.addoption(
        "--action",
        default="all",
        help="Select the action to run. Can be: "
             "\"generate\" - just generate outputs and store them; "
             "\"compare\" - just run comparison with reference data; "
             "\"all\" - run everything.",
    )
    parser.addoption(
        "--save-timing", action="store_true", help="Enable function timing and save results."
    )
    parser.addoption(
        "--reconstruction-timing-output",
        type=Path,
        help="Write e2e reconstruction wall times to this JSON file.",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "local: mark test as local-only")
    config.addinivalue_line("markers", "e2e: complete reconstruction regression")
    if config.getoption("--reconstruction-timing-output") is not None:
        if config.getoption("--save-timing"):
            raise pytest.UsageError("Reconstruction wall timing requires function profiling to be disabled.")
        config.stash[reconstruction_timings] = {}
    # Save timestamps for timing file metadata
    timestamp, date_string, time_string = get_timestamp_for_timing_files()
    os.environ["TIMESTAMP"] = timestamp
    os.environ["DATE_STRING"] = date_string
    os.environ["TIME_STRING"] = time_string


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.name.endswith("_e2e.py"):
            item.add_marker(pytest.mark.e2e)
    if config.getoption("--all"):
        return
    skip_local = pytest.mark.skip(reason="need --all option to run")
    skip_non_local = pytest.mark.skip(reason="skipped due to --local-only flag")
    for item in items:
        if "local" in item.keywords and not config.getoption("--local-only"):
            item.add_marker(skip_local)
        elif "local" not in item.keywords and config.getoption("--local-only"):
            item.add_marker(skip_non_local)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    timings = item.config.stash.get(reconstruction_timings, None)
    if timings is None or item.get_closest_marker("e2e") is None:
        return (yield)

    import torch

    from ptychi.api.task import PtychographyTask
    from ptychi.timing import timer_utils

    run = PtychographyTask.run

    def timed_run(task, *args, **kwargs):
        if timer_utils.ENABLE_TIMING:
            pytest.fail("Reconstruction wall timing requires function profiling to be disabled.")
        if item.nodeid in timings:
            pytest.fail("Expected one reconstruction run per timed e2e case.")

        device = torch.get_default_device()
        measurement = {"device": device.type}
        if device.type == "cuda":
            properties = torch.cuda.get_device_properties(device)
            uuid = str(properties.uuid)
            measurement["gpu_model"] = properties.name
            measurement["gpu_uuid"] = f"GPU-{uuid.removeprefix('GPU-')}"
            torch.cuda.synchronize(device)
        start = perf_counter()
        result = run(task, *args, **kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measurement["seconds"] = perf_counter() - start
        timings[item.nodeid] = measurement
        return result

    with patch.object(PtychographyTask, "run", timed_run):
        return (yield)


def pytest_sessionfinish(session, exitstatus):
    output = session.config.getoption("--reconstruction-timing-output")
    if output is not None and exitstatus == pytest.ExitCode.OK:
        output.write_text(json.dumps({"cases": session.config.stash[reconstruction_timings]}, indent=2) + "\n")


@pytest.fixture
def numerical_cpu():
    """Isolate global tensor defaults changed by task construction."""
    import random

    import numpy as np
    import torch

    import ptychi.maths as pmath
    from ptychi.utils import get_default_complex_dtype, set_default_complex_dtype

    device = torch.get_default_device()
    dtype = torch.get_default_dtype()
    complex_dtype = get_default_complex_dtype()

    numpy_state = np.random.get_state()
    python_state = random.getstate()
    nondeterministic = pmath.get_allow_nondeterministic_algorithms()
    fft_precision = pmath.get_use_double_precision_for_fft()
    deterministic = torch.are_deterministic_algorithms_enabled()
    rng_state = torch.random.get_rng_state()
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float64)
    set_default_complex_dtype(torch.complex128)
    try:
        yield
    finally:
        torch.set_default_device(device)
        torch.set_default_dtype(dtype)
        set_default_complex_dtype(complex_dtype)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        pmath.set_allow_nondeterministic_algorithms(nondeterministic)
        pmath.set_use_double_precision_for_fft(fft_precision)
        torch.use_deterministic_algorithms(deterministic)
        torch.random.set_rng_state(rng_state)
