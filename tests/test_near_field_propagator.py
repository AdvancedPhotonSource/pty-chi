"""Unit tests for the near-field propagator choice and the wave-grid helper.

The geometry is a scaled copy of the issue #120 example: N p^2 / (lambda z) = 1.25 with
binning factor 2, where the deprecated automatic selection picks the propagator that the
pixel size does not assume.
"""
import logging

import numpy as np
import pytest

import ptychi.api as api
from ptychi.api.task import PtychographyTask
from ptychi.forward_models import format_sampling_numbers
from ptychi.propagate import (
    AngularSpectrumPropagator,
    FresnelTransformPropagator,
    WavefieldPropagatorParameters,
)
from ptychi.utils import get_suggested_wave_grid_size

pytestmark = pytest.mark.usefixtures("numerical_cpu")

UM = 1e-6
N = 16
PITCH_M = 1 * UM
WAVELENGTH_M = 1e-9
FACTOR = 2
DISTANCE_M = N * PITCH_M**2 / (1.25 * WAVELENGTH_M)
# On a FACTOR * N grid: the Fresnel transform needs the pixel size lambda z / (N p) and
# the angular spectrum p / FACTOR to simulate the detector pitch p / FACTOR.
FRESNEL_PIXEL_M = WAVELENGTH_M * DISTANCE_M / (N * PITCH_M)
ANGULAR_SPECTRUM_PIXEL_M = PITCH_M / FACTOR
PROPAGATORS = api.NearFieldPropagators


def make_task(pixel_size_m, wave_size, propagator=PROPAGATORS.UNSELECTED,
              distance_m=DISTANCE_M, options_class=api.LSQMLOptions):
    options = options_class()
    options.reconstructor_options.default_device = api.Devices.CPU
    options.reconstructor_options.default_dtype = api.Dtypes.FLOAT64
    forward_model_options = options.reconstructor_options.forward_model_options
    forward_model_options.simulated_intensity_binning_factor = FACTOR
    forward_model_options.near_field_propagator = propagator
    forward_model_options.pad_for_shift = 1
    options.data_options.fft_shift = False
    options.data_options.wavelength_m = WAVELENGTH_M
    options.data_options.free_space_propagation_distance_m = distance_m
    options.object_options.pixel_size_m = pixel_size_m
    height, width = (wave_size, wave_size) if np.ndim(wave_size) == 0 else wave_size
    return PtychographyTask(
        options,
        diffraction_data=np.ones((2, N, N)),
        object_data=np.ones((1, height + 8, width + 8), dtype=complex),
        probe_data=np.ones((1, 1, height, width), dtype=complex),
        probe_position_x_px=np.array([-1.0, 1.0]),
        probe_position_y_px=np.array([-1.0, 1.0]),
    )


@pytest.mark.parametrize(
    "options_class", [api.LSQMLOptions, api.BHOptions, api.AutodiffPtychographyOptions]
)
@pytest.mark.parametrize(
    "pixel_size_m,propagator,automatic,selected",
    [
        (FRESNEL_PIXEL_M, PROPAGATORS.FRESNEL_TRANSFORM,
         AngularSpectrumPropagator, FresnelTransformPropagator),
        (ANGULAR_SPECTRUM_PIXEL_M, PROPAGATORS.ANGULAR_SPECTRUM,
         FresnelTransformPropagator, AngularSpectrumPropagator),
    ],
    ids=["fresnel_pixel_size", "angular_spectrum_pixel_size"],
)
def test_explicit_choice_overrides_the_automatic_selection(
    options_class, pixel_size_m, propagator, automatic, selected
):
    def propagator_of(choice):
        task = make_task(pixel_size_m, FACTOR * N, choice, options_class=options_class)
        return type(task.reconstructor.forward_model.free_space_propagator)

    assert propagator_of(PROPAGATORS.UNSELECTED) is automatic
    assert propagator_of(propagator) is selected


def test_unselected_warns_once_with_the_selection_and_implied_pitch(caplog):
    with caplog.at_level(logging.WARNING, logger="ptychi.forward_models"):
        task = make_task(FRESNEL_PIXEL_M, FACTOR * N)
    warnings = [r.getMessage() for r in caplog.records if "is UNSELECTED" in r.getMessage()]
    assert len(warnings) == 1
    # The automatic selection picks angular spectrum, whose implied pitch is FACTOR * dx.
    assert "ANGULAR_SPECTRUM, which implies a detector pitch of 1.6e-06 m" in warnings[0]
    assert "FRESNEL_TRANSFORM if it is" in warnings[0]

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ptychi.forward_models"):
        task.reconstructor.forward_model.build_free_space_propagator()
    assert not caplog.records


def test_explicit_choice_logs_the_pitch_and_warns_when_undersampled(caplog):
    with caplog.at_level(logging.DEBUG, logger="ptychi.forward_models"):
        make_task(FRESNEL_PIXEL_M, FACTOR * N, PROPAGATORS.FRESNEL_TRANSFORM)
    assert "is UNSELECTED" not in caplog.text
    assert "FRESNEL_TRANSFORM on a 32 x 32 wave grid" in caplog.text
    assert "implies a detector pitch of 1e-06 m" in caplog.text
    # S = 32 * (0.5 um)**2 / (lambda z) = 1.25 / FACTOR.
    assert (
        "The FRESNEL_TRANSFORM sampling number S = N * q**2 / (wavelength * abs(distance)), "
        "with the simulated detector pitch q = 5e-07 m, is below 1 on the 32 x 32 wave grid: "
        "0.625 along both axes."
    ) in caplog.text
    assert (
        "Along an axis where S is below 1, the Fresnel input quadratic phase is undersampled "
        "farther than N * q / 2 from the center, and light can wrap around to the opposite "
        "side of the simulated detector, depending on where the illumination lies and how "
        "far it spreads."
    ) in caplog.text

    # get_suggested_wave_grid_size gives 52 here; angular spectrum is sampled on it.
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="ptychi.forward_models"):
        make_task(ANGULAR_SPECTRUM_PIXEL_M, 52, PROPAGATORS.ANGULAR_SPECTRUM)
    assert "implies a detector pitch of 1e-06 m" in caplog.text
    assert "simulated detector pitch q = 5e-07 m, is 1.016 along both axes." in caplog.text
    assert "undersampled" not in caplog.text


def test_undersampling_warning_names_the_axis_and_the_undersampled_part(caplog):
    """At the angular-spectrum pixel size, a 32 x 52 grid is undersampled along y only."""
    with caplog.at_level(logging.WARNING, logger="ptychi.forward_models"):
        make_task(ANGULAR_SPECTRUM_PIXEL_M, (32, 52), PROPAGATORS.ANGULAR_SPECTRUM)
    # S = N * (0.5 um)**2 / (lambda z) is 0.625 along y and 1.016 along x.
    assert (
        "The ANGULAR_SPECTRUM sampling number S = N * q**2 / (wavelength * abs(distance)), "
        "with the simulated detector pitch q = 5e-07 m, is below 1 on the 32 x 52 wave grid: "
        "0.625 along y. Along an axis where S is below 1, the angular-spectrum transfer "
        "function is undersampled above the spatial frequency S / (2 * q), and light can "
        "wrap around"
    ) in caplog.text


@pytest.mark.parametrize(
    "numbers,text",
    [
        ({"y": 0.625, "x": 0.625}, "0.625 along both axes"),
        ({"y": 0.625, "x": 1.015625}, "0.625 along y and 1.016 along x"),
        ({"x": 0.5}, "0.5 along x"),
        # Below 1 beyond the sampling tolerance, though 1 to four significant digits.
        ({"y": 0.99999}, "0.99999 along y"),
        ({"y": 0.9999989, "x": 0.9999989}, "0.999999 along both axes"),
        # At or above 1, four significant digits.
        ({"y": 1.0000004}, "1 along y"),
    ],
)
def test_sampling_numbers_below_1_print_below_1(numbers, text):
    assert format_sampling_numbers(numbers) == text


def test_far_field_rejects_an_explicit_choice():
    with pytest.raises(ValueError, match="finite"):
        make_task(1e-8, FACTOR * N, PROPAGATORS.ANGULAR_SPECTRUM, distance_m=np.inf)

    model = make_task(1e-8, FACTOR * N, distance_m=np.inf).reconstructor.forward_model
    model.near_field_propagator = PROPAGATORS.FRESNEL_TRANSFORM
    with pytest.raises(ValueError, match="finite"):
        model.build_free_space_propagator()


@pytest.mark.parametrize(
    "detector_shape,pitch_m,distance_m,factor,expected",
    [
        # Issue #120: 1,000 pixels of 1 um at 1 nm and 0.8 m, binning factor 2.
        ((1000, 1000), 1e-6, 0.8, 2, (3200, 3200)),
        # A float32 pitch, and a negative distance, land on the same grid.
        ((1000, 1000), float(np.float32(1e-6)), -0.8, 2, (3200, 3200)),
        # The detector sets the size where it needs more pixels than the bound.
        ((1000, 800), (1e-6, 2e-6), 0.8, 2, (3200, 1600)),
        ((1000, 1000), 1e-6, 0.1, 2, (2000, 2000)),
        # A multiple of the binning factor.
        ((1000, 1000), 1e-6, 0.8, 3, (7200, 7200)),
        ((N, N), PITCH_M, DISTANCE_M, FACTOR, (52, 52)),
    ],
)
def test_suggested_wave_grid_samples_both_propagators(
    detector_shape, pitch_m, distance_m, factor, expected
):
    shape = get_suggested_wave_grid_size(
        detector_shape, pitch_m, WAVELENGTH_M, distance_m, binning_factor=np.int64(factor)
    )
    assert shape == expected

    pitch_y, pitch_x = np.broadcast_to(pitch_m, 2) / factor
    product_m2 = WAVELENGTH_M * abs(distance_m)
    angular_spectrum = WavefieldPropagatorParameters.create_simple(
        WAVELENGTH_M, shape[1], shape[0], pitch_x, pitch_y, distance_m
    )
    fresnel = WavefieldPropagatorParameters.create_simple(
        WAVELENGTH_M, shape[1], shape[0],
        product_m2 / (shape[1] * pitch_x), product_m2 / (shape[0] * pitch_y), distance_m,
    )
    assert AngularSpectrumPropagator.get_undersampled_axes(angular_spectrum) == {}
    assert FresnelTransformPropagator.get_undersampled_axes(fresnel) == {}
    # Both give the simulated detector pitch p / factor.
    assert FresnelTransformPropagator.get_output_pixel_size_m(fresnel) == pytest.approx(
        (pitch_y, pitch_x)
    )
    assert all(size % factor == 0 for size in shape)


@pytest.mark.parametrize(
    "overrides",
    [
        {"binning_factor": 0},
        {"detector_shape": (0, 10)},
        {"detector_pitch_m": 0.0},
        {"detector_pitch_m": (1e-6, np.inf)},
        {"wavelength_m": -1e-9},
        {"propagation_distance_m": 0.0},
        {"propagation_distance_m": np.inf},
    ],
)
def test_suggested_wave_grid_rejects_invalid_input(overrides):
    kwargs = {
        "detector_shape": (1000, 1000), "detector_pitch_m": 1e-6, "wavelength_m": 1e-9,
        "propagation_distance_m": 0.8, "binning_factor": 2,
    }
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        get_suggested_wave_grid_size(**kwargs)


def test_suggested_wave_grid_requires_integer_sizes():
    with pytest.raises(TypeError):
        get_suggested_wave_grid_size((1000, 1000), 1e-6, 1e-9, 0.8, binning_factor=1.5)
    with pytest.raises(TypeError):
        get_suggested_wave_grid_size((1000.0, 1000), 1e-6, 1e-9, 0.8)
