import logging
import re

import pytest
import torch
from pydantic import ValidationError

import ptychi.api as api
import ptychi.image_proc as image_proc
from ptychi.api.task import PtychographyTask
import ptychi.workflows.progressive_resolution as progressive_resolution_module
from ptychi.propagate import FourierPropagator
from ptychi.workflows import ProgressiveResolutionWorkflow


def _task_options():
    options = api.EPIEOptions()
    options.data_options.fft_shift = False
    options.reconstructor_options.default_device = api.Devices.CPU
    options.object_options.pixel_size_m = 2.5
    return options


def _workflow_data():
    return {
        "diffraction_data": torch.arange(
            2 * 9 * 11, dtype=torch.float32, device="cpu"
        ).reshape(2, 9, 11),
        "object_data": torch.ones((1, 17, 19), dtype=torch.complex64, device="cpu"),
        "probe_data": torch.ones((1, 1, 9, 11), dtype=torch.complex64, device="cpu"),
        "probe_position_x_px": torch.tensor([-4.0, 4.0], device="cpu"),
        "probe_position_y_px": torch.tensor([-2.0, 2.0], device="cpu"),
        "opr_mode_weights_data": torch.ones((2, 1), device="cpu"),
        "valid_pixel_mask": torch.ones((9, 11), dtype=torch.bool, device="cpu"),
    }


class _MovableParameter:
    def __init__(self):
        self.devices = []
        self.preconditioner = None
        self.update_buffer = None
        self.optimizer = None

    def to(self, device):
        self.devices.append(torch.device(device))
        return self


class _ParameterGroup:
    def __init__(self):
        self.parameters = [_MovableParameter() for _ in range(4)]

    def get_all_reconstruct_parameters(self):
        return self.parameters


class _Buffers:
    def get_all_names(self):
        return []


class _Reconstructor:
    def __init__(self):
        self.parameter_group = _ParameterGroup()
        self.reconstructor_buffers = _Buffers()


class _Dataset:
    def __init__(self, patterns, valid_pixel_mask):
        self.patterns = patterns
        self.valid_pixel_mask = valid_pixel_mask
        self.devices = []

    def move_attributes_to_device(self, device=None):
        device = torch.device(device)
        self.devices.append(device)
        if self.valid_pixel_mask is not None:
            self.valid_pixel_mask = self.valid_pixel_mask.to(device)


class _FakeTask:
    instances = []
    fail_level = None

    def __init__(self, options, *args, **kwargs):
        self.options = options
        self.input_data = kwargs
        self.level = len(self.__class__.instances)
        self.__class__.instances.append(self)
        self.dataset = _Dataset(
            kwargs["diffraction_data"], kwargs.get("valid_pixel_mask")
        )
        self.reconstructor = _Reconstructor()
        self.offload_devices = []
        self.results = {
            "object": kwargs["object_data"].clone(),
            "probe": kwargs["probe_data"].clone(),
            "probe_positions": torch.stack(
                [kwargs["probe_position_y_px"], kwargs["probe_position_x_px"]], dim=1
            ),
            "opr_mode_weights": kwargs["opr_mode_weights_data"].clone(),
        }

    def run(self):
        if self.level == self.__class__.fail_level:
            raise RuntimeError("level failed")
        increment = self.level + 1
        self.results = {name: value + increment for name, value in self.results.items()}

    def get_data_to_cpu(self, name):
        return self.results[name].detach().cpu()

    def set_large_tensor_device(self, device=None):
        device = torch.device(device)
        self.offload_devices.append(device)
        self.dataset.patterns = self.dataset.patterns.to(device)
        self.dataset.move_attributes_to_device(device)
        for parameter in self.reconstructor.parameter_group.get_all_reconstruct_parameters():
            parameter.to(device)


def _reset_fake_task():
    _FakeTask.instances = []
    _FakeTask.fail_level = None


def test_progressive_resolution_options_validate_levels_and_epochs():
    options = api.ProgressiveResolutionWorkflowOptions(
        num_resolution_levels=2, num_epochs_all_levels=[1, 2]
    )
    assert options.num_resolution_levels == 2

    with pytest.raises(ValidationError, match="greater than 0"):
        api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=0, num_epochs_all_levels=[]
        )
    with pytest.raises(ValidationError, match="one value for each"):
        api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1]
        )
    with pytest.raises(ValidationError, match="greater than 0"):
        api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 0]
        )


@pytest.mark.parametrize(
    "probe_shape,message",
    [
        # 18 x 22 bins exactly onto 9 x 11 at full resolution, but not at half resolution.
        (
            (18, 22),
            "level 1 of 2 (downsampling factor 2), the probe shape is (9, 11) and the "
            "diffraction pattern shape is (5, 6); the probe shape is not divisible by "
            "`simulated_intensity_binning_factor` (2).",
        ),
        (
            (16, 20),
            "level 1 of 2 (downsampling factor 2), the probe shape is (8, 10) and the "
            "diffraction pattern shape is (5, 6); with `simulated_intensity_binning_factor` "
            "(2) the probe bins to (4, 5), smaller than the diffraction patterns.",
        ),
        ((20, 24), None),
    ],
)
def test_simulated_intensity_binning_is_validated_at_every_level(
    monkeypatch, probe_shape, message
):
    _reset_fake_task()
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    options = _task_options()
    options.reconstructor_options.forward_model_options.simulated_intensity_binning_factor = 2
    data = _workflow_data()
    data["probe_data"] = torch.ones((1, 1, *probe_shape), dtype=torch.complex64, device="cpu")
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **data,
    )

    if message is None:
        workflow.run()
        assert len(_FakeTask.instances) == 2
        return
    with pytest.raises(ValueError, match=re.escape(message)):
        workflow.run()
    # The check runs before the first level starts.
    assert _FakeTask.instances == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_workflow_stores_gpu_inputs_on_cpu():
    data = {name: value.cuda() for name, value in _workflow_data().items()}
    with pytest.warns(UserWarning, match="original tensors remain"):
        workflow = ProgressiveResolutionWorkflow(
            _task_options(),
            workflow_options=api.ProgressiveResolutionWorkflowOptions(
                num_resolution_levels=1, num_epochs_all_levels=[1]
            ),
            **data,
        )

    for name in data:
        assert getattr(workflow, name).device.type == "cpu"
        assert data[name].device.type == "cuda"


def test_workflow_runs_rounded_levels_and_transfers_results(monkeypatch):
    _reset_fake_task()
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    data = _workflow_data()
    original_options = _task_options()
    original_options.probe_options.pixel_size_m = 1.25
    original_options.probe_options.pixel_size_aspect_ratio = 1.4
    workflow = ProgressiveResolutionWorkflow(
        original_options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=3, num_epochs_all_levels=[1, 2, 3]
        ),
        **data,
    )

    assert workflow.diffraction_data.device.type == "cpu"
    assert workflow.diffraction_data.data_ptr() != data["diffraction_data"].data_ptr()
    assert workflow.task_options is not original_options
    with pytest.raises(RuntimeError, match="not available"):
        workflow.get_full_resolution_task()

    workflow.run()

    assert workflow.tasks == _FakeTask.instances
    assert workflow.get_full_resolution_task() is workflow.tasks[-1]
    assert [task.options.reconstructor_options.num_epochs for task in workflow.tasks] == [
        1,
        2,
        3,
    ]
    assert [task.options.object_options.pixel_size_m for task in workflow.tasks] == [
        10.0,
        5.0,
        2.5,
    ]
    assert original_options.reconstructor_options.num_epochs == 100
    assert original_options.object_options.pixel_size_m == 2.5
    assert [task.options.probe_options.pixel_size_m for task in workflow.tasks] == [
        5.0,
        2.5,
        1.25,
    ]
    assert all(
        task.options.probe_options.pixel_size_aspect_ratio == 1.4
        for task in workflow.tasks
    )
    assert original_options.probe_options.pixel_size_m == 1.25

    assert [tuple(task.input_data["diffraction_data"].shape[-2:]) for task in workflow.tasks] == [
        (2, 3),
        (5, 6),
        (9, 11),
    ]
    assert [tuple(task.input_data["object_data"].shape[-2:]) for task in workflow.tasks] == [
        (4, 5),
        (9, 10),
        (17, 19),
    ]
    assert [tuple(task.input_data["probe_data"].shape[-2:]) for task in workflow.tasks] == [
        (2, 3),
        (5, 6),
        (9, 11),
    ]
    assert tuple(workflow.tasks[-1].input_data["valid_pixel_mask"].shape) == (9, 11)

    for i_level in (1, 2):
        previous_positions = workflow.tasks[i_level - 1].results["probe_positions"]
        assert torch.equal(
            workflow.tasks[i_level].input_data["probe_position_y_px"],
            previous_positions[:, 0] * 2,
        )
        assert torch.equal(
            workflow.tasks[i_level].input_data["probe_position_x_px"],
            previous_positions[:, 1] * 2,
        )
        assert torch.equal(
            workflow.tasks[i_level].input_data["opr_mode_weights_data"],
            workflow.tasks[i_level - 1].results["opr_mode_weights"],
        )

    for task in workflow.tasks:
        assert task.dataset.patterns.device.type == "cpu"
        assert task.dataset.devices == [torch.device("cpu")]
        assert task.offload_devices == [torch.device("cpu")]
        assert all(
            parameter.devices == [torch.device("cpu")]
            for parameter in task.reconstructor.parameter_group.parameters
        )

    with pytest.raises(RuntimeError, match="already been run"):
        workflow.run()


def test_far_field_probe_predicts_cropped_counts_at_every_level(monkeypatch):
    _reset_fake_task()
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    monkeypatch.setattr(_FakeTask, "run", lambda self: None)
    options = _task_options()
    options.data_options.fft_shift = True
    data = _workflow_data()
    # A unit probe on a transparent object puts one count per probe pixel into DC.
    height, width = data["probe_data"].shape[-2:]
    data["diffraction_data"].zero_()
    data["diffraction_data"][:, height // 2, width // 2] = height * width
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=3, num_epochs_all_levels=[1, 1, 1]
        ),
        **data,
    )
    workflow.run()

    for task in workflow.tasks:
        probe = task.input_data["probe_data"][0, 0]
        intensity = FourierPropagator()(probe).abs().square()
        torch.testing.assert_close(torch.fft.fftshift(intensity), task.dataset.patterns[0])


def test_reciprocal_crop_respects_fft_shift():
    options = _task_options()
    options.data_options.fft_shift = True
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **_workflow_data(),
    )
    data = workflow.diffraction_data
    expected_size = (5, 6)

    cropped_centered_data = workflow._build_level_diffraction_data(factor=2)
    expected = image_proc.central_crop(data, expected_size)
    assert torch.equal(cropped_centered_data, expected)

    workflow.task_options.data_options.fft_shift = False
    cropped_raw_data = workflow._crop_reciprocal_data(data, factor=2)
    expected = torch.fft.fftshift(
        image_proc.central_crop(
            torch.fft.ifftshift(data, dim=(-2, -1)), expected_size
        ),
        dim=(-2, -1),
    )
    assert torch.equal(cropped_raw_data, expected)


def test_near_field_data_and_mask_are_resized_in_real_space():
    options = _task_options()
    options.data_options.free_space_propagation_distance_m = 0.1
    data = _workflow_data()
    data["valid_pixel_mask"] = (
        torch.arange(9 * 11, device="cpu").reshape(9, 11) % 3 != 0
    )
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **data,
    )
    expected_size = (5, 6)

    level = workflow._build_level_data(i_level=0, factor=2)
    torch.testing.assert_close(level["probe_data"], torch.ones_like(level["probe_data"]))

    resized_data = workflow._build_level_diffraction_data(factor=2)
    expected_data = torch.nn.functional.interpolate(
        data["diffraction_data"][:, None],
        size=expected_size,
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    assert torch.equal(resized_data, expected_data)

    resized_mask = workflow._build_level_valid_pixel_mask(factor=2)
    expected_mask = torch.nn.functional.interpolate(
        data["valid_pixel_mask"][None, None].to(torch.float32),
        size=expected_size,
        mode="nearest",
    )[0, 0].to(torch.bool)
    assert resized_mask is not None
    assert resized_mask.dtype == torch.bool
    assert torch.equal(resized_mask, expected_mask)

    assert torch.equal(
        workflow._build_level_diffraction_data(factor=1),
        data["diffraction_data"],
    )
    assert torch.equal(
        workflow._build_level_valid_pixel_mask(factor=1),
        data["valid_pixel_mask"],
    )


def test_failed_level_is_offloaded(monkeypatch):
    _reset_fake_task()
    _FakeTask.fail_level = 1
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    workflow = ProgressiveResolutionWorkflow(
        _task_options(),
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=3, num_epochs_all_levels=[1, 1, 1]
        ),
        **_workflow_data(),
    )

    with pytest.raises(RuntimeError, match="level failed"):
        workflow.run()

    assert len(workflow.tasks) == 2
    assert all(task.offload_devices == [torch.device("cpu")] for task in workflow.tasks)
    with pytest.raises(RuntimeError, match="not available"):
        workflow.get_full_resolution_task()


def test_deprecated_option_data_fallback_warns():
    options = _task_options()
    data = _workflow_data()
    options.data_options.data = data["diffraction_data"]
    options.object_options.initial_guess = data["object_data"]
    options.probe_options.initial_guess = data["probe_data"]
    options.probe_position_options.position_x_px = data["probe_position_x_px"]
    options.probe_position_options.position_y_px = data["probe_position_y_px"]

    with pytest.warns(DeprecationWarning, match=r"Passing workflow data .*2\.7\.0"):
        workflow = ProgressiveResolutionWorkflow(
            options,
            workflow_options=api.ProgressiveResolutionWorkflowOptions(
                num_resolution_levels=1, num_epochs_all_levels=[1]
            ),
        )

    assert workflow.diffraction_data.device.type == "cpu"


def test_multilevel_workflow_runs_real_tasks():
    options = _task_options()
    options.reconstructor_options.batch_size = 2
    options.reconstructor_options.allow_nondeterministic_algorithms = False
    options.object_options.step_size = 0.1
    options.probe_options.step_size = 0.1
    data = {
        "diffraction_data": torch.ones((2, 5, 5), device="cpu"),
        "object_data": torch.ones((1, 11, 11), dtype=torch.complex64, device="cpu"),
        "probe_data": torch.ones((1, 1, 5, 5), dtype=torch.complex64, device="cpu"),
        "probe_position_x_px": torch.tensor([-1.0, 1.0], device="cpu"),
        "probe_position_y_px": torch.tensor([-1.0, 1.0], device="cpu"),
    }
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **data,
    )

    workflow.run()

    task = workflow.get_full_resolution_task()
    assert len(workflow.tasks) == 2
    assert workflow.tasks[0].dataset.patterns.shape[-2:] == (3, 3)
    assert task.reconstructor.current_epoch == 1
    assert task.dataset.patterns.device.type == "cpu"
    assert task.get_data_to_cpu("object").shape == data["object_data"].shape


@pytest.mark.parametrize(
    "probe_pixel_size_m,probe_aspect_ratio,probe_pixel_m",
    [
        (None, None, (0.8e-6, 1e-6)),
        (1.2e-6, None, (0.96e-6, 1.2e-6)),
        (None, 0.8, (1.25e-6, 1e-6)),
        (1.2e-6, 0.8, (1.5e-6, 1.2e-6)),
    ],
    ids=["inherited", "width_only", "aspect_ratio_only", "both"],
)
def test_level_propagator_parameters_match_the_forward_model(
    probe_pixel_size_m, probe_aspect_ratio, probe_pixel_m
):
    """The workflow predicts each level's propagator geometry before the level's task
    exists, from the probe pixel (height, width), whose width and aspect ratio are each
    inherited from the object when unset. The prediction matches the forward model."""
    options = _near_field_options(api.NearFieldPropagators.FRESNEL_TRANSFORM)
    options.reconstructor_options.batch_size = 2
    options.object_options.pixel_size_m = 1e-6
    options.object_options.pixel_size_aspect_ratio = 1.25
    options.probe_options.pixel_size_m = probe_pixel_size_m
    options.probe_options.pixel_size_aspect_ratio = probe_aspect_ratio
    assert options.probe_options.get_pixel_size_m(
        options.object_options.pixel_size_m, options.object_options.pixel_size_aspect_ratio
    ) == pytest.approx(probe_pixel_m)
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        diffraction_data=torch.ones((2, 16, 16), device="cpu"),
        object_data=torch.ones((1, 48, 48), dtype=torch.complex64, device="cpu"),
        probe_data=torch.ones((1, 1, 16, 16), dtype=torch.complex64, device="cpu"),
        probe_position_x_px=torch.tensor([-1.0, 1.0], device="cpu"),
        probe_position_y_px=torch.tensor([-1.0, 1.0], device="cpu"),
    )

    workflow.run()

    for task, factor in zip(workflow.tasks, (2, 1)):
        forward_model = task.reconstructor.forward_model
        assert forward_model._reported_propagator_parameters == (
            workflow._get_propagator_parameters(factor)
        )


@pytest.mark.parametrize(
    "probe_width,probe_aspect_ratio,probe_pixel_size,object_grid_shape,probe_footprint",
    [
        (None, None, (1e-6, 2e-6), (40, 40), (16, 16)),
        (1e-6, None, (0.5e-6, 1e-6), (80, 80), (8, 8)),
        (None, 1.0, (2e-6, 2e-6), (20, 40), (32, 16)),
        (1e-6, 1.0, (1e-6, 1e-6), (40, 80), (16, 8)),
        (1.99e-6, None, (0.995e-6, 1.99e-6), (40, 40), (16, 16)),
    ],
    ids=["inherited", "width_only", "aspect_ratio_only", "both", "same_rounded_shape"],
)
@pytest.mark.parametrize(
    "default_device,transfer_to_cpu",
    [
        pytest.param(api.Devices.CPU, False, id="in_place"),
        pytest.param(api.Devices.CPU, True, id="clear_on_cpu"),
        pytest.param(
            api.Devices.GPU, True, id="offload_from_gpu",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
        ),
    ],
)
def test_live_pixel_geometry_after_task_creation(
    probe_width, probe_aspect_ratio, probe_pixel_size, object_grid_shape, probe_footprint,
    default_device, transfer_to_cpu, numerical_cpu,
):
    options = _near_field_options(api.NearFieldPropagators.ANGULAR_SPECTRUM)
    options.reconstructor_options.default_device = default_device
    options.object_options.pixel_size_m = 1e-6
    options.object_options.pixel_size_aspect_ratio = 1.25
    task = PtychographyTask(
        options,
        diffraction_data=torch.ones((2, 16, 16), device="cpu"),
        object_data=torch.ones((1, 40, 40), dtype=torch.complex64, device="cpu"),
        probe_data=torch.ones((1, 1, 16, 16), dtype=torch.complex64, device="cpu"),
        probe_position_x_px=torch.tensor([-1.0, 1.0], device="cpu"),
        probe_position_y_px=torch.tensor([-1.0, 1.0], device="cpu"),
    )
    forward_model = task.reconstructor.forward_model
    indices = torch.arange(2, device="cpu")
    forward_model(indices)
    initial_propagator = forward_model.free_space_propagator

    task.object.pixel_size_m = 2e-6
    task.object.pixel_size_aspect_ratio = 2.0
    task.probe.pixel_size_m = probe_width
    task.probe.pixel_size_aspect_ratio = probe_aspect_ratio
    if transfer_to_cpu:
        task.set_large_tensor_device("cpu")

    assert task.object.options.pixel_size_m == 1e-6
    assert task.object.options.pixel_size_aspect_ratio == 1.25
    assert task.probe.options.pixel_size_m is None
    assert task.probe.options.pixel_size_aspect_ratio is None
    assert task.object.pixel_height_m == pytest.approx(1e-6)
    assert task.probe.get_pixel_size_m(task.object) == pytest.approx(probe_pixel_size)
    assert task.probe.get_shape_on_object_grid(task.object) == probe_footprint
    assert forward_model.probe_grid_object_shape == object_grid_shape
    assert forward_model.resampling_enabled == (probe_pixel_size != (1e-6, 2e-6))

    prediction = forward_model(indices)
    assert prediction.device.type == "cpu"
    assert forward_model.free_space_propagator is not initial_propagator
    parameters = forward_model._reported_propagator_parameters
    assert (parameters.pixel_height_m, parameters.pixel_width_m) == pytest.approx(probe_pixel_size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_multilevel_workflow_offloads_real_gpu_tasks():
    options = _task_options()
    options.data_options.save_data_on_device = True
    options.reconstructor_options.default_device = api.Devices.GPU
    options.reconstructor_options.batch_size = 2
    options.object_options.step_size = 0.1
    options.probe_options.step_size = 0.1
    data = {
        "diffraction_data": torch.ones((2, 5, 5), device="cpu"),
        "object_data": torch.ones((1, 11, 11), dtype=torch.complex64, device="cpu"),
        "probe_data": torch.ones((1, 1, 5, 5), dtype=torch.complex64, device="cpu"),
        "probe_position_x_px": torch.tensor([-1.0, 1.0], device="cpu"),
        "probe_position_y_px": torch.tensor([-1.0, 1.0], device="cpu"),
    }
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **data,
    )

    workflow.run()

    for task in workflow.tasks:
        assert task.dataset.patterns.device.type == "cpu"
        assert task.dataset.valid_pixel_mask.device.type == "cpu"
        for name in ("object", "probe", "probe_positions", "opr_mode_weights"):
            assert task.get_data(name).device.type == "cpu"


def _near_field_options(propagator, distance_m=0.1):
    options = _task_options()
    options.data_options.free_space_propagation_distance_m = distance_m
    options.reconstructor_options.forward_model_options.near_field_propagator = propagator
    return options


class _LevelResults:
    """Stands in for a finished level, returning its inputs as the reconstruction."""

    def __init__(self, level_data):
        self.results = {
            "object": level_data["object_data"],
            "probe": level_data["probe_data"],
            "probe_positions": torch.stack(
                [level_data["probe_position_y_px"], level_data["probe_position_x_px"]], dim=1
            ),
            "opr_mode_weights": level_data["opr_mode_weights_data"],
        }

    def get_data_to_cpu(self, name):
        return self.results[name]


@pytest.mark.parametrize("fft_shift", [False, True])
def test_fresnel_transform_levels_crop_the_detector(fft_shift):
    """Like the far-field transform, the Fresnel transform ties the detector pitch to the
    real-space window, so its levels crop the patterns and the mask about the detector
    center, in the order the dataset stores them, instead of resizing them."""
    options = _near_field_options(api.NearFieldPropagators.FRESNEL_TRANSFORM)
    options.data_options.fft_shift = fft_shift
    data = _workflow_data()
    data["valid_pixel_mask"] = torch.arange(9 * 11, device="cpu").reshape(9, 11) % 3 != 0
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        **data,
    )

    def stored(x):
        return torch.fft.fftshift(x, dim=(-2, -1)) if fft_shift else x

    for level, full in (
        (workflow._build_level_diffraction_data(factor=2), data["diffraction_data"]),
        (workflow._build_level_valid_pixel_mask(factor=2), data["valid_pixel_mask"]),
    ):
        assert torch.equal(stored(level), image_proc.central_crop(stored(full), (5, 6)))


def test_unselected_propagator_is_resolved_once_at_full_resolution(monkeypatch, caplog):
    """At full resolution, 12 * (1 um)**2 / (lambda z) = 1 / 1.5 selects the Fresnel
    transform; the coarse levels, where the automatic selection would pick angular
    spectrum, keep it, and their undersampling is reported once, up front."""
    _reset_fake_task()
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    options = _near_field_options(
        api.NearFieldPropagators.UNSELECTED, distance_m=1.5 * 12e-12 / 1e-9
    )
    options.object_options.pixel_size_m = 1e-6
    data = _workflow_data()
    data["probe_data"] = torch.ones((1, 1, 12, 12), dtype=torch.complex64, device="cpu")
    data["diffraction_data"] = torch.ones((2, 12, 12), device="cpu")
    data["valid_pixel_mask"] = None
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=3, num_epochs_all_levels=[1, 1, 1]
        ),
        **data,
    )

    with caplog.at_level(logging.WARNING, logger="ptychi.workflows.progressive_resolution"):
        workflow.run()

    assert [
        task.options.reconstructor_options.forward_model_options.near_field_propagator
        for task in workflow.tasks
    ] == [api.NearFieldPropagators.FRESNEL_TRANSFORM] * 3
    assert options.reconstructor_options.forward_model_options.near_field_propagator == (
        api.NearFieldPropagators.UNSELECTED
    )
    messages = [record.getMessage() for record in caplog.records]
    assert sum("is UNSELECTED" in message for message in messages) == 1
    # S = 1.5 at full resolution, divided by each factor.
    sampling = [
        message for message in messages
        if "is below 1 at coarse progressive-resolution levels: 0.375 along both axes at "
        "downsampling factor 4; 0.75 along both axes at downsampling factor 2." in message
    ]
    assert len(sampling) == 1
    assert (
        "the Fresnel input quadratic phase is undersampled farther than N * q / 2 from the "
        "center, and light can wrap around" in sampling[0]
    )


@pytest.mark.parametrize(
    "probe_shape,binning,num_levels,fragments",
    [
        # 64 and 32 pixels bin to 32 and 16, both even, so the optical axis opens the
        # central detector pixel at both levels.
        ((64, 64), 2, 2, None),
        # Without binning, an odd coarse grid keeps the geometry.
        ((66, 66), 1, 2, None),
        # 68 pixels bin to 34, but 34 bin to 17, which moves the optical axis to the end of
        # the central detector pixel.
        (
            (68, 68), 2, 2,
            [
                "level 1 of 2 (downsampling factor 2), the FRESNEL_TRANSFORM probe has 34 "
                "pixels along y, which bin to 17 with `simulated_intensity_binning_factor` 2",
                "sums the simulated pixels -1 to 0 from the optical axis, while at full "
                "resolution (68 pixels) it sums 0 to 1",
                "offset by 1/2 of a pixel",
                "a probe shape divisible by 8.",
            ],
        ),
        ((64, 68), 2, 2, ["has 34 pixels along x, which bin to 17"]),
        # 65 pixels round to 33, whose window is 66 full-resolution pixels.
        (
            (65, 65), 1, 2,
            [
                "the FRESNEL_TRANSFORM probe has 33 pixels along y, rounded from 65",
                "spans 66 full-resolution pixels instead of 65",
                "at 65/66 of the pitch",
                "a probe shape divisible by 2.",
            ],
        ),
        # 66 pixels keep the geometry at factor 2 but round to 17 at factor 4.
        (
            (66, 66), 1, 3,
            [
                "level 1 of 3 (downsampling factor 4)",
                "has 17 pixels along y, rounded from 66",
                "a probe shape divisible by 4.",
            ],
        ),
    ],
)
def test_fresnel_transform_levels_keep_the_detector_geometry(
    monkeypatch, probe_shape, binning, num_levels, fragments
):
    """A Fresnel-transform level crops the patterns, so before any level runs, the workflow
    rejects a level whose rounded wave grid would change the simulated detector pitch, or
    whose binning would move its detector pixels relative to the optical axis."""
    _reset_fake_task()
    monkeypatch.setattr(progressive_resolution_module, "PtychographyTask", _FakeTask)
    options = _near_field_options(api.NearFieldPropagators.FRESNEL_TRANSFORM)
    options.reconstructor_options.forward_model_options.simulated_intensity_binning_factor = (
        binning
    )
    data = _workflow_data()
    data["probe_data"] = torch.ones((1, 1, *probe_shape), dtype=torch.complex64, device="cpu")
    data["diffraction_data"] = torch.ones(
        (2, probe_shape[0] // binning, probe_shape[1] // binning), device="cpu"
    )
    data["valid_pixel_mask"] = None
    workflow = ProgressiveResolutionWorkflow(
        options,
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=num_levels, num_epochs_all_levels=[1] * num_levels
        ),
        **data,
    )

    if fragments is None:
        workflow.run()
        assert len(workflow.tasks) == num_levels
        return
    with pytest.raises(ValueError) as error:
        workflow.run()
    for fragment in fragments:
        assert fragment in str(error.value)
    assert workflow.tasks == []


@pytest.mark.parametrize(
    "propagator,fresnel",
    [(api.NearFieldPropagators.FRESNEL_TRANSFORM, True),
     (api.NearFieldPropagators.ANGULAR_SPECTRUM, False)],
)
def test_fresnel_transform_levels_keep_the_detector_center_registered(propagator, fresnel):
    """The Fresnel transform maps wave-grid pixel N // 2 to the detector center, half a
    pixel from the grid center that resizing preserves. A Fresnel level therefore shifts
    the probe and the object so that its pixel i samples full-resolution pixel factor * i,
    and the next level undoes the shift. Angular-spectrum levels keep the extent-aligned
    resizing, which samples factor * i + (factor - 1) / 2, like their resized patterns.
    Bilinear interpolation reproduces both exactly on a ramp, away from the edges. A Fresnel
    level's probe also carries the counts of its cropped patterns, factor**2 times those of
    the resized probe."""

    def start(factor):
        return 0.0 if fresnel else (factor - 1) / 2

    def count_scale(factor):
        return factor if fresnel else 1

    def ramp(size, factor):
        values = start(factor) + factor * torch.arange(size, dtype=torch.float32, device="cpu")
        return (values + 1j * values[:, None]).to(torch.complex64)

    data = _workflow_data()
    data["diffraction_data"] = torch.ones((2, 8, 8), device="cpu")
    data["valid_pixel_mask"] = None
    data["probe_data"] = ramp(16, 1)[None, None]
    data["object_data"] = ramp(32, 1)[None]
    workflow = ProgressiveResolutionWorkflow(
        _near_field_options(propagator),
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=3, num_epochs_all_levels=[1, 1, 1]
        ),
        **data,
    )

    for i_level, factor in enumerate((4, 2, 1)):
        if i_level > 0:
            # The previous level, as reconstructed without change.
            workflow.tasks.append(_LevelResults({
                "object_data": ramp(32 // (2 * factor), 2 * factor)[None],
                "probe_data": (
                    count_scale(2 * factor) * ramp(16 // (2 * factor), 2 * factor)[None, None]
                ),
                "probe_position_x_px": data["probe_position_x_px"] / (2 * factor),
                "probe_position_y_px": data["probe_position_y_px"] / (2 * factor),
                "opr_mode_weights_data": data["opr_mode_weights_data"],
            }))
        level = workflow._build_level_data(i_level=i_level, factor=factor)
        for name, size, scale in (
            ("probe_data", 16 // factor, count_scale(factor)),
            ("object_data", 32 // factor, 1),
        ):
            values = level[name].reshape(-1, size, size)[0]
            expected = scale * ramp(size, factor)
            interior = slice(1, -1)
            torch.testing.assert_close(values[interior, interior], expected[interior, interior])
        torch.testing.assert_close(
            level["probe_position_x_px"], data["probe_position_x_px"] / factor
        )


def test_offset_resizing_stays_on_the_data_device():
    """The workflow keeps its tensors on the CPU, while a GPU task can change the default
    device before the next level is built."""
    data = torch.ones((1, 1, 8, 8), dtype=torch.complex64, device="cpu")
    previous_device = torch.get_default_device()
    torch.set_default_device("meta")
    try:
        resized = ProgressiveResolutionWorkflow._resize_spatial_data(
            data, (4, 4), output_offset=(0.25, 0.25)
        )
    finally:
        torch.set_default_device(previous_device)

    assert resized.device.type == "cpu"
    torch.testing.assert_close(
        resized, torch.ones((1, 1, 4, 4), dtype=torch.complex64, device="cpu")
    )


def _smooth_field(shape, cutoff, seed):
    generator = torch.Generator().manual_seed(seed)
    spectrum = torch.randn(shape, dtype=torch.complex128, generator=generator)
    fy, fx = torch.meshgrid(
        torch.fft.fftfreq(shape[0]), torch.fft.fftfreq(shape[1]), indexing="ij"
    )
    field = torch.fft.ifft2(spectrum * (fy**2 + fx**2 < cutoff**2)).real
    return field / field.abs().max()


@pytest.mark.parametrize(
    "size,binning,consistent",
    [(64, 1, True), (66, 1, True), (64, 2, True), (65, 1, False), (68, 2, False)],
)
@torch.no_grad()
def test_fresnel_transform_level_matches_its_cropped_patterns(
    monkeypatch, numerical_cpu, size, binning, consistent
):
    """The coarse level's forward model, evaluated on the resized object and probe,
    reproduces the cropped full-resolution patterns, counts included, at the levels that
    test_fresnel_transform_levels_keep_the_detector_geometry accepts. Without the shift of
    test_fresnel_transform_levels_keep_the_detector_center_registered it is a fraction of
    a detector pixel off. The rejected levels cannot reproduce them: 65 pixels round to
    33, which simulate the detector at 65/66 of its pitch, and binning 68 and 34 pixels by
    2 puts the optical axis at different points of the central detector pixel."""
    # pitch_m is the simulated detector pitch, a binning factor finer than the detector's.
    pitch_m, wavelength_m = 1e-6, 1e-9
    # N dx**2 / (lambda z) = 0.25 at full resolution and 0.5 at the coarse level.
    distance_m = 0.25 * size * pitch_m**2 / wavelength_m

    def options(pixel_size_m):
        task_options = api.EPIEOptions()
        task_options.reconstructor_options.default_device = api.Devices.CPU
        task_options.reconstructor_options.default_dtype = api.Dtypes.FLOAT64
        task_options.data_options.fft_shift = False
        task_options.data_options.wavelength_m = wavelength_m
        task_options.data_options.free_space_propagation_distance_m = distance_m
        task_options.object_options.pixel_size_m = pixel_size_m
        forward_model_options = task_options.reconstructor_options.forward_model_options
        forward_model_options.near_field_propagator = api.NearFieldPropagators.FRESNEL_TRANSFORM
        forward_model_options.shift_operator = api.ShiftOperators.PATCH
        forward_model_options.pad_for_shift = 1
        forward_model_options.simulated_intensity_binning_factor = binning
        return task_options

    def predict(pixel_size_m, patterns, object_data, probe_data, x, y):
        task = PtychographyTask(
            options(pixel_size_m), diffraction_data=patterns, object_data=object_data,
            probe_data=probe_data, probe_position_x_px=x, probe_position_y_px=y,
        )
        return task.reconstructor.forward_model(torch.arange(len(x)))

    pixel_size_m = wavelength_m * distance_m / (size * pitch_m)
    coordinates = torch.arange(size) - size / 2 + 0.5
    # A beam that vanishes well inside the window, so no light reaches its edges.
    envelope = torch.exp(-(((coordinates**2 + coordinates[:, None] ** 2) / 14.0**2) ** 2))
    probe = (envelope * torch.exp(1j * _smooth_field((size, size), 0.03, 0)))[None, None]
    object_data = torch.exp(1j * _smooth_field((size + 32, size + 32), 0.03, 1))[None]
    offsets = torch.tensor([-4.0, 0.0, 4.0])
    x, y = offsets.repeat(3), offsets.repeat_interleave(3)
    detector_shape = (size // binning, size // binning)
    patterns = predict(pixel_size_m, torch.ones((9, *detector_shape)), object_data, probe, x, y)
    workflow = ProgressiveResolutionWorkflow(
        options(pixel_size_m),
        workflow_options=api.ProgressiveResolutionWorkflowOptions(
            num_resolution_levels=2, num_epochs_all_levels=[1, 1]
        ),
        diffraction_data=patterns, object_data=object_data, probe_data=probe,
        probe_position_x_px=x, probe_position_y_px=y,
    )

    def coarse_level_error():
        level = workflow._build_level_data(i_level=0, factor=2)
        level_patterns = workflow._build_level_diffraction_data(factor=2)
        model = predict(
            2 * pixel_size_m, level_patterns, level["object_data"], level["probe_data"],
            level["probe_position_x_px"], level["probe_position_y_px"],
        )
        return ((model - level_patterns).norm() / level_patterns.norm()).item()

    if not consistent:
        assert coarse_level_error() > 1e-2
        return
    assert coarse_level_error() < 1e-6
    monkeypatch.setattr(
        ProgressiveResolutionWorkflow, "_get_fresnel_transform_offset",
        lambda self, factor: (0.0, 0.0),
    )
    assert coarse_level_error() > 1e-2
