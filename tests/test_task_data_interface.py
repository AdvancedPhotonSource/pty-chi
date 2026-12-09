import pytest
import torch

import ptychi.api as api
from ptychi.api.task import PtychographyTask


def _task_data():
    return {
        "diffraction_data": torch.ones((2, 4, 4)),
        "object_data": torch.ones((1, 8, 8), dtype=torch.complex64),
        "probe_data": torch.ones((1, 1, 4, 4), dtype=torch.complex64),
        "probe_position_x_px": torch.tensor([-1.0, 1.0]),
        "probe_position_y_px": torch.tensor([-1.0, 1.0]),
    }


def _options():
    options = api.LSQMLOptions()
    options.reconstructor_options.default_device = api.Devices.CPU
    options.reconstructor_options.num_epochs = 1
    options.reconstructor_options.batch_size = 2
    options.object_options.optimizable = False
    options.probe_options.optimizable = False
    options.probe_position_options.optimizable = False
    return options


def test_task_constructor_accepts_data_kwargs():
    task = PtychographyTask(_options(), **_task_data())

    assert task.dataset.patterns.shape == (2, 4, 4)
    assert task.object.data.shape == (1, 8, 8)
    assert task.probe.data.shape == (1, 1, 4, 4)
    assert task.probe_positions.data.shape == (2, 2)
    assert torch.allclose(task.opr_mode_weights.data.detach().cpu(), torch.ones((2, 1)))
    assert torch.equal(task.dataset.valid_pixel_mask.cpu(), torch.ones((4, 4), dtype=torch.bool))


def test_task_reads_reloaded_reconstructor_options(numerical_cpu):
    options = _options()
    options.reconstructor_options.default_dtype = api.Dtypes.FLOAT32
    task = PtychographyTask(options, **_task_data())

    task.options.load_from_dict({"reconstructor_options": {"default_dtype": api.Dtypes.FLOAT64}})
    task.build_default_dtype()

    assert torch.get_default_dtype() == torch.float64


def test_task_constructor_rejects_unknown_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'detector_response_mpa'"):
        PtychographyTask(_options(), **_task_data(), detector_response_mpa=None)


def test_deprecated_option_data_fallback_warns():
    options = _options()
    data = _task_data()
    options.data_options.data = data["diffraction_data"]
    options.object_options.initial_guess = data["object_data"]
    options.probe_options.initial_guess = data["probe_data"]
    options.probe_position_options.position_x_px = data["probe_position_x_px"]
    options.probe_position_options.position_y_px = data["probe_position_y_px"]

    with pytest.warns(DeprecationWarning) as warnings_record:
        task = PtychographyTask(options)

    warning_messages = [str(w.message) for w in warnings_record]
    assert any(
        "options.data_options.data" in message and "2.7.0" in message
        for message in warning_messages
    )
    assert task.dataset.patterns.shape == (2, 4, 4)


def test_task_kwargs_take_precedence_over_deprecated_option_data():
    options = _options()
    data = _task_data()
    options.data_options.data = torch.zeros_like(data["diffraction_data"])
    options.object_options.initial_guess = torch.zeros_like(data["object_data"])
    options.probe_options.initial_guess = torch.zeros_like(data["probe_data"])
    options.probe_position_options.position_x_px = data["probe_position_x_px"] + 10
    options.probe_position_options.position_y_px = data["probe_position_y_px"] + 10

    with pytest.warns(DeprecationWarning) as warnings_record:
        task = PtychographyTask(options, **data)

    warning_messages = [str(w.message) for w in warnings_record]
    assert any("was ignored" in message and "2.7.0" in message for message in warning_messages)
    assert torch.allclose(task.dataset.patterns.cpu(), data["diffraction_data"])
    assert torch.allclose(task.object.data.detach().cpu(), data["object_data"])
    assert torch.allclose(task.probe_positions.data.detach().cpu()[:, 1], data["probe_position_x_px"])


def test_explicit_none_valid_pixel_mask_overrides_deprecated_mask():
    options = _options()
    data = _task_data()
    options.data_options.valid_pixel_mask = torch.zeros((4, 4), dtype=torch.bool)

    with pytest.warns(DeprecationWarning, match=r"valid_pixel_mask.*ignored.*2\.7\.0"):
        task = PtychographyTask(options, **data, valid_pixel_mask=None)

    assert torch.equal(task.dataset.valid_pixel_mask.cpu(), torch.ones((4, 4), dtype=torch.bool))


def test_missing_required_task_data_errors():
    data = _task_data()
    data.pop("probe_data")

    with pytest.raises(ValueError, match="`probe_data` is required"):
        PtychographyTask(_options(), **data)


def test_settings_serialization_excludes_large_arrays():
    options = _options()
    data = _task_data()
    options.data_options.data = data["diffraction_data"]
    options.data_options.valid_pixel_mask = torch.ones((4, 4), dtype=torch.bool)
    options.object_options.initial_guess = data["object_data"]
    options.probe_options.initial_guess = data["probe_data"]
    options.probe_position_options.position_x_px = data["probe_position_x_px"]
    options.probe_position_options.position_y_px = data["probe_position_y_px"]
    options.opr_mode_weight_options.initial_weights = torch.ones((2, 1))

    serialized = options.get_dict()

    assert "data" not in serialized["data_options"]
    assert "valid_pixel_mask" not in serialized["data_options"]
    assert "initial_guess" not in serialized["object_options"]
    assert "initial_guess" not in serialized["probe_options"]
    assert "position_x_px" not in serialized["probe_position_options"]
    assert "position_y_px" not in serialized["probe_position_options"]
    assert "initial_weights" not in serialized["opr_mode_weight_options"]
    assert serialized["reconstructor_options"]["default_device"] == api.Devices.CPU


def test_lightweight_reconstruction_uses_task_kwargs():
    options = api.EPIEOptions()
    options.reconstructor_options.default_device = api.Devices.CPU
    options.reconstructor_options.num_epochs = 1
    options.reconstructor_options.batch_size = 2
    options.reconstructor_options.allow_nondeterministic_algorithms = False
    options.object_options.step_size = 0.1
    options.probe_options.step_size = 0.1
    options.probe_position_options.optimizable = False

    task = PtychographyTask(options, **_task_data())
    task.run()

    assert task.reconstructor.current_epoch == 1


@pytest.mark.parametrize("options_class", [api.EPIEOptions, api.AutodiffPtychographyOptions])
def test_custom_epoch_hooks_run_in_order_and_edit_live_parameters(
    options_class, monkeypatch, numerical_cpu
):
    options = options_class()
    options.reconstructor_options.default_device = api.Devices.CPU
    options.reconstructor_options.batch_size = 2
    options.object_options.step_size = 0.1
    options.probe_options.optimizable = False
    options.probe_position_options.optimizable = False
    task = PtychographyTask(options, **_task_data())
    reconstructor = task.reconstructor
    events = []

    def record_method(name):
        method = getattr(reconstructor, name)

        def record(*args, **kwargs):
            epoch = reconstructor.current_epoch
            events.append((name, epoch))
            if name == "run_minibatch":
                torch.testing.assert_close(task.object.data, torch.full_like(task.object.data, epoch + 2))
            return method(*args, **kwargs)

        monkeypatch.setattr(reconstructor, name, record)

    for name in (
        "run_pre_run_hooks",
        "run_builtin_pre_epoch_hooks",
        "run_minibatch",
        "run_builtin_post_epoch_hooks",
        "step_all_step_size_schedulers",
    ):
        record_method(name)

    def set_object(epoch, parameters):
        assert not torch.is_grad_enabled()
        assert parameters is reconstructor.parameter_group
        events.append(("set_object", epoch))
        parameters.object.set_data(torch.full_like(parameters.object.data, epoch + 2))

    def check_object(epoch, parameters):
        events.append(("check_object", epoch))
        torch.testing.assert_close(parameters.object.data, torch.full_like(parameters.object.data, epoch + 2))

    def set_positions(epoch, parameters):
        assert not torch.is_grad_enabled()
        events.append(("set_positions", epoch))
        positions = parameters.probe_positions
        positions.set_data(positions.data + 0.125)

    def record_post_hook(epoch, parameters):
        events.append(("record_post_hook", epoch))

    reconstructor.register_pre_epoch_hook(set_object)
    reconstructor.register_pre_epoch_hook(check_object)
    reconstructor.register_post_epoch_hook(set_positions)
    reconstructor.register_post_epoch_hook(record_post_hook)

    initial_positions = task.get_data("probe_positions").clone()
    for epoch in range(2):
        task.run(n_epochs=1)
        torch.testing.assert_close(task.get_data("probe_positions"), initial_positions + 0.125 * (epoch + 1))

    epoch_events = (
        "set_object", "check_object", "run_builtin_pre_epoch_hooks", "run_minibatch",
        "run_builtin_post_epoch_hooks", "set_positions", "record_post_hook", "step_all_step_size_schedulers",
    )
    assert events == [("run_pre_run_hooks", 0)] + [
        (name, epoch) for epoch in range(2) for name in epoch_events
    ]


def test_custom_epoch_hook_registration_and_failure():
    task = PtychographyTask(_options(), **_task_data())
    reconstructor = task.reconstructor

    for register in (reconstructor.register_pre_epoch_hook, reconstructor.register_post_epoch_hook):
        with pytest.raises(TypeError, match="callable"):
            register(None)

    def fail(epoch, parameters):
        raise RuntimeError("hook failed")

    reconstructor.register_pre_epoch_hook(fail)
    with pytest.raises(RuntimeError, match="hook failed"):
        task.run()
    assert reconstructor.current_epoch == 0


def test_post_epoch_hooks_clear_optimizer_closures_on_failure(monkeypatch, numerical_cpu):
    task = PtychographyTask(_options(), **_task_data())
    reconstructor = task.reconstructor

    def fail():
        task.object._automatic_optimizer_closure = lambda: None
        raise RuntimeError("built-in epoch hook failed")

    monkeypatch.setattr(reconstructor, "run_builtin_post_epoch_hooks", fail)
    reconstructor.register_post_epoch_hook(lambda epoch, parameters: pytest.fail("callback ran"))

    with pytest.raises(RuntimeError, match="built-in epoch hook failed"):
        reconstructor.run_post_epoch_hooks()
    assert task.object._automatic_optimizer_closure is None
