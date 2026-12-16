"""Dataset placement and distributed plumbing without full reconstructions."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist

import ptychi.api as api
import ptychi.parallel as parallel
from ptychi.device import AcceleratorModuleWrapper
from ptychi.io_handles import PtychographyDataset
from ptychi.reconstructors.ad_general import AutodiffReconstructor
from ptychi.reconstructors.base import (
    AnalyticalIterativePtychographyReconstructor,
    IterativeReconstructor,
    LossTracker,
)
from ptychi.reconstructors.lsqml import LSQMLReconstructor, MultiprocessLSQMLReconstructor

pytestmark = pytest.mark.usefixtures("numerical_cpu")


def test_distributed_loss_averages_global_minibatches_with_empty_masks(monkeypatch):
    tracker = LossTracker(metric_function=torch.nn.MSELoss())
    # Peer squared-error sums and valid-pixel counts for three successive minibatches.
    peer = iter([(25, 1), (25, 2), (0, 0)])

    def all_reduce(totals, op):
        assert op == dist.ReduceOp.SUM
        totals.add_(totals.new_tensor(next(peer)))

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    for valid_predictions in ([2.0, 2.0], [], []):
        pred = torch.tensor(valid_predictions)
        tracker.update_batch_loss_with_metric_function(pred, torch.zeros_like(pred), distributed=True)
    tracker.conclude_epoch()
    assert tracker.table["loss"].item() == pytest.approx((33 / 3 + 25 / 2 + 0) / 3)


@pytest.mark.parametrize("save_on_device", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dataset_placement_and_indexing(device, save_on_device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for GPU storage")
    monkeypatch.setattr(AcceleratorModuleWrapper, "get_to_device_string", lambda: device)
    data = torch.arange(12.0).reshape(3, 2, 2)
    dataset = PtychographyDataset(data, fft_shift=False, save_data_on_device=save_on_device)
    assert dataset.patterns.device.type == (device if save_on_device else "cpu")
    indices, patterns = dataset[[2, 0]]
    torch.testing.assert_close(indices.cpu(), torch.tensor([2, 0]))
    torch.testing.assert_close(
        patterns.cpu(), torch.tensor([[[8.0, 9.0], [10.0, 11.0]], [[0.0, 1.0], [2.0, 3.0]]])
    )
    torch.testing.assert_close(data, torch.arange(12.0).reshape(3, 2, 2))


def test_random_batch_order_uses_reconstructor_seed():
    dataset = PtychographyDataset(torch.zeros(12, 2, 2))

    def batch_orders(seed):
        options = api.EPIEOptions().reconstructor_options
        options.random_seed = seed
        options.batch_size = 3
        recon = IterativeReconstructor(None, dataset, options)
        recon.build_dataloader()
        return [[indices.tolist() for indices, _ in recon.dataloader] for _ in range(2)]

    first = batch_orders(0)
    assert first != batch_orders(1)
    assert first == batch_orders(0)
    assert first[0] != first[1]

    torch.random.default_generator.manual_seed(42)
    unseeded = batch_orders(None)
    assert unseeded != batch_orders(None)
    torch.random.default_generator.manual_seed(42)
    assert unseeded == batch_orders(None)


@pytest.mark.parametrize("rank,expected", [(0, [0, 1, 2]), (1, [3, 4])])
def test_distributed_batch_partition_handles_uneven_batches(rank, expected, monkeypatch):
    monkeypatch.setattr(parallel, "get_rank", lambda: rank)
    monkeypatch.setattr(parallel, "get_world_size", lambda: 2)
    chunk, sizes = parallel.MultiprocessMixin().get_chunk_of_current_rank(
        torch.arange(5), return_chunk_sizes=True
    )
    torch.testing.assert_close(chunk, torch.tensor(expected))
    assert sizes == [3, 2]


def test_distributed_batch_partition_keeps_remainder_when_chunk_returns_fewer_chunks(monkeypatch):
    monkeypatch.setattr(parallel, "get_world_size", lambda: 4)
    batch = torch.arange(9)
    chunks = []
    for rank in range(4):
        monkeypatch.setattr(parallel, "get_rank", lambda: rank)
        chunk, sizes = parallel.MultiprocessMixin().get_chunk_of_current_rank(batch, return_chunk_sizes=True)
        assert sizes == [3, 2, 2, 2]
        chunks.append(chunk)
    torch.testing.assert_close(torch.cat(chunks), batch)


@pytest.mark.parametrize("batching", [api.BatchingModes.RANDOM, api.BatchingModes.COMPACT])
def test_distributed_lsqml_sums_per_position_and_averages_probe_gradients(batching):
    # Every batching mode sums the object direction before solving its step sizes.
    # Positions and OPR weights fill only each rank's own rows, so they are summed.
    recon = MultiprocessLSQMLReconstructor.__new__(MultiprocessLSQMLReconstructor)
    recon.current_epoch = 1
    recon.current_minibatch = 0
    recon.options = SimpleNamespace(
        batching_mode=batching, rescale_probe_intensity_in_first_epoch=False,
        exclude_measured_pixels_below=None,
    )
    recon.dataset = SimpleNamespace(valid_pixel_mask=None)
    recon.indices = []
    recon.dataloader = [None, None]
    recon.get_chunk_of_current_rank = lambda x: x[:2]
    recon.prepare_optimizer_closures = Mock()
    recon.forward_model = Mock(return_value=torch.tensor([[[1.0]], [[4.0]]]))
    recon.update_fourier_error = Mock()
    recon.compute_reconstruction_parameter_updates = Mock()
    recon._synchronize_minibatch_step_sizes = Mock()
    recon.apply_reconstruction_parameter_updates = Mock()
    recon.reconstructor_buffers = Mock()
    recon.parameter_group = Mock()
    recon.parameter_group.object.name = "object"
    recon.parameter_group.probe_positions.name = "probe_positions"
    recon.parameter_group.opr_mode_weights.name = "opr_weights"
    recon.loss_tracker = Mock()
    recon.run_minibatch([torch.tensor([0, 1, 2])], torch.tensor([[[1.0]], [[4.0]], [[9.0]]]))
    calls = recon.parameter_group.synchronize_optimizable_parameter_gradients.call_args_list
    assert [c.kwargs for c in calls] == [
        {"op": dist.ReduceOp.SUM, "names_to_include": ["probe_positions", "opr_weights"]},
        {"op": dist.ReduceOp.AVG, "names_to_exclude": ["object", "probe_positions", "opr_weights"]},
    ]
    full_indices = torch.tensor([0, 1, 2])
    torch.testing.assert_close(recon.indices[0], full_indices)
    torch.testing.assert_close(recon.apply_reconstruction_parameter_updates.call_args.args[0], full_indices)
    torch.testing.assert_close(
        recon.compute_reconstruction_parameter_updates.call_args.args[1],
        torch.tensor([[[1.0]], [[4.0]]]),
    )


def test_distributed_lsqml_assembles_step_sizes_from_owned_positions(monkeypatch):
    monkeypatch.setattr(parallel, "get_rank", lambda: 1)
    monkeypatch.setattr(parallel, "get_world_size", lambda: 2)
    recon = MultiprocessLSQMLReconstructor.__new__(MultiprocessLSQMLReconstructor)
    indices = torch.tensor([4, 2, 0, 1, 3])
    recon.indices = [indices]
    recon.reconstructor_buffers = SimpleNamespace(
        alpha_object_all_pos_all_slices=torch.tensor(
            [[1., 1.], [8., 16.], [1., 1.], [10., 20.], [1., 1.], [7., 7.]]
        ),
        alpha_probe_all_pos=torch.tensor([1., 4., 1., 5., 1., 7.]),
    )

    def all_reduce(step_sizes):
        torch.testing.assert_close(step_sizes[:3], torch.zeros((3, 3)))
        step_sizes[:3] = torch.tensor([[2., 4., 1.], [4., 8., 2.], [6., 12., 3.]])

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    recon._synchronize_minibatch_step_sizes(indices, indices[3:])

    torch.testing.assert_close(recon.reconstructor_buffers.alpha_probe_all_pos[indices], torch.arange(1., 6.))
    torch.testing.assert_close(recon.reconstructor_buffers.alpha_probe_all_pos[5], torch.tensor(7.))
    torch.testing.assert_close(recon._calculate_final_object_update_step_size(), torch.tensor([6., 12.]))


@pytest.mark.parametrize("intensity_rescale", [False, True])
def test_distributed_lsqml_broadcasts_before_inherited_and_registered_hooks(intensity_rescale, monkeypatch):
    recon = MultiprocessLSQMLReconstructor.__new__(MultiprocessLSQMLReconstructor)
    recon.current_epoch = 0
    recon.options = SimpleNamespace(
        batching_mode=api.BatchingModes.COMPACT, rescale_probe_intensity_in_first_epoch=intensity_rescale,
    )
    operations = Mock()
    recon.parameter_group = operations
    recon._custom_post_epoch_hooks = []
    recon.register_post_epoch_hook(operations.callback)
    monkeypatch.setattr(recon, "clear_optimizer_closures", operations.clear_closures)
    monkeypatch.setattr(LSQMLReconstructor, "_apply_epoch_parameter_updates", operations.update)
    monkeypatch.setattr(AnalyticalIterativePtychographyReconstructor, "run_builtin_post_epoch_hooks", operations.hooks)

    recon.run_post_epoch_hooks()

    # The compact object accumulator is already identical on every rank, so no gradient
    # reduction precedes the epoch update.
    assert operations.mock_calls == [
        call.update(),
        call.synchronize_optimizable_parameter_data(source_rank=0),
        call.hooks(),
        call.synchronize_optimizable_parameter_data(source_rank=0),
        call.clear_closures(),
        call.callback(0, operations),
    ]


def test_autodiff_builds_distributed_forward_model(monkeypatch):
    recon = AutodiffReconstructor.__new__(AutodiffReconstructor)
    model = torch.nn.Linear(2, 1)
    recon.forward_model_class = Mock(return_value=model)
    recon.forward_model_params = {"test_setting": 3}
    recon.parameter_group = object()
    wrapped = Mock()
    wrapper = Mock(return_value=wrapped)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", wrapper)
    recon.build_forward_model()
    recon.forward_model_class.assert_called_once_with(recon.parameter_group, test_setting=3)
    wrapper.assert_called_once_with(model)
    wrapped.to.assert_called_once_with(torch.device("cpu"))
    assert recon.forward_model is wrapped


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("mode", [api.BatchingModes.COMPACT, api.BatchingModes.UNIFORM])
def test_spatial_batch_samplers_cover_every_pattern_once(mode, batch_size):
    from ptychi.io_handles import PtychographyCompactBatchSampler, PtychographyUniformBatchSampler

    positions = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [10.0, 0.0], [10.0, 1.0]])
    sampler_type = (
        PtychographyCompactBatchSampler
        if mode == api.BatchingModes.COMPACT
        else PtychographyUniformBatchSampler
    )
    sampler = sampler_type(positions, batch_size=batch_size)
    batches = list(sampler)
    indices = torch.cat(batches)
    torch.testing.assert_close(indices.sort().values, torch.tensor([0, 1, 2, 3, 4]))
    assert len(batches) == len(sampler)
    assert all(0 < len(batch) <= batch_size for batch in batches)
