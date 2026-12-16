"""Compare one LSQML epoch on CPU Gloo ranks with a single-process reference.

Separate object and probe step-size solves isolate position, OPR and loss reductions
from the rank-local damping of the joint solve.
"""

import numpy as np
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

import ptychi.api as api
from ptychi.api.task import PtychographyTask

PROBE_SIZE = 32
OBJECT_SIZE = 128
GRID = np.arange(-24, 25, 8)
LAUNCH_VARIABLES = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK", "LOCAL_WORLD_SIZE")


def make_problem():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:PROBE_SIZE, :PROBE_SIZE] - PROBE_SIZE / 2
    probe = 30 * np.exp(-(yy**2 + xx**2) / 72) * np.exp(0.02j * (yy**2 + xx**2))
    probe = probe[None, None]
    pos_y, pos_x = (p.ravel().astype(float) for p in np.meshgrid(GRID, GRID, indexing="ij"))

    # Data: a random object seen at positions displaced by up to one pixel.
    obj_true = (0.6 + 0.4 * rng.random((OBJECT_SIZE,) * 2)) * np.exp(2j * rng.random((OBJECT_SIZE,) * 2))
    corner = OBJECT_SIZE // 2 - PROBE_SIZE // 2
    data = []
    for y, x in zip(pos_y + rng.integers(-1, 2, pos_y.size), pos_x + rng.integers(-1, 2, pos_x.size)):
        r, c = corner + int(y), corner + int(x)
        patch = obj_true[r : r + PROBE_SIZE, c : c + PROBE_SIZE]
        data.append(np.abs(np.fft.fft2(probe[0, 0] * patch, norm="ortho")) ** 2)

    oy, ox = np.mgrid[:OBJECT_SIZE, :OBJECT_SIZE]
    n_pos = pos_y.size
    return dict(
        diffraction_data=np.stack(data),
        object_data=(1 + 0.005 * ox) * np.exp(1j * (0.3 * oy + 0.2 * ox))[None],
        probe_data=np.concatenate([probe, probe * xx / PROBE_SIZE]),
        probe_position_y_px=pos_y,
        probe_position_x_px=pos_x,
        opr_mode_weights_data=np.column_stack([np.ones(n_pos), np.linspace(-0.2, 0.2, n_pos)]),
    )


def make_options(n_positions, batching):
    options = api.LSQMLOptions()
    recon = options.reconstructor_options
    recon.default_device = api.Devices.CPU
    recon.default_dtype = api.Dtypes.FLOAT64
    # The last random batch has four positions, including singleton chunks on three ranks.
    recon.batching_mode = batching
    recon.batch_size = 15 if batching == api.BatchingModes.RANDOM else n_positions // 2 + 1
    recon.exclude_measured_pixels_below = 0.5
    recon.random_seed = 0
    recon.allow_nondeterministic_algorithms = False
    recon.rescale_probe_intensity_in_first_epoch = False
    recon.single_slice_solve_obj_prb_step_size_jointly = False
    options.data_options.fft_shift = False
    options.object_options.pixel_size_m = 1e-6
    options.object_options.remove_object_probe_ambiguity.enabled = False
    options.probe_options.orthogonalize_incoherent_modes.enabled = False
    options.probe_options.orthogonalize_opr_modes.enabled = False
    options.probe_position_options.optimizable = True
    options.probe_position_options.correction_options.update_magnitude_limit = None
    options.probe_position_options.correction_options.clip_update_magnitude_by_mad = False
    options.opr_mode_weight_options.optimizable = True
    options.opr_mode_weight_options.optimize_intensity_variation = True
    return options


def run_one_epoch(batching):
    """Return the parameter updates, final parameters, and displayed epoch loss."""
    problem = make_problem()
    task = PtychographyTask(make_options(len(problem["diffraction_data"]), batching), **problem)

    def compared_state():
        return {
            "object": task.get_data_to_cpu("object", as_numpy=True),
            "probe": task.get_data_to_cpu("probe", as_numpy=True)[0],
            "eigenmode": task.get_data_to_cpu("probe", as_numpy=True)[1],
            "positions": task.get_data_to_cpu("probe_positions", as_numpy=True),
            "weights": task.get_data_to_cpu("opr_mode_weights", as_numpy=True)[:, 0],
            "eigenmode_weights": task.get_data_to_cpu("opr_mode_weights", as_numpy=True)[:, 1],
        }

    start = compared_state()
    task.run(1)
    end = compared_state()
    updates = {name: end[name] - start[name] for name in end}
    return updates, end, task.reconstructor.loss_tracker.table["loss"].item()


def check_distributed_epochs(rank, world_size, rendezvous, single_process_updates):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        for batching, (single, single_loss) in single_process_updates.items():
            distributed, end, loss = run_one_epoch(batching)
            assert loss == pytest.approx(single_loss, rel=1e-8)
            rank_zero_end = [end if rank == 0 else None]
            dist.broadcast_object_list(rank_zero_end, src=0)
            for name, value in end.items():
                case = f"{batching}, {name}, rank {rank} of {world_size}"
                np.testing.assert_array_equal(value, rank_zero_end[0][name], err_msg=case)
                reference_norm = np.linalg.norm(single[name])
                assert reference_norm > 0, f"{case}: single-process update was zero"
                rel = np.linalg.norm(distributed[name] - single[name]) / reference_norm
                assert rel < 1e-8, f"{case}: relative update difference {rel:.3g}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 3])
def test_distributed_epoch_updates(numerical_cpu, monkeypatch, tmp_path, world_size):
    # Each worker initializes its own CPU process group without a GPU launcher.
    for name in LAUNCH_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    batching_modes = (api.BatchingModes.RANDOM, api.BatchingModes.UNIFORM, api.BatchingModes.COMPACT)
    single = {}
    for mode in batching_modes:
        updates, _, loss = run_one_epoch(mode)
        single[mode] = updates, loss
    mp.spawn(
        check_distributed_epochs,
        args=(world_size, (tmp_path / "gloo").as_uri(), single),
        nprocs=world_size,
    )
