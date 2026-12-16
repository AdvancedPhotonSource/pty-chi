"""One LSQML epoch split over two NCCL ranks must give the updates of one rank, in random,
uniform and compact batching.

The problem is built so that every per-position quantity is independent of which positions
share a rank: the initial object is a unit-magnitude phase ramp and the positions are integers,
so the position-correction denominators (normalized by their batch maximum) are equal; the
object and probe step sizes are solved separately (the joint solve damps with a batch mean);
and the probe has a single OPR mode whose intensity variation is optimized (each rank would
normalize its own eigenmode update, and the eigenmode-weight update damps with a batch mean).
"""

import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import ptychi.api as api
from ptychi.api.task import PtychographyTask

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="two CUDA devices are required for NCCL"
)

PROBE_SIZE = 32
OBJECT_SIZE = 128
GRID = np.arange(-24, 25, 8)
LAUNCH_VARIABLES = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")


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
        object_data=np.exp(1j * (0.3 * oy + 0.2 * ox))[None].astype(np.complex128),
        probe_data=probe.astype(np.complex128),
        probe_position_y_px=pos_y,
        probe_position_x_px=pos_x,
        opr_mode_weights_data=np.ones((n_pos, 1)),
    )


def make_options(n_positions, batching):
    options = api.LSQMLOptions()
    recon = options.reconstructor_options
    recon.default_device = api.Devices.GPU
    recon.default_dtype = api.Dtypes.FLOAT64
    # Random: one minibatch. Uniform and compact: two minibatches, so later minibatches start
    # from earlier updates (uniform) or the epoch-end object update combines directions
    # accumulated over minibatches (compact).
    recon.batching_mode = batching
    recon.batch_size = n_positions if batching == api.BatchingModes.RANDOM else n_positions // 2 + 1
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


def run_one_epoch(rank, world_size, port, out_dir, batching=api.BatchingModes.RANDOM):
    for name in LAUNCH_VARIABLES:
        os.environ.pop(name, None)
    if world_size > 1:
        os.environ.update(
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
            RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank),
        )
    problem = make_problem()
    task = PtychographyTask(make_options(len(problem["diffraction_data"]), batching), **problem)

    def compared_state():
        return {
            "object": task.get_data_to_cpu("object", as_numpy=True),
            "probe": task.get_data_to_cpu("probe", as_numpy=True)[0],
            "positions": task.get_data_to_cpu("probe_positions", as_numpy=True),
            "weights": task.get_data_to_cpu("opr_mode_weights", as_numpy=True)[:, 0],
        }

    start = compared_state()
    task.run(1)
    if rank == 0:
        updates = {name: value - start[name] for name, value in compared_state().items()}
        np.savez(os.path.join(out_dir, f"ranks_{world_size}.npz"), **updates)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize(
    "batching", [api.BatchingModes.RANDOM, api.BatchingModes.UNIFORM, api.BatchingModes.COMPACT]
)
def test_two_ranks_reproduce_single_rank_epoch_updates(tmp_path, batching):
    for world_size in (1, 2):
        mp.spawn(run_one_epoch, args=(world_size, free_port(), str(tmp_path), batching), nprocs=world_size)
    one, two = (np.load(tmp_path / f"ranks_{n}.npz") for n in (1, 2))
    for name in ("object", "probe", "positions", "weights"):
        assert np.linalg.norm(one[name]) > 0, f"{name} was not updated"
        rel = np.linalg.norm(two[name] - one[name]) / np.linalg.norm(one[name])
        # In uniform batching the second minibatch sees an updated object, so the position
        # denominators differ and each rank normalizes by the maximum over its own positions
        # (about 1% here); a 1/N error would show as 50%.
        tol = 5e-2 if name == "positions" and batching == api.BatchingModes.UNIFORM else 1e-8
        assert rel < tol, f"{name}: two-rank update differs from one-rank update by {rel:.3g}"
