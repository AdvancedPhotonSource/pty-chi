"""One LSQML epoch split over mock ranks must give the updates of a single process, in random,
uniform and compact batching.

No process group or GPU is needed. `MockRanks` replaces the `torch.distributed` calls with
in-process collectives and runs one task per rank, one rank at a time: a rank runs until its
next collective, then hands over to the next rank, and the last rank to arrive computes the
result for all of them.

The problem is built so that every per-position quantity is independent of which positions
share a rank: the initial object is a unit-magnitude phase ramp and the positions are integers,
so the position-correction denominators (normalized by their batch maximum) are equal; the
object and probe step sizes are solved separately (the joint solve damps with a batch mean);
and the probe has a single OPR mode whose intensity variation is optimized (each rank would
normalize its own eigenmode update, and the eigenmode-weight update damps with a batch mean).
"""

import copy
import random
import threading
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

import ptychi.api as api
from ptychi.api.task import PtychographyTask, logger as task_logger

PROBE_SIZE = 32
OBJECT_SIZE = 128
GRID = np.arange(-24, 25, 8)
LAUNCH_VARIABLES = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "GROUP_RANK", "ROLE_RANK", "LOCAL_WORLD_SIZE")


class MockRanks:
    """Run one function per mock rank, one rank at a time, with in-process collectives.

    Each rank runs in its own thread, but only the rank holding the turn runs. At a collective,
    a rank passes the turn to the next rank; the last rank computes the result into every rank's
    tensor and passes the turn to rank 0, which continues to its next collective. Each rank keeps
    its own random-number state, as separate processes would.
    """

    REDUCTIONS = {
        dist.ReduceOp.SUM: lambda t: t.sum(0),
        dist.ReduceOp.AVG: lambda t: t.sum(0) / len(t),
        dist.ReduceOp.MAX: lambda t: t.amax(0),
        dist.ReduceOp.MIN: lambda t: t.amin(0),
    }

    def __init__(self, world_size, timeout=120):
        self.world_size = world_size
        self.timeout = timeout
        self._local = threading.local()
        self._cond = threading.Condition()
        self._turn = 0
        self._arrivals = []
        self._finished = set()
        self._error = None
        self._rng_states = [None] * world_size

    def run(self, fn):
        """Return `[fn(0), ..., fn(world_size - 1)]`, each run as rank `rank`."""
        initial_rng_state = self._get_rng_state()
        self._rng_states = [initial_rng_state] * self.world_size
        results = [None] * self.world_size
        threads = [
            threading.Thread(target=self._run_rank, args=(fn, rank, results), daemon=True)
            for rank in range(self.world_size)
        ]
        collectives = dict(
            get_rank=lambda group=None: self._local.rank,
            get_world_size=lambda group=None: self.world_size,
            is_initialized=lambda: True,
            all_reduce=self.all_reduce,
            broadcast=self.broadcast,
            broadcast_object_list=self.broadcast_object_list,
            barrier=self.barrier,
        )
        with patch.multiple(dist, **collectives):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(self.timeout * 10)
        self._set_rng_state(initial_rng_state)
        if self._error is not None:
            raise self._error
        assert not any(thread.is_alive() for thread in threads), "mock ranks did not finish"
        return results

    def all_reduce(self, tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        def reduce(tensors):
            result = self.REDUCTIONS[op](torch.stack([t.clone() for t in tensors]))
            for t in tensors:
                t.copy_(result)

        self._collective(("all_reduce", op, tuple(tensor.shape), tensor.dtype), tensor, reduce)

    def broadcast(self, tensor, src, group=None, async_op=False):
        def broadcast(tensors):
            for t in tensors:
                t.copy_(tensors[src])

        self._collective(("broadcast", src, tuple(tensor.shape), tensor.dtype), tensor, broadcast)

    def broadcast_object_list(self, object_list, src=0, group=None, device=None):
        def broadcast(lists):
            for objects in lists:
                objects[:] = copy.deepcopy(lists[src])

        self._collective(("broadcast_object_list", src, len(object_list)), object_list, broadcast)

    def barrier(self, group=None, async_op=False, device_ids=None):
        self._collective(("barrier",), None, lambda _: None)

    def _run_rank(self, fn, rank, results):
        self._local.rank = rank
        try:
            with self._cond:
                self._wait_for_turn(rank)
            results[rank] = fn(rank)
            with self._cond:
                if self._arrivals:
                    raise RuntimeError(f"rank {rank} finished while other ranks wait at a collective")
                self._finished.add(rank)
                self._pass_turn(rank, (rank + 1) % self.world_size)
        except BaseException as e:
            with self._cond:
                if self._error is None:
                    self._error = e
                self._cond.notify_all()

    def _collective(self, signature, payload, compute):
        rank = self._local.rank
        with self._cond:
            if self._finished:
                raise RuntimeError(f"rank {rank} reached {signature[0]} after other ranks finished")
            self._arrivals.append((signature, payload))
            if len(self._arrivals) < self.world_size:
                self._pass_turn(rank, rank + 1)
            else:
                signatures = [s for s, _ in self._arrivals]
                if any(s != signatures[0] for s in signatures):
                    raise RuntimeError(f"ranks called mismatched collectives: {signatures}")
                compute([p for _, p in self._arrivals])
                self._arrivals = []
                self._pass_turn(rank, 0)
            self._wait_for_turn(rank)

    def _pass_turn(self, rank, next_rank):
        self._rng_states[rank] = self._get_rng_state()
        self._turn = next_rank
        self._cond.notify_all()

    def _wait_for_turn(self, rank):
        if not self._cond.wait_for(lambda: self._turn == rank or self._error, self.timeout):
            raise TimeoutError(f"rank {rank} waited more than {self.timeout} s for its turn")
        if self._error is not None:
            raise RuntimeError("another mock rank failed")
        self._set_rng_state(self._rng_states[rank])

    @staticmethod
    def _get_rng_state():
        return torch.get_rng_state(), np.random.get_state(), random.getstate()

    @staticmethod
    def _set_rng_state(state):
        torch_state, numpy_state, python_state = state
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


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
    recon.default_device = api.Devices.CPU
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


def run_one_epoch(batching):
    """Return the updates of one epoch, and the parameters after it."""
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
    end = compared_state()
    return {name: end[name] - start[name] for name in end}, end


@pytest.fixture
def restore_global_state(monkeypatch):
    for name in LAUNCH_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    dtype, level = torch.get_default_dtype(), task_logger.level
    yield
    # Every task sets the default dtype, and tasks on ranks other than 0 silence the logger.
    torch.set_default_dtype(dtype)
    task_logger.setLevel(level)


@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize(
    "batching", [api.BatchingModes.RANDOM, api.BatchingModes.UNIFORM, api.BatchingModes.COMPACT]
)
def test_mock_ranks_reproduce_single_process_epoch_updates(restore_global_state, batching, world_size):
    single, _ = run_one_epoch(batching)
    ranks = MockRanks(world_size).run(lambda rank: run_one_epoch(batching))

    # The parameters are broadcast from rank 0 at the end of the epoch.
    for rank in range(1, world_size):
        for name, value in ranks[rank][1].items():
            np.testing.assert_array_equal(value, ranks[0][1][name], err_msg=f"{name} on rank {rank}")

    distributed = ranks[0][0]
    for name in ("object", "probe", "positions", "weights"):
        assert np.linalg.norm(single[name]) > 0, f"{name} was not updated"
        rel = np.linalg.norm(distributed[name] - single[name]) / np.linalg.norm(single[name])
        # In uniform batching the second minibatch sees an updated object, so the position
        # denominators differ and each rank normalizes by the maximum over its own positions
        # (see the TODO in `position_correction.py`): 4% with 2 ranks and 8% with 3 here,
        # where a 1/N error would show as 50% and 67%.
        tol = 0.15 if name == "positions" and batching == api.BatchingModes.UNIFORM else 1e-8
        assert rel < tol, f"{name}: {world_size}-rank update differs from single-process update by {rel:.3g}"
