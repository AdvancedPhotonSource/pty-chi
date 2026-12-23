"""Performance benchmark for the BH (Bilinear Hessian) reconstructor on synthetic data.

Generates far-field ptychography data from a random phase object and a
Gaussian-apodized probe, then times BH reconstructions for several
optimization configurations (object / object+probe / object+probe+positions,
GD and CG).

Example: python tests/benchmark_bh.py --probe-size 128 --scan 40 40 --epochs 16
"""

import argparse
import time

import numpy as np
import torch

import ptychi.api as api
from ptychi.api.task import PtychographyTask
from ptychi.utils import get_suggested_object_size, get_default_complex_dtype


def make_data(probe_size, scan, step, seed=0):
    rng = np.random.default_rng(seed)
    ny, nx = scan
    yy, xx = np.meshgrid(np.arange(ny) * step, np.arange(nx) * step, indexing="ij")
    pos = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float64)
    pos += rng.uniform(-1, 1, pos.shape)  # break raster periodicity
    pos -= pos.mean(0)

    obj_shape = get_suggested_object_size(pos, (probe_size, probe_size), extra=20)
    # Smooth random phase object.
    noise = rng.standard_normal(obj_shape)
    f = np.fft.fft2(noise)
    ky = np.fft.fftfreq(obj_shape[0])[:, None]
    kx = np.fft.fftfreq(obj_shape[1])[None, :]
    f *= np.exp(-(ky**2 + kx**2) / (2 * 0.03**2))
    phase = np.real(np.fft.ifft2(f))
    phase = 1.0 * phase / np.abs(phase).max()
    obj = np.exp(1j * phase).astype(np.complex64)

    # Probe: Gaussian amplitude with a quadratic phase.
    c = np.arange(probe_size) - probe_size / 2
    r2 = c[:, None] ** 2 + c[None, :] ** 2
    probe = np.exp(-r2 / (2 * (probe_size / 6) ** 2)) * np.exp(1j * r2 * 1e-3)
    probe = probe.astype(np.complex64)

    # Integer-pixel forward model (positions are patch centers; origin at object center).
    origin = np.array(obj_shape) / 2
    data = np.empty((len(pos), probe_size, probe_size), np.float32)
    for i, p in enumerate(pos):
        y0, x0 = np.round(p + origin - probe_size / 2).astype(int)
        psi = probe * obj[y0 : y0 + probe_size, x0 : x0 + probe_size]
        data[i] = np.abs(np.fft.fftshift(np.fft.fft2(psi, norm="ortho"))) ** 2
    pos_round = np.round(pos)
    return data, probe[None, None], pos_round


SAVE_ON_DEVICE = False
SHIFT_OPERATOR = "auto"

CONFIGS = {
    "obj_gd": dict(method="GD", probe=False, pos=False),
    "obj_probe_gd": dict(method="GD", probe=True, pos=False),
    "obj_probe_pos_gd": dict(method="GD", probe=True, pos=True),
    "obj_cg": dict(method="CG", probe=False, pos=False),
    "obj_probe_cg": dict(method="CG", probe=True, pos=False),
    "obj_probe_pos_cg": dict(method="CG", probe=True, pos=True),
}


def run_one(cfg, data, probe, pos, batch_size, epochs, pos_jitter, seed=1):
    rng = np.random.default_rng(seed)
    pos_init = pos + (rng.uniform(-pos_jitter, pos_jitter, pos.shape) if cfg["pos"] else 0)

    options = api.BHOptions()
    object_data = torch.ones(
        [1, *get_suggested_object_size(pos_init, probe.shape[-2:], extra=100)],
        dtype=get_default_complex_dtype(),
    )
    options.object_options.pixel_size_m = 1e-8
    options.object_options.optimizable = True
    options.probe_options.optimizable = cfg["probe"]
    options.probe_options.rho = 0.1
    options.probe_position_options.optimizable = cfg["pos"]
    options.probe_position_options.rho = 2
    r = options.reconstructor_options
    r.method = cfg["method"]
    r.batch_size = batch_size if cfg["method"] == "GD" else len(data)
    r.num_epochs = epochs
    r.allow_nondeterministic_algorithms = False
    r.use_double_precision_for_fft = False
    r.forward_model_options.pad_for_shift = 4
    r.forward_model_options.shift_operator = api.ShiftOperators(SHIFT_OPERATOR)
    r.default_device = api.Devices.GPU if torch.cuda.is_available() else api.Devices.CPU
    r.displayed_loss_function = api.LossFunctions.MSE_SQRT
    options.data_options.save_data_on_device = SAVE_ON_DEVICE

    task = PtychographyTask(
        options,
        diffraction_data=torch.from_numpy(data),
        object_data=object_data,
        probe_data=torch.from_numpy(probe),
        probe_position_x_px=torch.from_numpy(pos_init[:, 1]),
        probe_position_y_px=torch.from_numpy(pos_init[:, 0]),
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    task.run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    table = task.reconstructor.loss_tracker.table
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
    out = dict(
        time_s=dt,
        s_per_epoch=dt / epochs,
        loss_first=float(table.loss.iloc[0]),
        loss_last=float(table.loss.iloc[-1]),
        peak_gib=peak,
    )
    del task
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe-size", type=int, default=128)
    p.add_argument("--scan", type=int, nargs=2, default=[40, 40])
    p.add_argument("--step", type=float, default=20)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--pos-jitter", type=float, default=2.0)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--save-data-on-device", action="store_true")
    p.add_argument("--shift-operator", default="auto", choices=["auto", "patch", "full_object"])
    args = p.parse_args()
    global SAVE_ON_DEVICE, SHIFT_OPERATOR
    SAVE_ON_DEVICE = args.save_data_on_device
    SHIFT_OPERATOR = args.shift_operator

    print(f"save_data_on_device={SAVE_ON_DEVICE}")
    print(f"torch {torch.__version__}, device: "
          f"{torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}")
    t0 = time.perf_counter()
    data, probe, pos = make_data(args.probe_size, args.scan, args.step)
    print(f"data: {data.shape[0]} patterns of {data.shape[1:]} "
          f"(generated in {time.perf_counter() - t0:.1f} s)")

    if not args.no_warmup:
        run_one(CONFIGS[args.configs[0]], data, probe, pos, args.batch_size, 1, args.pos_jitter)

    rows = []
    for name in args.configs:
        try:
            res = run_one(CONFIGS[name], data, probe, pos, args.batch_size, args.epochs,
                          args.pos_jitter)
        except torch.OutOfMemoryError:
            print(f"{name}: out of GPU memory", flush=True)
            torch.cuda.empty_cache()
            nan = float("nan")
            res = dict(time_s=nan, s_per_epoch=nan, loss_first=nan, loss_last=nan, peak_gib=nan)
        rows.append((name, res))
        print(f"{name}: {res}", flush=True)

    print(f"\n{'config':<20}{'total s':>10}{'s/epoch':>10}{'loss0':>12}{'lossN':>12}{'peak GiB':>10}")
    for name, r in rows:
        print(f"{name:<20}{r['time_s']:>10.2f}{r['s_per_epoch']:>10.3f}"
              f"{r['loss_first']:>12.4g}{r['loss_last']:>12.4g}{r['peak_gib']:>10.2f}")


if __name__ == "__main__":
    main()
