# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

import logging
import math
from functools import cached_property
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

import ptychi.image_proc as image_proc
from ptychi.api.enums import NearFieldPropagators
from ptychi.api.options.workflow import ProgressiveResolutionWorkflowOptions
from ptychi.api.task import PtychographyTask
from ptychi.forward_models import (
    describe_near_field_undersampling,
    format_sampling_numbers,
    get_implicit_near_field_propagator_warning,
    resolve_near_field_propagator,
)
from ptychi.propagate import FresnelTransformPropagator, WavefieldPropagatorParameters
from ptychi.workflows.base import BaseWorkflow

logger = logging.getLogger(__name__)


class ProgressiveResolutionWorkflow(BaseWorkflow):
    """Reconstruct diffraction data from coarse to full spatial resolution."""

    workflow_options: ProgressiveResolutionWorkflowOptions

    def run(self) -> None:
        if self.tasks:
            raise RuntimeError("This progressive-resolution workflow has already been run.")
        if not isinstance(self.workflow_options, ProgressiveResolutionWorkflowOptions):
            raise TypeError(
                "`workflow_options` must be a ProgressiveResolutionWorkflowOptions instance."
            )

        self._validate_spatial_shapes()
        self._validate_simulated_intensity_binning()
        self._validate_fresnel_transform_levels()
        self._check_fresnel_transform_sampling()
        self._completed = False
        for i_level in range(self.workflow_options.num_resolution_levels):
            factor = self._get_downsampling_factor(i_level)
            level_data = self._build_level_data(i_level=i_level, factor=factor)
            level_options = self._copy_task_options()
            level_options.reconstructor_options.num_epochs = (
                self.workflow_options.num_epochs_all_levels[i_level]
            )
            level_options.object_options.pixel_size_m = (
                self.task_options.object_options.pixel_size_m * factor
            )
            if self.task_options.probe_options.pixel_size_m is not None:
                level_options.probe_options.pixel_size_m = (
                    self.task_options.probe_options.pixel_size_m * factor
                )
            if self._near_field_propagator is not None:
                forward_model_options = level_options.reconstructor_options.forward_model_options
                forward_model_options.near_field_propagator = self._near_field_propagator

            task = PtychographyTask(
                level_options,
                *self._task_args,
                diffraction_data=self._build_level_diffraction_data(factor),
                object_data=level_data["object_data"],
                probe_data=level_data["probe_data"],
                probe_position_x_px=level_data["probe_position_x_px"],
                probe_position_y_px=level_data["probe_position_y_px"],
                opr_mode_weights_data=level_data["opr_mode_weights_data"],
                valid_pixel_mask=self._build_level_valid_pixel_mask(factor),
                **self._task_kwargs,
            )
            self.tasks.append(task)
            try:
                task.run()
            finally:
                task.set_large_tensor_device("cpu")

        self._completed = True

    def get_full_resolution_task(self) -> PtychographyTask:
        """Return the completed task for the full-resolution level."""
        if not getattr(self, "_completed", False):
            raise RuntimeError(
                "The full-resolution task is not available until the workflow completes."
            )
        return self.tasks[-1]

    def _validate_spatial_shapes(self) -> None:
        expected_ndim = {
            "diffraction_data": 3,
            "object_data": 3,
            "probe_data": 4,
        }
        for name, ndim in expected_ndim.items():
            if getattr(self, name).ndim != ndim:
                raise ValueError(f"`{name}` must be {ndim}D.")

        if self.valid_pixel_mask is not None:
            if self.valid_pixel_mask.ndim != 2:
                raise ValueError("`valid_pixel_mask` must be a 2D boolean mask.")
            if tuple(self.valid_pixel_mask.shape) != tuple(self.diffraction_data.shape[-2:]):
                raise ValueError(
                    "`valid_pixel_mask.shape` must match the diffraction pattern shape."
                )

    def _validate_simulated_intensity_binning(self) -> None:
        """Check that the probe bins onto the diffraction patterns at every level.

        The probe and the diffraction patterns are rounded independently at each level,
        so a configuration that is valid at full resolution can be invalid at a coarser
        level. Checking all levels up front fails before any reconstruction runs.
        """
        binning = (
            self.task_options.reconstructor_options.forward_model_options
            .simulated_intensity_binning_factor
        )
        if binning == 1:
            return
        num_levels = self.workflow_options.num_resolution_levels
        for i_level in range(num_levels):
            factor = self._get_downsampling_factor(i_level)
            probe_shape = self._target_spatial_shape(self.probe_data, factor)
            pattern_shape = self._target_spatial_shape(self.diffraction_data, factor)
            level = (
                f"At progressive-resolution level {i_level + 1} of {num_levels} (downsampling "
                f"factor {factor}), the probe shape is {probe_shape} and the diffraction "
                f"pattern shape is {pattern_shape}"
            )
            if probe_shape[0] % binning or probe_shape[1] % binning:
                raise ValueError(
                    f"{level}; the probe shape is not divisible by "
                    f"`simulated_intensity_binning_factor` ({binning})."
                )
            binned_shape = (probe_shape[0] // binning, probe_shape[1] // binning)
            if binned_shape[0] < pattern_shape[0] or binned_shape[1] < pattern_shape[1]:
                raise ValueError(
                    f"{level}; with `simulated_intensity_binning_factor` ({binning}) the "
                    f"probe bins to {binned_shape}, smaller than the diffraction patterns."
                )

    @cached_property
    def _near_field_propagator(self) -> Optional[NearFieldPropagators]:
        """The near-field propagator of every level, or None for far-field data.

        UNSELECTED is resolved once with the full-resolution geometry, so the deprecated
        automatic selection cannot switch propagators between levels.
        """
        if not math.isfinite(self.task_options.data_options.free_space_propagation_distance_m):
            return None
        forward_model_options = self.task_options.reconstructor_options.forward_model_options
        selected = forward_model_options.near_field_propagator
        parameters = self._get_propagator_parameters(factor=1)
        propagator = resolve_near_field_propagator(parameters, selected)
        if selected == NearFieldPropagators.UNSELECTED:
            logger.warning(
                get_implicit_near_field_propagator_warning(
                    parameters, propagator, forward_model_options.simulated_intensity_binning_factor
                )
            )
        return propagator

    @property
    def _crops_patterns(self) -> bool:
        """Whether coarse levels crop the patterns and keep the detector pitch: in the far
        field and with the Fresnel transform, which tie the pitch to the real-space window."""
        return self._near_field_propagator in (None, NearFieldPropagators.FRESNEL_TRANSFORM)

    def _get_propagator_parameters(self, factor: int) -> WavefieldPropagatorParameters:
        """Near-field propagator parameters at the level with the given downsampling factor,
        computed as the forward model will from the level's probe shape and pixel size."""
        options = self.task_options
        pixel_size_m = options.probe_options.pixel_size_m
        if pixel_size_m is None:
            pixel_size_m = options.object_options.pixel_size_m
        aspect_ratio = options.probe_options.pixel_size_aspect_ratio
        if aspect_ratio is None:
            aspect_ratio = options.object_options.pixel_size_aspect_ratio
        height_px, width_px = self._target_spatial_shape(self.probe_data, factor)
        return WavefieldPropagatorParameters.create_simple(
            wavelength_m=options.data_options.wavelength_m,
            width_px=width_px,
            height_px=height_px,
            pixel_width_m=pixel_size_m * factor,
            pixel_height_m=pixel_size_m * factor / aspect_ratio,
            propagation_distance_m=options.data_options.free_space_propagation_distance_m,
        )

    def _validate_fresnel_transform_levels(self) -> None:
        """Check, before any level runs, that every coarse Fresnel-transform level keeps the
        detector geometry of its cropped patterns.

        A Fresnel-transform level crops the patterns, so its forward model must keep the
        simulated detector pitch and the position of the detector pixels relative to the
        optical axis. Along each axis of a probe of ``N`` pixels, at downsampling factor
        ``f`` and ``simulated_intensity_binning_factor`` ``U``:

        - The pitch is ``wavelength * abs(z) / (N * dx)``. The level's ``N / f`` pixels of
          size ``f * dx`` keep it only if ``f`` divides ``N``; a rounded grid spans another
          window.
        - The Fresnel transform maps wave-grid pixel ``N // 2`` to the optical axis, and
          binning sums blocks of ``U`` pixels from the first, so the optical axis falls on
          simulated pixel ``(N // 2) % U`` of its detector pixel. A level that moves it
          offsets its detector pixels from the cropped ones by a fraction of a pixel. For
          ``U >= 2``, keeping it requires an even number of binned pixels at the level.
        """
        if self._near_field_propagator != NearFieldPropagators.FRESNEL_TRANSFORM:
            return
        binning = (
            self.task_options.reconstructor_options.forward_model_options
            .simulated_intensity_binning_factor
        )
        num_levels = self.workflow_options.num_resolution_levels
        coarsest_factor = self._get_downsampling_factor(0)
        divisor = coarsest_factor if binning == 1 else 2 * binning * coarsest_factor
        remedy = f"Use fewer levels, or a probe shape divisible by {divisor}."
        for i_level in range(num_levels - 1):
            factor = self._get_downsampling_factor(i_level)
            level_shape = self._target_spatial_shape(self.probe_data, factor)
            for axis, n_full, n_level in zip("yx", self.probe_data.shape[-2:], level_shape):
                level = (
                    f"At progressive-resolution level {i_level + 1} of {num_levels} "
                    f"(downsampling factor {factor}), the FRESNEL_TRANSFORM probe has "
                    f"{n_level} pixels along {axis}"
                )
                if n_full % factor:
                    raise ValueError(
                        f"{level}, rounded from {n_full}. Its wave grid then spans "
                        f"{n_level * factor} full-resolution pixels instead of {n_full}, so it "
                        f"simulates the detector at {n_full}/{n_level * factor} of the pitch "
                        f"of its cropped patterns. {remedy}"
                    )
                offset_full = (n_full // 2) % binning
                offset_level = (n_level // 2) % binning
                if offset_level != offset_full:
                    raise ValueError(
                        f"{level}, which bin to {n_level // binning} with "
                        f"`simulated_intensity_binning_factor` {binning}. Its central detector "
                        f"pixel then sums the simulated pixels {-offset_level} to "
                        f"{binning - 1 - offset_level} from the optical axis, while at full "
                        f"resolution ({n_full} pixels) it sums {-offset_full} to "
                        f"{binning - 1 - offset_full}, so the level's detector pixels are "
                        f"offset by {abs(offset_level - offset_full)}/{binning} of a pixel "
                        f"from its cropped patterns. {remedy}"
                    )

    def _check_fresnel_transform_sampling(self) -> None:
        """Warn once, before any level runs, about Fresnel-transform levels with a sampling
        number below 1.

        A Fresnel-transform level crops the detector, which keeps the detector pitch and the
        real-space window, so its pixel size grows with the downsampling factor f and its
        sampling number ``N * q**2 / (wavelength * abs(z))`` shrinks by f. The level is
        sampled only while f is at most the full-resolution sampling number, which is the
        simulated detector pitch divided by the pixel size; this is exact because
        :meth:`_validate_fresnel_transform_levels` requires f to divide the probe shape. The
        forward model reports the full-resolution level itself.
        """
        if self._near_field_propagator != NearFieldPropagators.FRESNEL_TRANSFORM:
            return
        undersampled = {}
        for i_level in range(self.workflow_options.num_resolution_levels - 1):
            factor = self._get_downsampling_factor(i_level)
            axes = FresnelTransformPropagator.get_undersampled_axes(
                self._get_propagator_parameters(factor)
            )
            if axes:
                undersampled[factor] = axes
        if not undersampled:
            return
        levels = "; ".join(
            f"{format_sampling_numbers(axes)} at downsampling factor {factor}"
            for factor, axes in undersampled.items()
        )
        logger.warning(
            "The FRESNEL_TRANSFORM sampling number S = N * q**2 / (wavelength * abs(distance)), "
            "with the level's wave grid of N pixels and the simulated detector pitch q, is "
            f"below 1 at coarse progressive-resolution levels: {levels}. Each level crops the "
            "detector, which keeps q and divides S by the downsampling factor. "
            f"{describe_near_field_undersampling(NearFieldPropagators.FRESNEL_TRANSFORM)} Use "
            "fewer levels, or a larger wave grid with a smaller pixel size (see "
            "`ptychi.utils.get_suggested_wave_grid_size`)."
        )

    def _get_downsampling_factor(self, i_level: int) -> int:
        return 2 ** (self.workflow_options.num_resolution_levels - 1 - i_level)

    def _build_level_data(self, i_level: int, factor: int) -> dict[str, Tensor | None]:
        object_target = self._target_spatial_shape(self.object_data, factor)
        probe_target = self._target_spatial_shape(self.probe_data, factor)
        probe_offset = self._get_fresnel_transform_offset(factor)
        object_offset = self._get_object_offset_px(factor)
        if i_level == 0:
            return {
                "object_data": self._resize_spatial_data(
                    self.object_data, object_target, output_offset=object_offset
                ),
                "probe_data": self._resize_probe(
                    self.probe_data, probe_target, output_offset=probe_offset
                ),
                "probe_position_x_px": self.probe_position_x_px / factor,
                "probe_position_y_px": self.probe_position_y_px / factor,
                "opr_mode_weights_data": (
                    None
                    if self.opr_mode_weights_data is None
                    else self.opr_mode_weights_data.clone()
                ),
            }

        previous_task = self.tasks[-1]
        previous_positions = self._get_task_tensor(previous_task, "probe_positions")
        previous_factor = factor * 2
        position_scale = previous_factor / factor
        return {
            "object_data": self._resize_spatial_data(
                self._get_task_tensor(previous_task, "object"),
                object_target,
                input_offset=self._get_object_offset_px(previous_factor),
                output_offset=object_offset,
            ),
            "probe_data": self._resize_probe(
                self._get_task_tensor(previous_task, "probe"),
                probe_target,
                input_offset=self._get_fresnel_transform_offset(previous_factor),
                output_offset=probe_offset,
            ),
            "probe_position_x_px": previous_positions[:, 1] * position_scale,
            "probe_position_y_px": previous_positions[:, 0] * position_scale,
            "opr_mode_weights_data": self._get_task_tensor(
                previous_task, "opr_mode_weights"
            ),
        }

    @staticmethod
    def _get_task_tensor(
        task: PtychographyTask,
        name: Literal["object", "probe", "probe_positions", "opr_mode_weights"],
    ) -> Tensor:
        data = task.get_data_to_cpu(name)
        if not isinstance(data, Tensor):
            raise TypeError(f"Expected tensor data for `{name}`.")
        return data.detach().cpu().clone()

    @staticmethod
    def _target_spatial_shape(data: Tensor, factor: int) -> tuple[int, int]:
        height, width = data.shape[-2:]
        return (
            max(1, math.floor(height / factor + 0.5)),
            max(1, math.floor(width / factor + 0.5)),
        )

    def _get_fresnel_transform_offset(self, factor: int) -> tuple[float, float]:
        """Shift of a Fresnel-transform level's probe, in its pixels (y, x), that keeps the
        level registered with its cropped patterns.

        The Fresnel transform maps wave-grid pixel ``N // 2`` to the detector center, half a
        pixel from the grid center that resizing preserves when ``N`` is even. In meters
        that half pixel grows with the pixel size, so at a coarse level the detector center
        would see a different point than at full resolution. Shifting the probe and the
        object (:meth:`_get_object_offset_px`) by this amount restores the full-resolution
        registration; the next level undoes it when it resizes them. The positions are
        unchanged, since a sub-pixel position change can move the probe rather than the
        object. Zero for other propagators, whose patterns are resized like the probe, and
        at full resolution.
        """
        if factor == 1 or self._near_field_propagator != NearFieldPropagators.FRESNEL_TRANSFORM:
            return 0.0, 0.0
        level_shape = self._target_spatial_shape(self.probe_data, factor)
        full_shape = self.probe_data.shape[-2:]
        return tuple(
            (n_level // 2 - (n_level - 1) / 2) - (n_full // 2 - (n_full - 1) / 2) / factor
            for n_level, n_full in zip(level_shape, full_shape)
        )

    def _get_object_offset_px(self, factor: int) -> tuple[float, float]:
        """The probe offset of :meth:`_get_fresnel_transform_offset` in object pixels (y, x)."""
        offset_y, offset_x = self._get_fresnel_transform_offset(factor)
        if offset_y == 0 and offset_x == 0:
            return 0.0, 0.0
        options = self.task_options
        object_width = options.object_options.pixel_size_m
        object_height = object_width / options.object_options.pixel_size_aspect_ratio
        probe_width = options.probe_options.pixel_size_m
        if probe_width is None:
            probe_width = object_width
        probe_aspect_ratio = options.probe_options.pixel_size_aspect_ratio
        if probe_aspect_ratio is None:
            probe_aspect_ratio = options.object_options.pixel_size_aspect_ratio
        probe_height = probe_width / probe_aspect_ratio
        return offset_y * probe_height / object_height, offset_x * probe_width / object_width

    def _resize_probe(
        self,
        probe: Tensor,
        size: tuple[int, int],
        input_offset: tuple[float, float] = (0.0, 0.0),
        output_offset: tuple[float, float] = (0.0, 0.0),
    ) -> Tensor:
        """Resize probe modes and match the count scale of the level's diffraction data.

        A far-field or Fresnel-transform crop keeps the counts in each retained detector
        pixel. Both transforms conserve the count, so a uniform probe of amplitude a on P
        pixels gives P * |a|² counts. Scale the interpolated amplitude by sqrt(P_in / P_out)
        using the actual, rounded grid sizes. Interpolation can still attenuate fine detail.
        Angular-spectrum levels resize their patterns like the probe and need no scale. The
        offsets are those of :meth:`_resize_spatial_data`.
        """
        resized = self._resize_spatial_data(probe, size, input_offset, output_offset)
        if self._crops_patterns and probe.shape[-2:] != size:
            resized.mul_(math.sqrt(math.prod(probe.shape[-2:]) / math.prod(size)))
        return resized

    @staticmethod
    def _resize_spatial_data(
        data: Tensor,
        size: tuple[int, int],
        input_offset: tuple[float, float] = (0.0, 0.0),
        output_offset: tuple[float, float] = (0.0, 0.0),
    ) -> Tensor:
        """Resize the last two dimensions with bilinear interpolation.

        Without offsets, the array extents are aligned (``align_corners=False``). Offsets in
        input and output pixels shift that alignment: output pixel ``i`` samples the input
        at ``(i - output_offset + 0.5) * n_in / n_out - 0.5 + input_offset``, clamped to
        the edges.
        """
        if any(input_offset) or any(output_offset):
            return ProgressiveResolutionWorkflow._resample_spatial_data(
                data, size, input_offset, output_offset
            )
        if tuple(data.shape[-2:]) == size:
            return data.detach().cpu().clone()

        leading_shape = data.shape[:-2]
        flattened = data.detach().cpu().reshape(-1, 1, *data.shape[-2:])
        if flattened.is_complex():
            resized = F.interpolate(
                flattened.real, size=size, mode="bilinear", align_corners=False
            ) + 1j * F.interpolate(
                flattened.imag, size=size, mode="bilinear", align_corners=False
            )
        else:
            if not flattened.is_floating_point():
                flattened = flattened.to(torch.get_default_dtype())
            resized = F.interpolate(
                flattened, size=size, mode="bilinear", align_corners=False
            )
        return resized.reshape(*leading_shape, *size)

    @staticmethod
    def _resample_spatial_data(
        data: Tensor,
        size: tuple[int, int],
        input_offset: tuple[float, float],
        output_offset: tuple[float, float],
    ) -> Tensor:
        """:meth:`_resize_spatial_data` with offsets, through ``grid_sample``."""
        leading_shape = data.shape[:-2]
        flattened = data.detach().cpu().reshape(-1, 1, *data.shape[-2:])
        if not flattened.is_complex() and not flattened.is_floating_point():
            flattened = flattened.to(torch.get_default_dtype())
        # Normalized grid_sample coordinates (align_corners=False), listed as (y, x).
        coordinates = []
        for n_in, n_out, offset_in, offset_out in zip(
            data.shape[-2:], size, input_offset, output_offset
        ):
            index = torch.arange(n_out, dtype=torch.float64, device=flattened.device)
            source = (index - offset_out + 0.5) * (n_in / n_out) - 0.5 + offset_in
            coordinates.append((2 * source + 1) / n_in - 1)
        grid_y, grid_x = torch.meshgrid(*coordinates, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1)[None].expand(flattened.shape[0], -1, -1, -1)

        def sample(real: Tensor) -> Tensor:
            return F.grid_sample(
                real, grid.to(real.dtype), mode="bilinear", padding_mode="border",
                align_corners=False,
            )

        if flattened.is_complex():
            resized = sample(flattened.real) + 1j * sample(flattened.imag)
        else:
            resized = sample(flattened)
        return resized.reshape(*leading_shape, *size)

    def _crop_reciprocal_data(self, data: Tensor, factor: int) -> Tensor:
        target_size = self._target_spatial_shape(data, factor)
        if not self.task_options.data_options.fft_shift:
            data = torch.fft.ifftshift(data, dim=(-2, -1))
            data = image_proc.central_crop(data, target_size)
            data = torch.fft.fftshift(data, dim=(-2, -1))
        else:
            data = image_proc.central_crop(data, target_size)
        return data.clone()

    def _crop_detector_data(self, data: Tensor, factor: int) -> Tensor:
        """Crop near-field data about the detector center, for Fresnel-transform levels.

        Like the far-field Fourier transform, the Fresnel transform ties the detector pitch
        to the real-space window, so a coarse level keeps the pitch and crops the detector.
        The crop matches the forward model's near-field detector crop:
        ``image_proc.central_crop`` in the order the dataset stores the data.
        """
        target_size = self._target_spatial_shape(data, factor)
        if not self.task_options.data_options.fft_shift:
            return image_proc.central_crop(data, target_size).clone()
        # The dataset FFT-shifts the supplied data, so crop in that order and shift back.
        data = image_proc.central_crop(torch.fft.fftshift(data, dim=(-2, -1)), target_size)
        return torch.fft.ifftshift(data, dim=(-2, -1)).clone()

    def _build_level_diffraction_data(self, factor: int) -> Tensor:
        if not math.isfinite(
            self.task_options.data_options.free_space_propagation_distance_m
        ):
            return self._crop_reciprocal_data(self.diffraction_data, factor)
        if self._near_field_propagator == NearFieldPropagators.FRESNEL_TRANSFORM:
            return self._crop_detector_data(self.diffraction_data, factor)
        target_size = self._target_spatial_shape(self.diffraction_data, factor)
        return self._resize_spatial_data(self.diffraction_data, target_size)

    def _build_level_valid_pixel_mask(self, factor: int) -> Tensor | None:
        if self.valid_pixel_mask is None:
            return None
        if not math.isfinite(
            self.task_options.data_options.free_space_propagation_distance_m
        ):
            return self._crop_reciprocal_data(self.valid_pixel_mask, factor)
        if self._near_field_propagator == NearFieldPropagators.FRESNEL_TRANSFORM:
            return self._crop_detector_data(self.valid_pixel_mask, factor)

        target_size = self._target_spatial_shape(self.valid_pixel_mask, factor)
        if tuple(self.valid_pixel_mask.shape[-2:]) == target_size:
            return self.valid_pixel_mask.clone()
        resized = F.interpolate(
            self.valid_pixel_mask[None, None].to(torch.float32),
            size=target_size,
            mode="nearest",
        )
        return resized[0, 0].to(torch.bool)
