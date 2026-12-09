# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

import logging
import dataclasses
from typing import Optional, TYPE_CHECKING
import torch
from torch import Tensor
from torch.nn import ModuleList

import ptychi.data_structures.object
import ptychi.data_structures.probe
from ptychi.propagate import (
    WavefieldPropagatorParameters,
    AngularSpectrumPropagator,
    FourierPropagator,
    FresnelTransformPropagator
)
from ptychi.metrics import MSELossOfSqrt, validate_predicted_intensity
import ptychi.image_proc as ip
from ptychi.api.enums import NearFieldPropagators, ShiftOperators
from ptychi.timing.timer_utils import timer
from ptychi.utils import move_nested_tensors_to_device, get_constrained_pixel_mask

if TYPE_CHECKING:
    import ptychi.data_structures.parameter_group
    import ptychi.data_structures.base as dsbase
    
logger = logging.getLogger(__name__)

NEAR_FIELD_PROPAGATOR_CLASSES = {
    NearFieldPropagators.ANGULAR_SPECTRUM: AngularSpectrumPropagator,
    NearFieldPropagators.FRESNEL_TRANSFORM: FresnelTransformPropagator,
}

NEAR_FIELD_PROPAGATOR_CHOICE = (
    "Choose ANGULAR_SPECTRUM if the pixel size is the detector pitch divided by "
    "`simulated_intensity_binning_factor` U, or FRESNEL_TRANSFORM if it is "
    "U * wavelength * abs(distance) / (N * detector pitch) on a wave grid of N pixels. "
    "For a new setup, angular spectrum suits illumination that fills the detector, and the "
    "Fresnel transform a probe that is compact relative to the detector."
)


def resolve_near_field_propagator(
    parameters: WavefieldPropagatorParameters, propagator: NearFieldPropagators
) -> NearFieldPropagators:
    """Return the near-field propagator to use for the ``near_field_propagator`` option.

    An explicit choice is returned unchanged. UNSELECTED returns the propagator that the
    deprecated automatic selection picks: the Fresnel transform if the angular spectrum is
    undersampled along either axis, and the angular spectrum otherwise.
    """
    propagator = NearFieldPropagators(propagator)
    if propagator != NearFieldPropagators.UNSELECTED:
        return propagator
    # TODO: Remove the automatic selection in 2.8.0 (two releases after 2.6.0). UNSELECTED
    # in the near field should then raise an error that includes NEAR_FIELD_PROPAGATOR_CHOICE.
    if parameters.is_fresnel_transform_preferrable():
        return NearFieldPropagators.FRESNEL_TRANSFORM
    return NearFieldPropagators.ANGULAR_SPECTRUM


def get_implied_detector_pitch_m(
    parameters: WavefieldPropagatorParameters,
    propagator: NearFieldPropagators,
    binning_factor: int,
) -> tuple[float, float]:
    """Detector pitch in meters, ordered (y, x), that a near-field propagator implies for the
    detector after summing ``binning_factor`` x ``binning_factor`` blocks of its output."""
    propagator_class = NEAR_FIELD_PROPAGATOR_CLASSES[NearFieldPropagators(propagator)]
    pitch_y, pitch_x = propagator_class.get_output_pixel_size_m(parameters)
    return binning_factor * pitch_y, binning_factor * pitch_x


def _format_lengths_m(lengths: tuple[float, float]) -> str:
    """Format a (y, x) pair of lengths in meters, as one value when they are equal."""
    if lengths[0] == lengths[1]:
        return f"{lengths[0]:.6g} m"
    return f"{lengths[0]:.6g} m (y) x {lengths[1]:.6g} m (x)"


def _format_sampling_number(number: float) -> str:
    """Format a sampling number to four significant digits, or more where needed to keep a
    number below 1 from printing as 1."""
    digits = 4
    while number < 1 <= float(f"{number:.{digits}g}") and digits < 17:
        digits += 1
    return f"{number:.{digits}g}"


def format_sampling_numbers(numbers: dict[str, float]) -> str:
    """Format per-axis sampling numbers, keyed by ``"y"`` and ``"x"``, naming the axes."""
    if len(numbers) == 2 and numbers["y"] == numbers["x"]:
        return f"{_format_sampling_number(numbers['y'])} along both axes"
    return " and ".join(
        f"{_format_sampling_number(number)} along {axis}" for axis, number in numbers.items()
    )


def describe_near_field_undersampling(propagator: NearFieldPropagators) -> str:
    """Say what a sampling number below 1 undersamples for a near-field propagator, and what
    may follow."""
    if NearFieldPropagators(propagator) == NearFieldPropagators.ANGULAR_SPECTRUM:
        undersampled = (
            "the angular-spectrum transfer function is undersampled above the spatial "
            "frequency S / (2 * q)"
        )
    else:
        undersampled = (
            "the Fresnel input quadratic phase is undersampled farther than N * q / 2 from "
            "the center"
        )
    return (
        f"Along an axis where S is below 1, {undersampled}, and light can wrap around to the "
        "opposite side of the simulated detector, depending on where the illumination lies "
        "and how far it spreads."
    )


def get_implicit_near_field_propagator_warning(
    parameters: WavefieldPropagatorParameters,
    propagator: NearFieldPropagators,
    binning_factor: int,
) -> str:
    """Deprecation warning for an UNSELECTED near-field propagator, naming the propagator
    the automatic selection picked and the detector pitch it implies."""
    pitch = get_implied_detector_pitch_m(parameters, propagator, binning_factor)
    return (
        "`forward_model_options.near_field_propagator` is UNSELECTED, so the near-field "
        f"propagator was selected automatically: {propagator.name}, which implies a detector "
        f"pitch of {_format_lengths_m(pitch)} (`simulated_intensity_binning_factor` = "
        f"{binning_factor}). Automatic selection is deprecated and will be removed. Set "
        f"`near_field_propagator` to {propagator.name} to keep this behavior. "
        f"{NEAR_FIELD_PROPAGATOR_CHOICE}"
    )


@dataclasses.dataclass
class IntermediateVariables(dict):
    def __getitem__(self, key):
        return getattr(self, key)
    
    def __setitem__(self, key, value):
        return setattr(self, key, value)


class ForwardModel(torch.nn.Module):
    def __init__(
        self,
        parameter_group: "ptychi.data_structures.parameter_group.ParameterGroup",
        retain_intermediates: bool = False,
        detector_size: Optional[tuple[int, int]] = None,
        *args,
        **kwargs,
    ) -> None:
        """
        The base forward model class.
        
        Parameters
        ----------
        parameter_group : ptychi.data_structures.parameter_group.ParameterGroup
            The parameter group.
        retain_intermediates : bool
            If True, intermediate variables are retained in `self.intermediate_variables`.
        detector_size : tuple[int, int], optional
            The size of the detector. If given and if the detector size is smaller than
            the size of the probe, the probe is cropped to the detector size.
        """
        super().__init__()

        self.parameter_group = parameter_group
        self.retain_intermediates = retain_intermediates
        self.optimizable_parameters: ModuleList[dsbase.ReconstructParameter] = ModuleList()
        self.propagator = None
        self.detector_size = detector_size
        self.intermediate_variables = {}
        
        self.register_optimizable_parameters()

    def register_optimizable_parameters(self):
        for var in self.parameter_group.__dict__.values():
            if var.optimizable:
                self.optimizable_parameters.append(var)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def post_differentiation_hook(self, *args, **kwargs):
        pass

    def clear_resampling_caches(self):
        """Clear derived grid caches, if the forward model defines any."""
        return None

    def clear_intermediate_variables(self):
        """Discard the intermediate variables recorded by the last forward pass.

        They are rewritten by every forward pass before they are read, so this frees
        their memory without affecting the next forward pass or update.
        """
        if self.intermediate_variables is not None:
            self.intermediate_variables = type(self.intermediate_variables)()

    def record_intermediate_variable(self, name, var):
        if self.retain_intermediates:
            if isinstance(self.intermediate_variables[name], list):
                self.intermediate_variables[name].append(var.detach())
            else:
                self.intermediate_variables[name] = var.detach()

    def move_intermediate_variables_to_device(self, device):
        inter = self.intermediate_variables
        if inter is None:
            return
        if isinstance(device, str):
            device = torch.device(device)

        if dataclasses.is_dataclass(inter):
            for field in dataclasses.fields(inter):
                value = getattr(inter, field.name)
                if value is None:
                    continue
                setattr(inter, field.name, move_nested_tensors_to_device(value, device))
        elif isinstance(inter, dict):
            items = inter.items()
            for key, value in list(items):
                if value is None:
                    continue
                inter[key] = move_nested_tensors_to_device(value, device)
        else:
            for key, value in vars(inter).items():
                if value is None:
                    continue
                setattr(inter, key, move_nested_tensors_to_device(value, device))


class PlanarPtychographyForwardModel(ForwardModel):
    @dataclasses.dataclass
    class PlanarPtychographyIntermediateVariables(IntermediateVariables):
        detector_intensity: Tensor = None
        """Detector-grid intensity after binning/crop/blur and before gain/offset."""

        positions: Tensor = None
        """Tensor of shape `[batch_size, 2]`, probe positions in the 
        current batch.
        """
        
        obj_patches: Tensor = None
        """Tensor of shape `[batch_size, n_slices, h, w]`, object patches of the 
        current batch.
        """
        
        psi: Tensor = None
        """Tensor of shape `[batch_size, n_probe_modes, h, w]`, wavefields at 
        the exit plane. For multislice objects, this is the wavefield at the 
        exit plane of the last slice.
        """
        
        psi_far: Tensor = None
        """Tensor of shape `[batch_size, n_probe_modes, h, w]`, wavefields at 
        the far field.
        """
        
        shifted_unique_probes: list[Tensor] = dataclasses.field(default_factory=list)
        """List of `n_slices` tensors of shape `[batch_size, n_probe_modes, h, w]`, unique 
        probes at each slice for every position. The position-specificity is due 
        to OPR modes and/or subpixel shifts 
        (when `apply_subpixel_shifts_on_probe == True`).
        """
    
    def __init__(
        self,
        parameter_group: "ptychi.data_structures.parameter_group.PlanarPtychographyParameterGroup",
        retain_intermediates: bool = False,
        detector_size: Optional[tuple[int, int]] = None,
        wavelength_m: Optional[float] = None,
        free_space_propagation_distance_m: Optional[float] = torch.inf,
        pad_for_shift: Optional[int] = 0,
        apply_subpixel_shifts_on_probe: bool = True,
        subpixel_shift_all_probe_modes: bool = False,
        diffraction_pattern_blur_sigma: Optional[float] = None,
        low_memory_mode: bool = False,
        shift_operator: ShiftOperators = ShiftOperators.AUTO,
        simulated_intensity_binning_factor: int = 1,
        near_field_propagator: NearFieldPropagators = NearFieldPropagators.UNSELECTED,
        *args,
        **kwargs,
    ) -> None:
        """
        The forward model for planar ptychography, which supports multislice propagation
        but does not work for dense 3D objects that requires rotation. 
        
        While running the forward model, some intermediate variables are recorded in 
        `self.intermediate_variables` to be used by the reconstructor. For more details,
        see `PlanarPtychographyForwardModel.PlanarPtychographyIntermediateVariables`.

        Parameters
        ----------
        parameter_group : ptychi.data_structures.parameter_group.PlanarPtychographyParameterGroup
            The parameter group.
        retain_intermediates : bool
            If True, intermediate variables are retained in `self.intermediate_variables`.
        detector_size : tuple[int, int], optional
            The size of the detector. If given and if the detector size is smaller than
            the size of the probe, the probe is cropped to the detector size.
        wavelength_m : float, optional
            The wavelength of the probe in meters.
        free_space_propagation_distance_m : float, optional
            The free-space propagation distance in meters, or `inf` for far-field.
        pad_for_shift : int, optional
            If given, the probe (or object when `apply_subpixel_shifts_on_probe == False`) 
            is padded with border values by this amount before shifting.
        apply_subpixel_shifts_on_probe : bool
            If True, the subpixel parts of probe positions are accounted for by uniquely shifting
            the probe for each position, while all object patches are extracted at integer positions.
            This creates a unique probe for each position, stored in 
            `self.intermediate_variables["shifted_unique_probes"]`. If False, subpixel sihfts
            are applied on the object patches, and a common probe is used for all positions.
            The choice of the subpixel handling scheme must be consistent with the reconstructor.
        subpixel_shift_all_probe_modes : bool
            If True, the subpixel shifts on the probe are applied to all incoherent modes.
            Otherwise, only the first mode is shifted.
        diffraction_pattern_blur_sigma : float, optional
            The sigma of the Gaussian blur applied to the simulated diffraction patterns.
        low_memory_mode : bool
            If True, incoherent probe modes are propagated sequentially rather than in parallel
            which reduces the memory usage.
        shift_operator : ShiftOperators
            AUTO selects full-object periodic sampling for near-field illumination
            exceeding 80% of both object dimensions on the probe grid.
        simulated_intensity_binning_factor : int
            The binning factor of the simulated intensity: the number of wave-grid
            pixels per detector pixel along each axis. Each factor x factor block of
            the propagated intensity is summed into one pixel, before any detector
            cropping.
        near_field_propagator : NearFieldPropagators
            The free-space propagator at a finite propagation distance: ANGULAR_SPECTRUM
            or FRESNEL_TRANSFORM. Must be UNSELECTED in the far field. UNSELECTED in the
            near field selects one automatically, with a deprecation warning. The
            detector pitch the propagator implies is logged at the DEBUG level, and a
            warning is logged when the propagator is undersampled.
        """
        super().__init__(
            parameter_group, retain_intermediates=retain_intermediates, detector_size=detector_size, 
            *args, **kwargs
        )
        self.simulated_intensity_binning_factor = int(simulated_intensity_binning_factor)
        self.low_mem_mode = low_memory_mode
        self.detector_response = parameter_group.detector_response

        # This step is essential as it sets the variables to be attributes of
        # the forward modelobject. Only with this can these buffers be copied
        # to the correct devices in DataParallel.
        self.object = parameter_group.object
        self.probe = parameter_group.probe
        self.probe_positions = parameter_group.probe_positions
        self.opr_mode_weights = parameter_group.opr_mode_weights

        # Resampling caches are ordinary Python attributes on purpose: they are
        # read-only derived values and must not appear in state_dict().  Each
        # cache keeps only its newest entry on a given device.
        self._resampling_caches = {
            "object": {},
            "preconditioner": {},
            "positions": {},
        }
        self._resampling_geometry_key = None
        self._resampling_geometry = None

        self.wavelength_m = wavelength_m
        self.free_space_propagation_distance_m = free_space_propagation_distance_m
        self.near_field_propagator = NearFieldPropagators(near_field_propagator)
        self._reported_propagator_parameters = None

        self.shift_operator = ShiftOperators(shift_operator)
        self._apply_subpixel_shifts_on_probe = apply_subpixel_shifts_on_probe
        self.subpixel_shift_all_probe_modes = subpixel_shift_all_probe_modes
        self.pad_for_shift = pad_for_shift
        
        # Build free space propagator.
        self.free_space_propagator = None
        self.build_free_space_propagator()

        # Build in-object (multislice) propagator.
        self.in_object_propagator = None
        self.in_object_prop_params = None
        self.build_in_object_propagator()

        # Intermediate variables. Only used if retain_intermediate is True.
        self.intermediate_variables = self.PlanarPtychographyIntermediateVariables()
        
        self.diffraction_pattern_blur_sigma = diffraction_pattern_blur_sigma
        
        self.check_inputs()

    @property
    def resolved_shift_operator(self) -> ShiftOperators:
        return ShiftOperators(ip.resolve_shift_operator(
            self.shift_operator, self.free_space_propagation_distance_m,
            self.probe_grid_object_shape, self.probe.get_spatial_shape(),
        ))

    @property
    def object_sampler(self):
        return ip.ObjectPatchSampler(
            self.resolved_shift_operator, self.object.options.patch_interpolation_method,
            self.pad_for_shift,
        )

    def get_object_sampling_parameters(self) -> Optional["ip.ObjectSamplingParameters"]:
        """Return continuous full-object sampling parameters on the probe grid.

        PATCH returns None to retain native-grid integer accumulation for the
        illumination map. Geometry is evaluated on each call to reflect current
        positions and pixel sizes.
        """
        if self.resolved_shift_operator != ShiftOperators.FULL_OBJECT:
            return None
        return ip.ObjectSamplingParameters(
            sampler=self.object_sampler,
            positions=self.transform_positions(self.probe_positions.tensor, absolute=True),
            shape=self.probe_grid_object_shape,
        )

    @property
    def apply_subpixel_shifts_on_probe(self):
        return self.object_sampler.integer_mode(self._apply_subpixel_shifts_on_probe)

    @apply_subpixel_shifts_on_probe.setter
    def apply_subpixel_shifts_on_probe(self, value):
        self._apply_subpixel_shifts_on_probe = value

    @property
    def probe_pixel_size_m(self) -> float:
        # Inherit from the object itself, whose pixel size can change after task creation.
        return self.probe.options.get_pixel_size_m(
            self.object.pixel_size_m, self.object.options.pixel_size_aspect_ratio
        )[1]

    @property
    def probe_pixel_size_aspect_ratio(self) -> float:
        value = self.probe.options.pixel_size_aspect_ratio
        return self.object.options.pixel_size_aspect_ratio if value is None else value

    @property
    def probe_pixel_height_m(self) -> float:
        return self.probe.options.get_pixel_size_m(
            self.object.pixel_size_m, self.object.options.pixel_size_aspect_ratio
        )[0]

    @property
    def object_pixel_height_m(self) -> float:
        return self.object.pixel_size_m / self.object.options.pixel_size_aspect_ratio

    @property
    def probe_grid_object_shape(self) -> tuple[int, int]:
        native_h, native_w = self.object.lateral_shape
        return (
            max(1, round(native_h * self.object_pixel_height_m / self.probe_pixel_height_m)),
            max(1, round(native_w * self.object.pixel_size_m / self.probe_pixel_size_m)),
        )

    @property
    def probe_grid_scale(self) -> tuple[float, float]:
        target_h, target_w = self.probe_grid_object_shape
        native_h, native_w = self.object.lateral_shape
        return target_h / native_h, target_w / native_w

    @property
    def resampling_enabled(self) -> bool:
        # Pixel geometry, rather than rounded shape alone, defines the identity
        # fast path. This preserves exact legacy behavior for inherited grids.
        return not (
            self.probe_pixel_size_m == self.object.pixel_size_m
            and self.probe_pixel_height_m == self.object_pixel_height_m
        )

    def _current_geometry_key(self):
        return (
            tuple(self.object.lateral_shape),
            self.probe_grid_object_shape,
            self.object.pixel_size_m,
            self.object.options.pixel_size_aspect_ratio,
            self.probe_pixel_size_m,
            self.probe_pixel_size_aspect_ratio,
            tuple(self.probe.get_spatial_shape()),
        )

    def clear_resampling_caches(self):
        if hasattr(self, "_resampling_caches"):
            for cache in self._resampling_caches.values():
                cache.clear()
        self._resampling_geometry_key = self._current_geometry_key()
        native_shape = tuple(self.object.lateral_shape)
        target_shape = self.probe_grid_object_shape
        source_slices = []
        target_slices = []
        for source_size, target_size in zip(native_shape, target_shape):
            overlap = min(source_size, target_size)
            source_start = source_size // 2 - overlap // 2
            target_start = target_size // 2 - overlap // 2
            source_slices.append(slice(source_start, source_start + overlap))
            target_slices.append(slice(target_start, target_start + overlap))
        native_numel = native_shape[0] * native_shape[1]
        target_numel = target_shape[0] * target_shape[1]
        self._resampling_geometry = {
            "native_shape": native_shape,
            "target_shape": target_shape,
            "axis_scales": self.probe_grid_scale,
            "forward_normalization": target_numel / native_numel,
            "normalized_adjoint_normalization": native_numel / target_numel,
            "source_slices": tuple(source_slices),
            "target_slices": tuple(target_slices),
        }

    @property
    def resampling_geometry(self) -> dict:
        """Read-only static geometry used by the probe-grid transforms."""
        self._ensure_current_geometry()
        return self._resampling_geometry

    def _ensure_current_geometry(self):
        geometry_key = self._current_geometry_key()
        if self._resampling_geometry_key != geometry_key:
            self.clear_resampling_caches()
            # Propagators contain pixel-geometry-dependent state.
            if hasattr(self, "free_space_propagator"):
                self.build_free_space_propagator()
            if hasattr(self, "in_object_propagator"):
                self.build_in_object_propagator()

    def _apply(self, fn):
        result = super()._apply(fn)
        self.clear_resampling_caches()
        return result

    @staticmethod
    def _tensor_version_key(tensor: Tensor):
        try:
            storage_identity = tensor.untyped_storage().data_ptr()
        except AttributeError:
            storage_identity = tensor.storage().data_ptr()
        return storage_identity, tensor._version

    def _cache_value(self, kind, source_tensors, value_factory, *, dtype, device):
        """Return a version-keyed cached value, respecting autograd graph lifetime.

        Parameters
        ----------
        kind : str
            Cache namespace in ``self._resampling_caches``, such as ``"object"``,
            ``"preconditioner"``, or ``"positions"``.
        source_tensors : Iterable[Tensor]
            Backing tensors on which the derived value depends. Their storage
            identities and PyTorch mutation versions are included in the cache key.
        value_factory : Callable[[], Any]
            Zero-argument callable that computes the derived value after a cache miss.
        dtype : torch.dtype
            Data type of the derived value, included in the cache key.
        device : torch.device or str
            Device on which the derived value resides. Each cache namespace retains
            only its latest entry for a given device.

        Returns
        -------
        Any
            The cached value, or the newly computed value after a cache miss.

        Notes
        -----
        If gradient tracking is enabled and any source tensor requires gradients,
        the value is recomputed and not cached so an earlier autograd graph is never
        reused.
        """
        self._ensure_current_geometry()
        device = torch.device(device)
        sources = tuple(source_tensors)
        key = (
            tuple(self._tensor_version_key(source) for source in sources),
            str(device),
            dtype,
            self._current_geometry_key(),
        )
        graph_must_be_fresh = torch.is_grad_enabled() and any(
            source.requires_grad for source in sources
        )
        device_cache = self._resampling_caches[kind]
        if not graph_must_be_fresh:
            cached = device_cache.get(str(device))
            if cached is not None and cached[0] == key:
                return cached[1]
        value = value_factory()
        if not graph_must_be_fresh:
            device_cache[str(device)] = (key, value)
        return value

    def get_probe_grid_object(self) -> Tensor:
        """Return the complete multislice object represented on the probe grid."""
        self._ensure_current_geometry()
        data = self.object.data
        if not self.resampling_enabled:
            return data
        backing = self.object.tensor.data
        return self._cache_value(
            "object",
            (backing,),
            lambda: ip.fourier_resize(data, self.probe_grid_object_shape),
            dtype=data.dtype,
            device=data.device,
        )

    def get_probe_grid_preconditioner(self) -> Optional[Tensor]:
        """Return a cached real, nonnegative copy of the native preconditioner."""
        preconditioner = self.object.preconditioner
        if preconditioner is None or not self.resampling_enabled:
            return preconditioner
        return self._cache_value(
            "preconditioner",
            (preconditioner,),
            lambda: ip.fourier_resize(
                preconditioner, self.probe_grid_object_shape
            ).real.clamp_min_(0),
            dtype=preconditioner.dtype,
            device=preconditioner.device,
        )

    def get_probe_grid_position_data(self):
        """Return full transformed centers, snapped centers, and shift residuals."""
        positions = self.probe_positions.tensor
        origin = self.object.pos_origin_coords
        if not self.resampling_enabled:
            absolute = positions + origin
            snapped = positions.round() + origin
            residual = positions - positions.round()
            return absolute, snapped, residual

        def transform():
            scale = positions.new_tensor(self.probe_grid_scale)
            absolute = (positions + origin) * scale
            parity = positions.new_tensor(
                [((size - 1) / 2) % 1 for size in self.probe.get_spatial_shape()]
            )
            snapped = (absolute - parity).round() + parity
            return absolute, snapped, absolute - snapped

        return self._cache_value(
            "positions",
            (positions, origin),
            transform,
            dtype=positions.dtype,
            device=positions.device,
        )

    def transform_positions(self, positions: Tensor, *, absolute: bool = False) -> Tensor:
        """Map object-pixel positions to probe-grid pixels without modifying inputs."""
        if not self.resampling_enabled:
            return positions + self.object.pos_origin_coords if absolute else positions
        scale = positions.new_tensor(self.probe_grid_scale)
        if absolute:
            return (positions + self.object.pos_origin_coords) * scale
        return positions * scale

    def probe_displacements_to_object_pixels(self, displacements: Tensor) -> Tensor:
        if not self.resampling_enabled:
            return displacements
        return displacements / displacements.new_tensor(self.probe_grid_scale)

    def _snap_probe_grid_centers(self, positions: Tensor, patch_shape) -> Tensor:
        if not self.resampling_enabled:
            return positions.round() + self.object.pos_origin_coords
        centers = self.transform_positions(positions, absolute=True)
        parity = centers.new_tensor([((size - 1) / 2) % 1 for size in patch_shape])
        return (centers - parity).round() + parity

    def place_object_patches_on_probe_grid(
        self, positions: Tensor, patches: Tensor, *, integer_mode: bool = True
    ) -> Tensor:
        """Place patches on an empty probe-grid object buffer."""
        sampler = self.object_sampler
        integer_mode = sampler.integer_mode(integer_mode)
        if integer_mode:
            centers = self._snap_probe_grid_centers(positions, patches.shape[-2:])
        else:
            centers = self.transform_positions(positions, absolute=True)
        image = torch.zeros(
            self.probe_grid_object_shape, dtype=patches.dtype, device=patches.device
        )
        return sampler.place(image, centers, patches, integer_mode=integer_mode)

    def extract_probe_grid_patches(
        self, image: Tensor, positions: Tensor, patch_shape=None, *, integer_mode: bool = True
    ) -> Tensor:
        """Extract patches from a probe-grid buffer at object-domain positions."""
        if patch_shape is None:
            patch_shape = self.probe.get_spatial_shape()
        sampler = self.object_sampler
        integer_mode = sampler.integer_mode(integer_mode)
        if integer_mode:
            centers = self._snap_probe_grid_centers(positions, patch_shape)
        else:
            centers = self.transform_positions(positions, absolute=True)
        return sampler.extract(
            image, centers, patch_shape, integer_mode=integer_mode
        )

    def object_sampling_derivative(
        self, positions, derivative, object_array=None, *, slice_index=None
    ):
        r"""Differentiate full-object sampling with respect to probe-grid centers.

        Let :math:`t=(t_y,t_x)` be a supplied position, :math:`o` the position
        origin, and :math:`g=(g_y,g_x)` the native-to-probe pixel scale. The
        absolute probe-grid center is :math:`q=g(t+o)`, componentwise. For
        ``derivative=(m, n)``, return, at each retained patch pixel,

        .. math::

            \frac{\partial^{m+n} O_q(u,v)}{\partial q_y^m\partial q_x^n}
            =
              \frac{\partial^{m+n}\widetilde O}{\partial y^m\partial x^n}
              \left(u+q_y-\frac{p_y-1}{2},\,
                    v+q_x-\frac{p_x-1}{2}\right).

        Here :math:`p` is the probe shape and :math:`\widetilde O` is the
        periodic interpolant of the complete object on the probe grid.
        Input positions remain in native object pixels; derivative units are
        inverse probe-grid pixels to order ``m + n``.
        Derivatives are evaluated before the fixed crop/pad; padded margins
        are zero. Order ``(0, 0)`` returns the sampled object itself.
        Fourier derivatives use factors :math:`(2\pi i f_y)^m(2\pi i f_x)^n`.
        Bilinear derivatives are piecewise, with zero pure second derivatives
        and potentially nonzero mixed derivatives. Nearest derivatives are
        zero almost everywhere. See ``interpolation.translation_multiplier`` for
        the interpolation-specific formulas.

        ``object_array`` optionally supplies a native-grid object or update
        direction, which is resampled before differentiation. The result has
        shape ``(batch_size, n_slices, probe_height, probe_width)``.
        ``slice_index`` selects one slice before differentiation and retains
        a singleton slice dimension. Returns ``None`` for PATCH sampling.
        """
        if self.resolved_shift_operator != ShiftOperators.FULL_OBJECT:
            return None
        if object_array is None:
            object_array = self.get_probe_grid_object()
        elif self.resampling_enabled:
            object_array = ip.fourier_resize(object_array, self.probe_grid_object_shape)
        if object_array.ndim == 2:
            object_array = object_array[None]
        if slice_index is not None:
            object_array = object_array[slice_index][None]
        centers = self.transform_positions(positions, absolute=True)
        return torch.stack([
            ip.extract_patches_full_object(
                plane, centers, self.probe.get_spatial_shape(),
                self.object.options.patch_interpolation_method, derivative=derivative,
            ) for plane in object_array
        ], dim=1)

    def get_object_position_gradients(self, indices, slice_index=None):
        r"""Return the selected slice's sampling derivatives in probe-pixel units.

        ``indices`` selects the batch from the model's probe positions.
        ``slice_index`` defaults to the slice configured for position correction;
        an explicit index selects that slice instead.

        With native positions :math:`t`, probe-grid centers :math:`q=g(t+o)`,
        and sampled object :math:`O_q`, the returned ``(dody, dodx)`` is

        .. math::

            \left(\frac{\partial O_q}{\partial q_y},
                  \frac{\partial O_q}{\partial q_x}\right)
            = \left(\frac{1}{g_y}\frac{\partial O_q}{\partial t_y},
                    \frac{1}{g_x}\frac{\partial O_q}{\partial t_x}\right).

        Each tensor has shape ``(batch_size, probe_height, probe_width)``.
        The derivatives come from ``object_sampling_derivative`` before
        cropping. Returns ``None`` for PATCH sampling so position correction
        uses its existing patch-gradient approximation.
        """
        if self.resolved_shift_operator != ShiftOperators.FULL_OBJECT:
            return None
        positions = self.probe_positions.tensor[indices]
        if slice_index is None:
            slice_index = self.probe_positions.get_slice_for_correction(self.object.n_slices)
        return tuple(
            self.object_sampling_derivative(positions, order, slice_index=slice_index)[:, 0]
            for order in ((1, 0), (0, 1))
        )

    def object_update_to_native_grid(self, update: Tensor, *, normalized: bool = False) -> Tensor:
        """Apply the resize adjoint (or normalized pseudoinverse) to an update."""
        if not self.resampling_enabled:
            return update
        return ip.fourier_resize(
            update,
            tuple(self.object.lateral_shape),
            adjoint=True,
            normalized_adjoint=normalized,
        )

    def check_inputs(self):
        if self.probe.has_multiple_opr_modes:
            if self.opr_mode_weights is None:
                raise ValueError(
                    "OPRModeWeights must be given when the probe has multiple OPR modes."
                )
        if self.object.is_multislice:
            if self.wavelength_m is None:
                raise ValueError("Wavelength must be given when the object is multislice.")
            
        factor = self.simulated_intensity_binning_factor
        if factor < 1:
            raise ValueError(
                f"`simulated_intensity_binning_factor` must be at least 1, got {factor}."
            )
        if factor > 1:
            probe_shape = tuple(self.probe.get_spatial_shape())
            if probe_shape[0] % factor or probe_shape[1] % factor:
                raise ValueError(
                    f"The probe shape {probe_shape} must be divisible by "
                    f"`simulated_intensity_binning_factor` ({factor})."
                )
            binned_shape = self.binned_wave_shape(probe_shape)
            if self.detector_size is not None and (
                self.detector_size[0] > binned_shape[0] or self.detector_size[1] > binned_shape[1]
            ):
                raise ValueError(
                    f"With `simulated_intensity_binning_factor` = {factor}, the probe shape "
                    f"{probe_shape} bins to {binned_shape}, smaller than the detector "
                    f"{tuple(self.detector_size)}. Supply a probe of at least {factor} times "
                    "the detector size."
                )

        if (self.resolved_shift_operator == ShiftOperators.PATCH
                and self.free_space_propagation_distance_m < torch.inf and not self.pad_for_shift):
            logger.warning(
                "It seems that you are running near-field propagation "
                f"(free_space_propagation_distance_m = {self.free_space_propagation_distance_m}). "
                "If you are using a bright-field probe, it is recommended to set `pad_for_shift` "
                "to a positive integer to avoid aliasing. Currently it is 0."
            )
        
        if (self.resolved_shift_operator == ShiftOperators.PATCH
                and not self.apply_subpixel_shifts_on_probe and not self.pad_for_shift):
            ValueError(
                "Using `pad_for_shift == 0` with `apply_subpixel_shifts_on_probe == False` is "
                "prohibited because this causes serious image artifacts when applying subpixel "
                "shifts to object patches. Please set `pad_for_shift` to at least 1 and try again."
            )

    def build_in_object_propagator(self):
        if not self.object.is_multislice:
            return
        self.in_object_prop_params = WavefieldPropagatorParameters.create_simple(
            wavelength_m=self.wavelength_m,
            width_px=self.probe.shape[-1],
            height_px=self.probe.shape[-2],
            pixel_width_m=self.probe_pixel_size_m,
            pixel_height_m=self.probe_pixel_height_m,
            propagation_distance_m=self.object.slice_spacings.data[0],
        )
        self.in_object_propagator = AngularSpectrumPropagator(self.in_object_prop_params)
        
    def build_free_space_propagator(self):
        if self.free_space_propagation_distance_m == torch.inf:
            if self.near_field_propagator != NearFieldPropagators.UNSELECTED:
                raise ValueError(
                    "`near_field_propagator` applies only at a finite propagation distance. "
                    "Leave it UNSELECTED for far-field data."
                )
            self.free_space_propagator = FourierPropagator()
        else:
            params = WavefieldPropagatorParameters.create_simple(
                wavelength_m=self.wavelength_m,
                width_px=self.probe.shape[-1],
                height_px=self.probe.shape[-2],
                pixel_width_m=self.probe_pixel_size_m,
                pixel_height_m=self.probe_pixel_height_m,
                propagation_distance_m=self.free_space_propagation_distance_m,
            )
            # TODO: AngularSpectrumPropagator uses analytical transfer function. Using the FFT
            # of real-space impulse response might offer better sampling for large propagation distances.
            propagator = resolve_near_field_propagator(params, self.near_field_propagator)
            self.free_space_propagator = NEAR_FIELD_PROPAGATOR_CLASSES[propagator](params)
            self.report_near_field_propagator(params, propagator)

    def report_near_field_propagator(
        self, parameters: WavefieldPropagatorParameters, propagator: NearFieldPropagators
    ) -> None:
        """Log the detector pitch and sampling number of the near-field propagator, and warn
        about an automatic selection or an undersampled propagator, once per geometry."""
        if parameters == self._reported_propagator_parameters:
            return
        self._reported_propagator_parameters = parameters
        factor = self.simulated_intensity_binning_factor
        if self.near_field_propagator == NearFieldPropagators.UNSELECTED:
            logger.warning(
                get_implicit_near_field_propagator_warning(parameters, propagator, factor)
            )
        propagator_class = NEAR_FIELD_PROPAGATOR_CLASSES[propagator]
        grid = f"{parameters.height_px} x {parameters.width_px}"
        pixel_size = (parameters.pixel_height_m, parameters.pixel_width_m)
        pitch = get_implied_detector_pitch_m(parameters, propagator, factor)
        numbers = dict(zip("yx", propagator_class.get_sampling_numbers(parameters)))
        sampling_number = (
            "S = N * q**2 / (wavelength * abs(distance)), with the simulated detector pitch "
            f"q = {_format_lengths_m(propagator_class.get_output_pixel_size_m(parameters))},"
        )
        logger.debug(
            f"Near-field propagation uses {propagator.name} on a {grid} wave grid with pixel "
            f"size {_format_lengths_m(pixel_size)}; with `simulated_intensity_binning_factor` "
            f"= {factor} this implies a detector pitch of {_format_lengths_m(pitch)}, and the "
            f"sampling number {sampling_number} is {format_sampling_numbers(numbers)}."
        )
        undersampled = propagator_class.get_undersampled_axes(parameters)
        if undersampled:
            logger.warning(
                f"The {propagator.name} sampling number {sampling_number} is below 1 on the "
                f"{grid} wave grid: {format_sampling_numbers(undersampled)}. "
                f"{describe_near_field_undersampling(propagator)} "
                "`ptychi.utils.get_suggested_wave_grid_size` gives the smallest wave grid "
                "with S of at least 1 at the detector pitch."
            )

    def extract_object_patches(self, indices: Tensor) -> Tensor:
        object_on_probe_grid = self.get_probe_grid_object()
        positions = self.probe_positions.tensor[indices]
        return torch.stack([
            self.extract_probe_grid_patches(
                plane, positions, integer_mode=self.apply_subpixel_shifts_on_probe
            ) for plane in object_on_probe_grid
        ], dim=1)

    def get_unique_probes(self, indices: Tensor, always_return_probe_batch: bool = True) -> Tensor:
        """Get the unique probes for all positions in the batch. 
        If OPR modes are present, this will return the unique
        probe for all positions.

        Parameters
        ----------
        indices : Tensor
            Indices of diffraction pattern in the batch.
        always_return_probe_batch : bool
            If True, the probe is always returned as a (batch_size, n_modes, h, w) tensor even if
            there is only one OPR mode. Otherwise, the probe is returned as a (n_modes, h, w) 
            tensor if there is only one OPR mode.

        Returns
        -------
        Tensor
            A (batch_size, n_modes, h, w) tensor of unique probes.
        """
        if self.probe.has_multiple_opr_modes:
            # Shape of probe:     (batch_size, n_modes, h, w)
            probe = self.probe.get_unique_probes(
                self.opr_mode_weights.get_weights(indices), mode_to_apply=0
            )
        else:
            if always_return_probe_batch:
                probe = self.probe.data.repeat(indices.shape[0], 1, 1, 1)
            else:
                probe = self.probe.get_opr_mode(0)
        return probe
    
    def shift_unique_probes(
        self, indices: Tensor, unique_probes: Tensor, first_mode_only: Optional[bool] = None
    ):
        """Apply subpixel shifts to the unique probes to compensate for the fractional
        probe positions not accounted for when extracting object patches.
        
        Parameters
        ----------
        indices : Tensor
            Indices of diffraction pattern in the batch.
        unique_probes : Tensor
            A (batch_size, n_modes, h, w) tensor of unique probes.
        first_mode_only : bool, optional
            If True, only the first mode is shifted; if False, all modes are shifted.
            If None, this is determined by `self.subpixel_shift_all_probe_modes`.
        """
        if not getattr(self, "apply_subpixel_shifts_on_probe", True):
            return unique_probes
        if first_mode_only is None:
            first_mode_only = not self.subpixel_shift_all_probe_modes
        fractional_shifts = self.get_probe_grid_position_data()[2][indices]
        
        if first_mode_only:
            unique_probe_to_shift = unique_probes[..., 0, :, :]
        else:
            # The modes share their position's shift, which shift_images broadcasts.
            unique_probe_to_shift = unique_probes

        unique_probe_shifted = ip.shift_images(
            unique_probe_to_shift, 
            fractional_shifts, 
            method=self.parameter_group.object.options.patch_interpolation_method,
            adjoint=False,
            pad=self.pad_for_shift
        )
        
        if first_mode_only:
            unique_probes = torch.cat([unique_probe_shifted[..., None, :, :], unique_probes[..., 1:, :, :]], dim=-3)
        else:
            unique_probes = unique_probe_shifted
        return unique_probes
        
    @timer()
    def propagate_through_object(self, probe, obj_patches):
        """
        Propagate through the planar object.

        Parameters
        ----------
        probe : Tensor
            A (batch_size, n_modes, h, w) or (n_modes, h, w) tensor
            of wavefields at the entering plane.
        obj_patches : Tensor
            A (batch_size, n_slices, h, w) tensor of object patches.

        Returns
        -------
        Tensor
            A (batch_size, n_modes, h, w) tensor of wavefields at the
            exiting plane.
        """
        slice_psi = probe
        for i_slice in range(self.parameter_group.object.n_slices):
            if i_slice > 0:
                self.record_intermediate_variable("shifted_unique_probes", slice_psi)

            # Modulate wavefield.
            # Shape of slice_psi: (batch_size, n_modes, h, w)
            slice_patches = obj_patches[:, i_slice, ...]
            slice_psi = slice_patches[:, None, :, :] * slice_psi

            # Propagate wavefield.
            if i_slice < self.parameter_group.object.n_slices - 1:
                slice_psi = self.propagate_to_next_slice(slice_psi, i_slice)
        self.record_intermediate_variable("psi", slice_psi)
        return slice_psi

    @timer()
    def forward_real_space(self, indices, obj_patches):
        """
        Propagate through the planar object.

        If `retain_intermediates` is True, the modulated and then propagated
        wavefield at each slice will also be stored in the intermediate
        variable dictionary as "slice_psis".

        Parameters
        ----------
        indices : Tensor
            Indices of diffraction pattern in the batch.
        obj_patches : Tensor
            A (batch_size, n_slices, h, w) tensor of object patches.

        Returns
        -------
        Tensor
            A (batch_size, n_modes, h, w) tensor of wavefields at the
            exiting plane.
        """
        # Shape of obj_patches:   (batch_size, n_slices, h, w)
        probe = self.get_unique_probes(indices, always_return_probe_batch=self._apply_subpixel_shifts_on_probe)
        if self.apply_subpixel_shifts_on_probe:
            probe = self.shift_unique_probes(indices, probe)
        self.record_intermediate_variable("shifted_unique_probes", probe)
        slice_psi = self.propagate_through_object(probe, obj_patches)
        return slice_psi

    @timer()
    def forward_far_field(self, psi: Tensor) -> Tensor:
        """
        Propagate exit waves to far field.

        Parameters
        ----------
        psi: Tensor
            A (batch_size, n_probe_modes, h, w) tensor of exit waves.

        Returns
        -------
        Tensor
            A (batch_size, n_probe_modes, h, w) tensor of far field waves.
        """
        psi_far = self.free_space_propagator.propagate_forward(psi)
        self.record_intermediate_variable("psi_far", psi_far)
        return psi_far

    @timer()
    def propagate_to_next_slice(self, psi: Tensor, slice_index: int):
        """
        Propagate wavefield to the next slice by the distance given by
        `self.object.slice_spacings.data[slice_index]`.

        Parameters
        ----------
        psi : Tensor.
            A (batch_size, n_modes, h, w) complex tensor giving the wavefield at
            the current slice.
        slice_index : int
            The index of the current slice.

        Returns
        -------
        Tensor
            The wavefield propagated to the next slice.
        """
        self.in_object_prop_params = WavefieldPropagatorParameters.create_simple(
            wavelength_m=self.wavelength_m,
            width_px=self.probe.shape[-1],
            height_px=self.probe.shape[-2],
            pixel_width_m=self.probe_pixel_size_m,
            pixel_height_m=self.probe_pixel_height_m,
            propagation_distance_m=self.object.slice_spacings.data[slice_index],
        )
        self.in_object_propagator.update(self.in_object_prop_params)
        slice_psi_prop = self.in_object_propagator.propagate_forward(psi)
        return slice_psi_prop

    @timer()
    def propagate_to_previous_slice(self, psi: Tensor, slice_index: int):
        """
        Propagate wavefield to the previous slice by the distance given by
        `self.object.slice_spacings.data[slice_index - 1]`.

        Parameters
        ----------
        psi : Tensor.
            A (batch_size, n_modes, h, w) complex tensor giving the wavefield at
            the current slice.
        slice_index : int
            The index of the current slice.

        Returns
        -------
        Tensor
            The wavefield propagated to the next slice.
        """
        if slice_index == 0:
            return psi
        self.in_object_prop_params = WavefieldPropagatorParameters.create_simple(
            wavelength_m=self.wavelength_m,
            width_px=self.probe.shape[-1],
            height_px=self.probe.shape[-2],
            pixel_width_m=self.probe_pixel_size_m,
            pixel_height_m=self.probe_pixel_height_m,
            propagation_distance_m=self.object.slice_spacings.data[slice_index - 1],
        )
        self.in_object_propagator.update(self.in_object_prop_params)
        slice_psi_prop = self.in_object_propagator.propagate_backward(psi)
        return slice_psi_prop
    
    def dip_generate(self):
        """Run embedded NN models in deep image prior parameters to generate data.
        """
        if isinstance(self.object, ptychi.data_structures.object.DIPObject):
            self.object.generate()
        if isinstance(self.probe, ptychi.data_structures.probe.DIPProbe):
            self.probe.generate()
        elif isinstance(self.probe, ptychi.data_structures.probe.SynthesisDictLearnProbe):
            self.probe.generate()
            
    def blur_diffraction_patterns(self, y: Tensor, adjoint: bool = False) -> Tensor:
        """
        Blur the diffraction patterns as detector images, with the coordinate origin at
        the center. Corner-ordered (far-field) patterns are shifted to the center, blurred
        and shifted back. The shifts are permutations, so the adjoint has the same form.
        """
        if self.diffraction_pattern_blur_sigma is None:
            return y
        sigma = self.diffraction_pattern_blur_sigma
        shifted = self.free_space_propagator.is_coordinate_shifted
        if shifted:
            y = torch.fft.fftshift(y, dim=(-2, -1))
        y = ip.gaussian_filter(
            y,
            sigma=sigma,
            # Odd for every sigma; equals round(10 * sigma) + 1 whenever that is odd.
            size=2 * round(5 * sigma) + 1,
            adjoint=adjoint,
        )
        if shifted:
            y = torch.fft.ifftshift(y, dim=(-2, -1))
        return y

    def apply_detector_response(self, y: Tensor) -> Tensor:
        """Apply the shared affine detector response to detector-sized intensities."""
        if self.detector_response.optimizable:
            self.intermediate_variables.detector_intensity = y.detach()
        if self.detector_response.is_identity:
            return y
        return y * self.detector_response.gain + self.detector_response.offset

    def binned_wave_shape(self, wave_shape: tuple[int, int]) -> tuple[int, int]:
        """Shape of a wave-grid image after binning the simulated intensity, before cropping."""
        factor = self.simulated_intensity_binning_factor
        return wave_shape[0] // factor, wave_shape[1] // factor

    def map_intensity_to_detector(self, intensity: Tensor, include_offset: bool = True) -> Tensor:
        """Map wave-grid intensity to detector pixels: bin, crop, blur, gain, offset.

        Both grids use the propagator's output ordering. Binning sums each F x F block of
        wave-grid pixels, where F is ``simulated_intensity_binning_factor``.
        With include_offset=False this applies only the linear part, also used
        for intensity perturbations.
        """
        y = ip.sum_bin_2d(intensity, self.simulated_intensity_binning_factor)
        y = self.blur_diffraction_patterns(self.conform_to_detector_size(y))
        if include_offset:
            return self.apply_detector_response(y)
        if not self.detector_response.is_identity:
            y = y * self.detector_response.gain
        return y

    def detector_crop_adjoint(self, y: Tensor, wave_shape: tuple[int, int]) -> Tensor:
        """Zero-insert detector pixels into a larger grid in the propagator's output ordering.

        This is the exact transpose of conform_to_detector_size, including
        mixed odd/even dimensions. Pixels outside the detector receive zero.
        With simulated-intensity binning, pass the binned wave shape
        (see binned_wave_shape), which conform_to_detector_size crops from.
        """
        if tuple(y.shape[-2:]) == tuple(wave_shape):
            return y
        h, w = y.shape[-2:]
        top, left = wave_shape[0] // 2 - h // 2, wave_shape[1] // 2 - w // 2
        padding = (left, wave_shape[1] - w - left, top, wave_shape[0] - h - top)
        if not self.free_space_propagator.is_coordinate_shifted:
            return torch.nn.functional.pad(y, padding)
        result = torch.nn.functional.pad(torch.fft.fftshift(y, dim=(-2, -1)), padding)
        return torch.fft.ifftshift(result, dim=(-2, -1))

    def intensity_to_detector_adjoint(self, gradient: Tensor, wave_shape: tuple[int, int]) -> Tensor:
        """Pull a real detector-intensity gradient back to the wave intensity.

        For y = m * B(C(S(I))) + b this is S* C* B* (m * gradient), where S sums
        the blocks of simulated-intensity binning and S* repeats each value over
        its block.
        The offset has zero derivative with respect to wave intensity. B* includes
        the transpose of replicated-edge padding, differing from forward blur at
        the boundaries.
        """
        if not self.detector_response.is_identity:
            gradient = gradient * self.detector_response.gain
        gradient = self.blur_diffraction_patterns(gradient, adjoint=True)
        gradient = self.detector_crop_adjoint(gradient, self.binned_wave_shape(wave_shape))
        return ip.sum_bin_2d(gradient, self.simulated_intensity_binning_factor, adjoint=True)

    @timer()
    def forward(self, indices: Tensor, return_object_patches: bool = False) -> Tensor:
        """
        Run ptychographic forward simulation and calculate the measured intensities.

        Parameters
        ----------
        indices : Tensor
            A (N,) tensor of diffraction pattern indices in the batch.
        return_object_patches : bool
            If True, return the object patches along with the intensities.

        Returns
        -------
        Tensor
            Predicted intensities (squared magnitudes).
        """
        indices = indices.to(self.object.tensor.data.device)
        self.intermediate_variables = self.PlanarPtychographyIntermediateVariables()
        
        self.dip_generate()
        
        positions = self.probe_positions.tensor[indices]
        obj_patches = self.extract_object_patches(indices)

        self.record_intermediate_variable("positions", positions)
        self.record_intermediate_variable("obj_patches", obj_patches)

        psi = self.forward_real_space(indices, obj_patches)
        psi_far = self.forward_far_field(psi)

        y = torch.abs(psi_far) ** 2
        # Sum along probe modes
        y = y.sum(1)
        
        y = self.map_intensity_to_detector(y)

        returns = [y]
        if return_object_patches:
            returns.append(obj_patches)
        if len(returns) == 1:
            return returns[0]
        else:
            return returns

    @timer()        
    def conform_to_detector_size(self, y: Tensor) -> Tensor:
        """Crop about the coordinate origin in the propagator's output ordering."""
        if (
            self.detector_size is None
        ) or (
            self.detector_size[0] == y.shape[-2] and self.detector_size[1] == y.shape[-1]
        ):
            return y
        if self.detector_size[0] > y.shape[-2] or self.detector_size[1] > y.shape[-1]:
            raise ValueError(
                f"Detector size ({self.detector_size}) should not be larger than the probe size ({y.shape[-2:]})."
            )
        if not self.free_space_propagator.is_coordinate_shifted:
            return ip.central_crop(y, self.detector_size)
        y = torch.fft.fftshift(y, dim=(-2, -1))
        y = ip.central_crop(y, self.detector_size)
        y = torch.fft.ifftshift(y, dim=(-2, -1))
        return y

    @timer()
    def forward_low_memory(self, indices: Tensor, return_object_patches: bool = False) -> Tensor:
        """
        The forward model that should give the same result as `forward`, but
        uses less memory.

        Parameters
        ----------
        indices : Tensor
            A (N,) tensor of diffraction pattern indices in the batch.
        return_object_patches : bool
            If True, return the object patches along with the intensities.

        Returns
        -------
        Tensor
            Predicted intensities (squared magnitudes).
        """
        self.dip_generate()

        positions = self.probe_positions.tensor[indices]
        obj_patches = self.extract_object_patches(indices)

        self.record_intermediate_variable("positions", positions)
        self.record_intermediate_variable("obj_patches", obj_patches)

        probe = self.get_unique_probes(indices, always_return_probe_batch=self._apply_subpixel_shifts_on_probe)
        if self.apply_subpixel_shifts_on_probe:
            probe = self.shift_unique_probes(indices, probe)
            self.record_intermediate_variable("shifted_unique_probes", probe)
        y = 0.0
        for i_mode in range(self.probe.n_modes):
            exit_psi = self.propagate_through_object(
                probe[..., i_mode : i_mode + 1, :, :], obj_patches
            )
            
            psi_far = self.free_space_propagator.propagate_forward(exit_psi)
            self.record_intermediate_variable("psi_far", psi_far)
            
            y = y + psi_far[..., 0, :, :].abs() ** 2

        y = self.map_intensity_to_detector(y)

        # `self.intermediate_variables.shifted_unique_probes` is now a list of `n_modes * n_slices`
        # tensors. We concatenate the modes for each slice so that it becomes a list of `n_slices`
        # tensors.
        self.intermediate_variables.shifted_unique_probes = [
            torch.concat(self.intermediate_variables.shifted_unique_probes[i_mode::self.probe.n_modes], dim=-3)
            for i_mode in range(self.probe.n_modes)
        ]
        
        returns = [y]
        if return_object_patches:
            returns.append(obj_patches)
        if len(returns) == 1:
            return returns[0]
        else:
            return returns

    @timer()
    def post_differentiation_hook(self, indices, y_true, **kwargs):
        self.scale_gradients(y_true)

    @timer()
    def scale_gradients(self, patterns):
        """
        Scale the gradients of object and probe so that they are identical to the
        update functions of ePIE.

        For object, the ePIE update function is

            o = o + alpha * p.conj() / (abs(p) ** 2).max() * (psi_prime - psi)

        while the gradient given by AD when using MSELoss(reduction="mean") is

            -(1 / (batch_size * h * w)) * alpha * p.conj() * (psi_prime - psi)

        To scale the AD gradient to match ePIE, we should
        (1) multiply it by batch_size * h * w;
        (2) divide it by (abs(p) ** 2).max() to make up the ePIE scaling factor.

        For probe, the ePIE update function is

            p = p + alpha * mean(o.conj() / (abs(o) ** 2).max() * (psi_prime - psi), axis=0)

        while the gradient given by AD when using MSELoss(reduction="mean") is

            -(1 / (batch_size * h * w)) * alpha * sum(o.conj() * (psi_prime - psi), axis=0)

        To scale the AD gradient to match ePIE, we should
        (1) multiply it by batch_size * h * w;
        (2) divide it by (abs(o) ** 2).max() to make up the ePIE scaling factor
            (but we can assume this is 1.0);
        (3) divide it by batch_size to make up the mean over the batch dimension.
        
        For probe positions and OPR weights, we just compensate for the mean reduction:
        (1) multiply it by h * w.
        """
        if (
            isinstance(self.object, ptychi.data_structures.object.DIPObject) or 
            isinstance(self.probe, ptychi.data_structures.probe.DIPProbe)
        ):
            return
        # Directly modify the gradients here. Tensor.register_hook has memory leak issue.
        object_grad = self.object.get_grad() if self.object.optimizable else None
        if object_grad is not None:
            self.object.set_grad(
                object_grad
                / self.probe.get_all_mode_intensity().max()
                * patterns.numel()
            )
        # Assuming (obj_patches.abs() ** 2).max() == 1.0
        probe_grad = self.probe.get_grad() if self.probe.optimizable else None
        if probe_grad is not None:
            self.probe.set_grad(
                probe_grad * (
                    patterns.numel() / len(patterns)
                )
            )
            
        probe_positions_grad = (
            self.probe_positions.get_grad() if self.probe_positions.optimizable else None
        )
        if probe_positions_grad is not None:
            self.probe_positions.set_grad(
                probe_positions_grad * (
                    patterns.numel() / len(patterns)
                )
            )
            
        opr_mode_weights_grad = (
            self.opr_mode_weights.get_grad() if self.opr_mode_weights.optimizable else None
        )
        if opr_mode_weights_grad is not None:
            self.opr_mode_weights.set_grad(
                opr_mode_weights_grad * (
                    patterns.numel() / len(patterns)
                )
            )


class NoiseModel(torch.nn.Module):
    def __init__(
        self, 
        eps: float = 1e-6, 
        valid_pixel_mask: Optional[Tensor] = None, 
        exclude_measured_pixels_below: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.noise_statistics = None
        self.valid_pixel_mask = valid_pixel_mask
        self.exclude_measured_pixels_below = exclude_measured_pixels_below
        
    def nll(self, y_pred: Tensor, y_true: Tensor, reduction: str = "mean") -> Tensor:
        """
        Calculate the negative log-likelihood.
        """
        raise NotImplementedError

    def project_to_propagated_magnitude_constraint(
        self,
        psi: Tensor,
        actual_pattern_intensity: Tensor,
        constrained_pixel_mask: Optional[Tensor] = None,
        *,
        forward_model: Optional[PlanarPtychographyForwardModel] = None,
    ) -> Tensor:
        """
        Project the propagated exit wave onto the measured intensity constraint.

        With no blur, the target wave intensity is
        max((data - offset) / gain, 0). Phase and relative mode amplitudes
        are preserved. Masked and unmeasured pixels remain unchanged.
        Data below the offset project to zero intensity. The crop adjoint embeds
        detector pixels in the wave grid using the propagator's output ordering.
        A fixed identity response on a matching grid retains the historical 1e-7
        amplitude stabilization, including its zero-wave behavior. Other
        cases use exact norm replacement, choosing the first mode's phase
        as zero when the input wave vanishes. With simulated-intensity binning, every
        wave pixel of a detector pixel's block is scaled by the same factor, so
        the summed block intensity matches the target; a vanishing block puts
        the target evenly into the first mode. Blur requires LSQML or autodiff.

        Parameters
        ----------
        psi : Tensor
            Complex detector-plane wave, shaped (batch, incoherent_modes, H, W).
        actual_pattern_intensity : Tensor
            Measured intensities, shaped (batch, detector_height, detector_width).
        constrained_pixel_mask : Tensor, optional
            If given, only pixels where this mask is True are constrained. Other pixels
            are left unchanged from `psi`. Defaults to the noise model's valid-pixel
            mask combined with its measured-intensity threshold.
        forward_model : PlanarPtychographyForwardModel, optional
            Supplies detector response and crop geometry for the projection.
            If omitted, measurements must be on the wave grid and are assumed
            to have no blur, gain or offset correction, or crop.

        Returns
        -------
        Tensor
            Exit wave with the measured total intensity, or the inverse-response
            intensity when a response map is present, on constrained detector pixels.
        """

        wave_shape = psi.shape[-2:]
        same_grid = wave_shape == actual_pattern_intensity.shape[-2:]
        target = actual_pattern_intensity
        identity_response = True
        factor = getattr(forward_model, "simulated_intensity_binning_factor", 1)
        if forward_model is not None:
            if forward_model.diffraction_pattern_blur_sigma is not None:
                raise ValueError(
                    "Magnitude projection requires diffraction_pattern_blur_sigma=None. "
                    "Use LSQML or autodiff for blur."
                )
            response = forward_model.detector_response
            identity_response = response.is_identity
            if not identity_response:
                target = (target - response.offset) / response.gain
        elif not same_grid:
            raise ValueError(
                "Pass forward_model to magnitude projection when detector and wave grids differ."
            )
        target = target.clamp_min(0)
        mask = (
            get_constrained_pixel_mask(
                self.valid_pixel_mask, self.exclude_measured_pixels_below,
                actual_pattern_intensity,
            )
            if constrained_pixel_mask is None else constrained_pixel_mask
        )
        if forward_model is not None:
            binned_shape = (wave_shape[0] // factor, wave_shape[1] // factor)
            target = forward_model.detector_crop_adjoint(target, binned_shape)
            mask = forward_model.detector_crop_adjoint(mask, binned_shape)
        intensity = ip.sum_bin_2d(psi.abs().square().sum(1), factor)
        if identity_response and same_grid:
            # Preserve the original same-grid amplitude stabilization.
            psi_prime = (
                psi / (intensity.sqrt()[:, None] + 1e-7) * (target + 1e-7).sqrt()[:, None]
            )
        else:
            scale = (target / torch.where(intensity > 0, intensity, 1)).sqrt()
            psi_prime = psi * ip.sum_bin_2d(scale, factor, adjoint=True)[:, None]
            # A zero wave has no phase; choose the first mode to satisfy the norm.
            psi_prime[:, 0] = torch.where(
                ip.sum_bin_2d(intensity > 0, factor, adjoint=True),
                psi_prime[:, 0],
                ip.sum_bin_2d((target / factor**2).sqrt(), factor, adjoint=True),
            )
        mask = ip.sum_bin_2d(mask, factor, adjoint=True)
        return torch.where(mask[:, None] if mask.ndim == 3 else mask, psi_prime, psi)

    def backward(self, *args, **kwargs):
        raise NotImplementedError

    def backward_to_intensity(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        """Return the masked, unnormalized NLL derivative on the detector grid."""
        raise NotImplementedError

    @timer()
    def backward_to_psi_far(
        self,
        y_pred: Tensor,
        y_true: Tensor,
        psi_far: Tensor,
        *,
        forward_model: Optional[PlanarPtychographyForwardModel] = None,
    ) -> Tensor:
        """Return the unnormalized Wirtinger NLL gradient of the detector wave.

        For I=sum_j|psi_j|^2 and y=m*B(C(S(I)))+b, compose the masked likelihood
        derivative with the detector Jacobian adjoint:
        dL/dpsi_j* = psi_j * S* C* B* (m * dL/dy).
        The offset enters through y_pred and has zero derivative with respect to psi.
        Binning, crop, blur, gain and their coordinate conventions are supplied by
        forward_model. The noise model owns this complete chain-rule calculation.

        Omitting forward_model assumes an identity detector on the wave grid.
        Pass it whenever prediction includes binning, cropping, blur or a response map.
        The return value has the shape of psi_far, including its probe-mode
        dimension, and uses the noise model's usual denominator stabilization.
        """
        gradient = self.backward_to_intensity(y_pred, y_true)
        if forward_model is not None:
            gradient = forward_model.intensity_to_detector_adjoint(
                gradient, psi_far.shape[-2:]
            )
        elif tuple(gradient.shape[-2:]) != tuple(psi_far.shape[-2:]):
            raise ValueError(
                "Pass forward_model to backward_to_psi_far when detector and wave grids differ."
            )
        return gradient[:, None] * psi_far


class MagnitudeMeanSquaredNoiseModel(NoiseModel):
    """Mean squared amplitude residual for intensity inputs.

    The NLL is MSE(sqrt(y_pred + 1e-7), sqrt(y_true + 1e-7)), with the
    requested reduction. Callers select constrained pixels before evaluation.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.loss_function = MSELossOfSqrt()

    def nll(self, y_pred: Tensor, y_true: Tensor, reduction: str = "mean") -> Tensor:
        validate_predicted_intensity(y_pred)
        return torch.nn.functional.mse_loss(
            torch.sqrt(y_pred + self.loss_function.eps),
            torch.sqrt(y_true + self.loss_function.eps),
            reduction=reduction,
        )


class GaussianNoiseModel(MagnitudeMeanSquaredNoiseModel):
    def __init__(self, sigma: float = 0.5, eps: float = 1e-9, *args, **kwargs) -> None:
        super().__init__(eps=eps, *args, **kwargs)
        self.noise_statistics = "gaussian"
        self.sigma = sigma

    def nll(self, y_pred: Tensor, y_true: Tensor, reduction: str = "mean") -> Tensor:
        # This is averaged over all pixels, so it differs from Eq. 11a in Odstrcil (2018)
        # by a factor of 1 / y_pred.numel().
        return super().nll(y_pred, y_true, reduction=reduction) / self.sigma**2 * 0.5


class PtychographyGaussianNoiseModel(GaussianNoiseModel):
    def __init__(self, sigma: float = 0.5, eps: float = 1e-9, *args, **kwargs) -> None:
        super().__init__(sigma=sigma, eps=eps, *args, **kwargs)

    def backward_to_intensity(self, y_pred, y_true):
        """Unnormalized NLL derivative on the measured detector-intensity grid."""
        mask = get_constrained_pixel_mask(
            self.valid_pixel_mask,
            self.exclude_measured_pixels_below, y_true,
        )
        validate_predicted_intensity(y_pred[mask])
        g = 1 - torch.sqrt(y_true) / (torch.sqrt(y_pred) + self.eps)
        g = torch.where(mask, g, 0)
        w = 1 / (2 * self.sigma) ** 2
        return 2 * w * g


class PoissonNoiseModel(NoiseModel):
    def __init__(self, eps: float = 1e-6, *args, **kwargs) -> None:
        super().__init__(eps=eps, *args, **kwargs)
        self.noise_statistics = "poisson"
        self.loss_function = torch.nn.PoissonNLLLoss(log_input=False)

    def nll(self, y_pred: Tensor, y_true: Tensor, reduction: str = "mean") -> Tensor:
        # This is averaged over all pixels, so it differs from Eq. 11a in Odstrcil (2018)
        # by a factor of 1 / y_pred.numel().
        validate_predicted_intensity(y_pred)
        loss = torch.nn.functional.poisson_nll_loss(
            y_pred, y_true, log_input=False, eps=self.loss_function.eps, reduction=reduction
        )
        return loss


class PtychographyPoissonNoiseModel(PoissonNoiseModel):
    def __init__(self, eps: float = 1e-6, *args, **kwargs) -> None:
        super().__init__(eps=eps, *args, **kwargs)

    def backward_to_intensity(self, y_pred, y_true):
        """Unnormalized NLL derivative on the measured detector-intensity grid."""
        mask = get_constrained_pixel_mask(
            self.valid_pixel_mask,
            self.exclude_measured_pixels_below, y_true,
        )
        validate_predicted_intensity(y_pred[mask])
        g = 1 - y_true / (y_pred + self.eps)
        return torch.where(mask, g, 0)
