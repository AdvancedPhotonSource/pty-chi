# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

from typing import Union, TYPE_CHECKING, Optional
import logging

import torch
import torch.distributed as dist
from torch import Tensor

import ptychi.data_structures.base as dsbase
import ptychi.image_proc as ip
import ptychi.maths as pmath
from ptychi.timing.timer_utils import timer

if TYPE_CHECKING:
    import ptychi.api as api
    from ptychi.data_structures.probe import Probe

logger = logging.getLogger(__name__)


def _mean_over_positions(values: Tensor, global_batch_size: int | None) -> Tensor:
    """Average over dimension zero. A global size indicates rank-local rows."""
    if global_batch_size is None:
        return values.mean(dim=0)
    total = values.sum(dim=0)
    dist.all_reduce(total)
    return total / global_batch_size


class OPRModeWeights(dsbase.ReconstructParameter):
    # TODO: update_relaxation is only used for LSQML. We should create dataclasses
    # to contain additional options for ReconstructParameter classes, and subclass them for specific
    # reconstruction algorithms - for example, OPRModeWeightsOptions -> LSQMLOPRModeWeightsOptions.
    options: "api.options.base.OPRModeWeightsOptions"

    def __init__(
        self,
        *args,
        name="opr_weights",
        options: "api.options.base.OPRModeWeightsOptions" = None,
        **kwargs,
    ):
        """
        Weights of OPR modes for each scan point.

        Parameters
        ----------
        name : str
            Name of the parameter.
        update_relaxation : float
            Relaxation factor, or effectively the step size, for the update step in LSQML.
        """
        super().__init__(*args, name=name, options=options, is_complex=False, **kwargs)
        if len(self.shape) != 2:
            raise ValueError("OPR weights must be of shape (n_scan_points, n_opr_modes).")

        if self.optimizable:
            if not (options.optimize_eigenmode_weights or options.optimize_intensity_variation):
                raise ValueError(
                    "When OPRModeWeights is optimizable, at least 1 of "
                    "optimize_eigenmode_weights and optimize_intensity_variation "
                    "should be set to True."
                )

        self.optimize_eigenmode_weights = options.optimize_eigenmode_weights
        self.optimize_intensity_variation = options.optimize_intensity_variation

    @property
    def n_opr_modes(self):
        return self.tensor.shape[1]

    @property
    def n_scan_points(self):
        return self.tensor.shape[0]

    @property
    def n_eigenmodes(self):
        return self.tensor.shape[1] - 1

    def build_optimizer(self):
        if self.optimizer_class is None:
            return
        if self.optimizable:
            if isinstance(self.tensor, dsbase.ComplexTensor):
                self.optimizer = self.optimizer_class([self.tensor.data], **self.optimizer_params)
            else:
                self.optimizer = self.optimizer_class([self.tensor], **self.optimizer_params)
            self.build_step_size_scheduler()

    def get_weights(self, indices: Union[tuple[int, ...], slice]) -> Tensor:
        return self.data[indices]

    def optimization_enabled(self, epoch: int):
        enabled = super().optimization_enabled(epoch)
        return enabled and (self.optimize_eigenmode_weights or self.optimize_intensity_variation)

    def eigenmode_weight_optimization_enabled(self, epoch: int):
        enabled = super().optimization_enabled(epoch)
        return enabled and self.optimize_eigenmode_weights

    def intensity_variation_optimization_enabled(self, epoch: int):
        enabled = super().optimization_enabled(epoch)
        return enabled and self.optimize_intensity_variation

    @torch.no_grad()
    def apply_primary_mode_weight_floor(self):
        floor = self.options.primary_mode_weight_floor
        if floor is None:
            return
        weights = self.data
        weights[:, 0].clamp_(min=floor)
        self.set_data(weights)

    def step_optimizer(self, *args, **kwargs):
        super().step_optimizer(*args, **kwargs)
        self.apply_primary_mode_weight_floor()

    @torch.no_grad()
    def normalize_intensity_variation(self, probe: "Probe"):
        """
        Normalize the primary (0th) OPR mode weights to a mean of 1, moving the mean
        into the primary OPR mode of the first incoherent mode so that the unique
        probes are unchanged.
        """
        if not probe.has_multiple_opr_modes:
            return
        weights = self.data
        mean_weight = weights[:, 0].mean()
        if not (torch.isfinite(mean_weight) and mean_weight > 0):
            logger.warning(
                "Intensity variation normalization skipped because the mean primary "
                "OPR mode weight is {}.".format(mean_weight.item())
            )
            return
        weights[:, 0] = weights[:, 0] / mean_weight
        self.set_data(weights)
        probe.set_data(
            probe.get_mode_and_opr_mode(mode=0, opr_mode=0) * mean_weight, slicer=(0, 0)
        )

    def process_optimizer_gradients(self) -> None:
        if self.tensor.grad is None:
            return
        if not self.optimize_intensity_variation:
            self.tensor.grad[:, 0] = 0
        if not self.optimize_eigenmode_weights:
            self.tensor.grad[:, 1:] = 0

    @timer()
    def update_variable_probe(
        self,
        probe: "Probe",
        indices: Tensor,
        chi: Tensor,
        delta_p_i: Tensor,
        delta_p_hat: Tensor,
        obj_patches: Tensor,
        current_epoch: int,
        probe_mode_index: Optional[int] = None,
        apply_updates: bool = True,
        global_indices: Tensor | None = None,
    ):
        """Update the OPR mode weights and eigenmodes of the probe.

        Parameters
        ----------
        apply_updates : bool
            If True, the data of the probe and OPR weights are modified with the
            update vectors. Otherwise, the update vectors will be saved in the
            ``grad`` attribute of the probe and OPR weight objects.
        global_indices : Tensor, optional
            Indices of the whole minibatch when each rank processes a subset.
        """
        # TODO: OPR updates are calculated using chi with uniquely shifted probes, 
        # probe without shift, and probe updates that are adjoint-shifted. This is
        # not accurate, but PtychoShelves does the same. We might need to revisit this.
        mode_slicer = probe._get_probe_mode_slicer(probe_mode_index)
        chi = chi[:, mode_slicer]
        delta_p_i = delta_p_i[:, mode_slicer]
        delta_p_hat = delta_p_hat[mode_slicer]

        if probe.has_multiple_opr_modes and (
            probe.optimization_enabled(current_epoch)
            or (self.eigenmode_weight_optimization_enabled(current_epoch))
        ):
            self.update_opr_probe_modes_and_weights(
                probe, 
                indices, 
                chi, 
                delta_p_i, 
                delta_p_hat, 
                obj_patches, 
                current_epoch,
                apply_updates=apply_updates,
                global_indices=global_indices,
            )

        if self.intensity_variation_optimization_enabled(current_epoch):
            delta_weights_int = self._calculate_intensity_variation_update_direction(
                probe,
                indices,
                chi,
                obj_patches,
            )
            if apply_updates:
                self.set_data(self.data + 0.1 * delta_weights_int)
            else:
                self.set_grad(-0.1 * delta_weights_int, op="add")

        if apply_updates:
            self.apply_primary_mode_weight_floor()

    @timer()
    def update_opr_probe_modes_and_weights(
        self,
        probe: "Probe",
        indices: Tensor,
        chi: Tensor,
        delta_p_i: Tensor,
        delta_p_hat: Tensor,
        obj_patches: Tensor,
        current_epoch: int,
        apply_updates: bool = True,
        global_indices: Tensor | None = None,
    ):
        """
        Update the eigenmodes of the first incoherent mode of the probe, and update the OPR mode weights.

        This implementation is adapted from PtychoShelves code (update_variable_probe.m) and has some
        differences from Eq. 31 of Odstrcil (2018).
        
        Parameters
        ----------
        apply_updates : bool
            If True, the data of the probe and OPR weights are modified with the
            update vectors. Otherwise, the update vectors will be saved in the
            ``grad`` attribute of the probe and OPR weight objects.
        global_indices : Tensor, optional
            Full minibatch in a distributed run. Its actual length sets the relaxation
            and the corresponding replicated weights supply the eigenmode projection norm.
        """
        probe_data = probe.data
        weights_data = self.data

        batch_size = len(delta_p_i) if global_indices is None else len(global_indices)
        n_points_total = self.n_scan_points

        # If there is only one sample in the batch, `residue_update` would become 0
        # which causes division by zero error. We skip the update if that's the case.
        if batch_size == 1:
            return

        # FIXME: reduced relax_u/v by a factor of 10 for stability, but PtychoShelves works without this.
        relax_u = min(0.1, batch_size / n_points_total) * probe.options.eigenmode_update_relaxation
        relax_v = self.options.update_relaxation
        # Shape of delta_p_i:       (batch_size, n_probe_modes, h, w)
        # Use only the first incoherent mode
        delta_p_i = delta_p_i[:, 0, :, :]
        delta_p_hat = delta_p_hat[0, :, :]
        residue_update = delta_p_i - delta_p_hat

        # Start from the second OPR mode which is the first after the main mode - i.e., the first eigenmode.
        for i_opr_mode in range(1, probe.n_opr_modes):
            # Just take the first incoherent mode.
            eigenmode_i = probe.get_mode_and_opr_mode(mode=0, opr_mode=i_opr_mode)
            weights_i = weights_data[indices, i_opr_mode]
            eigenmode_i, weights_i = self._calculate_updated_first_eigenmode_and_weight(
                residue_update,
                eigenmode_i,
                weights_i,
                relax_u,
                relax_v,
                obj_patches,
                chi,
                update_eigenmode=probe.optimization_enabled(current_epoch),
                update_weights=self.eigenmode_weight_optimization_enabled(current_epoch),
                global_weights=(
                    weights_data[global_indices, i_opr_mode] if global_indices is not None else None
                ),
            )

            # Project residue on this eigenmode, then subtract it.
            if i_opr_mode < probe.n_opr_modes - 1:
                residue_update = residue_update - pmath.project(
                    residue_update, eigenmode_i, dim=(-2, -1)
                )

            probe_data[i_opr_mode, 0, :, :] = eigenmode_i
            weights_data[indices, i_opr_mode] = weights_i

        if apply_updates:
            if probe.optimization_enabled(current_epoch):
                probe.set_data(probe_data)
            if self.eigenmode_weight_optimization_enabled(current_epoch):
                self.set_data(weights_data)
        else:
            # Gradient is the negative of the update vector.
            probe.set_grad(probe.data - probe_data, op="add")
            self.set_grad(self.data - weights_data, op="add")

    @timer()
    def _calculate_updated_first_eigenmode_and_weight(
        self,
        residue_update: Tensor,
        eigenmode_i: Tensor,
        weights_i: Tensor,
        relax_u: Tensor,
        relax_v: Tensor,
        obj_patches: Tensor,
        chi: Tensor,
        update_eigenmode=True,
        update_weights=True,
        global_weights: Tensor | None = None,
    ):
        # Shape of residue_update:          (batch_size, h, w)
        # Shape of eigenmode_i:             (h, w)
        # Shape of weights_i:               (batch_size,)

        obj_patches = obj_patches[:, 0]

        global_batch_size = None if global_weights is None else len(global_weights)
        if update_eigenmode:
            # The replicated weights supply the whole minibatch norm. Combine the
            # position contributions before normalizing the shared mode direction.
            # FIXME: What happens when weights is zero!?
            norm_sq = pmath.norm(weights_i if global_weights is None else global_weights) ** 2
            proj = ((residue_update.conj() * eigenmode_i).real + weights_i[:, None, None]) / norm_sq
            eigenmode_update = _mean_over_positions(
                residue_update * torch.mean(proj, dim=(-2, -1), keepdim=True), global_batch_size
            )
            update_norm = pmath.mnorm(eigenmode_update.view(-1))
            eps = torch.finfo(update_norm.dtype).eps
            updated_eigenmode = eigenmode_i + relax_u * eigenmode_update / update_norm.clamp_min(eps)
            updated_norm = pmath.mnorm(updated_eigenmode.view(-1))
            # Retain the previous mode for a zero update or near-total cancellation.
            eigenmode_i = torch.where(
                (update_norm > 0) & (updated_norm >= eps),
                updated_eigenmode / updated_norm.clamp_min(eps),
                eigenmode_i,
            )

        if update_weights:
            # Update weights using Eq. 23a.
            # Shape of psi:                     (batch_size, h, w)
            psi = eigenmode_i * obj_patches
            # The denominator can get smaller and smaller as eigenmode_i goes down.
            # Weight update needs to be clamped.
            denom = torch.mean((torch.abs(psi) ** 2), dim=(-2, -1))
            num = torch.mean((chi[:, 0, :, :] * psi.conj()).real, dim=(-2, -1))
            weight_update = num / (denom + 0.1 * _mean_over_positions(denom, global_batch_size))
            # weight_update = weight_update.clamp(max=10)
            weights_i = weights_i + relax_v * weight_update

        return eigenmode_i, weights_i

    @timer()
    def _calculate_intensity_variation_update_direction(
        self,
        probe: "Probe",
        indices: Tensor,
        chi: Tensor,
        obj_patches: Tensor,
    ):
        """
        Update variable intensity scaler - i.e., the OPR mode weight corresponding to the main mode.

        This implementation is adapted from PtychoShelves code (update_variable_probe.m) and has some
        differences from Eq. 31 of Odstrcil (2018).
        """
        # Just take the first slice.
        obj_patches = obj_patches[:, 0]

        mean_probe = probe.get_mode_and_opr_mode(mode=0, opr_mode=0)
        op = obj_patches * mean_probe
        num = torch.real(op.conj() * chi[:, 0, ...])
        denom = op.abs() ** 2
        delta_weights_int_i = torch.sum(num, dim=(-2, -1)) / torch.sum(denom, dim=(-2, -1))
        # Pad it to the same shape as opr_mode_weights.
        delta_weights_int = torch.zeros_like(self.data)
        delta_weights_int[indices, 0] = delta_weights_int_i
        return delta_weights_int

    @timer()
    def smooth_weights(self):
        """
        Smooth the weights with a median filter.
        """
        weights = self.data
        if self.options.smoothing.method == "median":
            if self.n_scan_points < 81:
                logger.warning(
                    "OPR weight smoothing with median filter could "
                    "not run because the number of scan points is less than 81."
                )
                return
            weights = ip.median_filter_1d(weights.T, window_size=81).T
        elif self.options.smoothing.method == "polynomial":
            if self.n_scan_points < self.options.smoothing.polynomial_degree:
                logger.warning(
                    "OPR weight smoothing with polynomial filter could "
                    "not run because the number of scan points is less than the "
                    "polynomial smoothing degree ({}).".format(
                        self.options.smoothing.polynomial_degree
                    )
                )
                return
            inds = torch.arange(self.n_scan_points, device=weights.device, dtype=weights.dtype)
            for i_opr_mode in range(1, self.n_opr_modes):
                weights_current_mode = weights[:, i_opr_mode]
                fit_coeffs = pmath.polyfit(
                    inds, weights_current_mode, deg=self.options.smoothing.polynomial_degree
                )
                weights_smoothed = pmath.polyval(inds, fit_coeffs)
                weights[:, i_opr_mode] = 0.5 * weights_current_mode + 0.5 * weights_smoothed
        self.set_data(weights)

    @timer()
    def remove_outliers(self):
        aevol = torch.abs(self.data)
        weights = torch.min(aevol, 1.5 * torch.quantile(aevol, 0.95)) * torch.sign(self.data)
        self.set_data(weights)
