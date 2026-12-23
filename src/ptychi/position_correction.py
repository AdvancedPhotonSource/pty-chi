# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

import torch
import torch.distributed as dist
import ptychi.image_proc as ip
import ptychi.api as api
from ptychi.timing.timer_utils import timer


class PositionCorrection:
    """
    Class containing the various position correction functions used to
    calculate updates to the probe positions.
    """

    def __init__(
        self,
        options: "api.options.base.PositionCorrectionOptions" = None,
    ):
        self.options = options

    @timer()
    def get_update(
        self,
        chi: torch.Tensor,
        obj_patches: torch.Tensor,
        delta_o_patches: torch.Tensor,
        unique_probes: torch.Tensor,
        object_step_size: float,
        object_gradients=None,
        distributed=False,
    ):
        """
        Calculate the position update step direction using the selected position correction function.

        Parameters
        ----------
        chi : torch.Tensor
            A (batch_size, n_modes, h, w) tensor of the exit wave update.
        obj_patches : torch.Tensor
            A (batch_size, n_slices, h, w) tensor of patches of the object. The slice dimension
            is only there to maintain the consistency to the general shape of object patches. 
            Correction algorithms only use the first slice. If position correction should be done
            using other slices, pass the correct slice of the object patches to this function as
            `obj_patches[:, i_slice:i_slice + 1]`.
        delta_o_patches : torch.Tensor
            A (batch_size, n_slices or 1, h, w) tensor of patches of the update to be applied to the object.
        unique_probes : torch.Tensor
            A (batch_size, n_modes, h, w) tensor of unique probes for all positions in the batch.
            The mode dimension is only there to maintain the consistency to the general shape of probe
            patches. Correction algorithms only use the first mode.
        object_step_size : float
            The step size/learning rate of the object optimizer.

        object_gradients : tuple[Tensor, Tensor] or callable, optional
            Sampling derivatives (dody, dodx) in probe-pixel units, each with
            shape (batch_size, height, width). A zero-argument callable is
            evaluated only for gradient correction and may return None to use
            the configured patch-gradient approximation.
        distributed : bool
            Whether the positions in this minibatch are split across ranks.

        Returns
        -------
        Tensor
            A (n_positions, 2) tensor of updates to the probe positions.
        """
        if self.options.correction_type is api.PositionCorrectionTypes.GRADIENT:
            if callable(object_gradients):
                object_gradients = object_gradients()
            return self.get_gradient_update(
                chi, obj_patches, unique_probes, object_gradients=object_gradients, distributed=distributed
            )
        elif self.options.correction_type is api.PositionCorrectionTypes.CROSS_CORRELATION:
            return self.get_cross_correlation_update(
                obj_patches, delta_o_patches, unique_probes, object_step_size
            )

    @timer()
    def get_cross_correlation_update(
        self,
        obj_patches: torch.Tensor,
        delta_o_patches: torch.Tensor,
        probe: torch.Tensor,
        object_step_size: float,
    ):
        """
        Use cross-correlation position correction to compute an update to the probe positions.

        Based on the paper:
        - Translation position determination in ptychographic coherent diffraction imaging (2013) - Fucai Zhang
        """
        # Just take the first slice.
        obj_patches = obj_patches[:, 0]
        probe = probe[:, 0]
        delta_o_patches = delta_o_patches[:, 0]
        
        updated_obj_patches = obj_patches + delta_o_patches * object_step_size

        n_positions = len(obj_patches)
        delta_pos = torch.zeros((n_positions, 2))

        probe_thresh = probe.abs().max() * self.options.cross_correlation_probe_threshold
        probe_mask = probe.abs() > probe_thresh

        for i in range(n_positions):
            delta_pos[i] = -ip.find_cross_corr_peak(
                updated_obj_patches[i] * probe_mask[i],
                obj_patches[i] * probe_mask[i],
                scale=self.options.cross_correlation_scale,
                real_space_width=self.options.cross_correlation_real_space_width,
            )

        return delta_pos

    @timer()
    def get_gradient_update(
        self, chi: torch.Tensor, obj_patches: torch.Tensor, probe: torch.Tensor, eps=1e-6,
        object_gradients=None, distributed=False,
    ):
        """
        Calculate the update direction for probe positions. This routine calculates the gradient with regards
        to probe positions themselves, in contrast to the delta of probe caused by a 1-pixel shift as in
        Odstrcil (2018). However, this is the method implemented in both PtychoShelves and Tike.

        Denote probe positions as s. Given dL/dP = -chi * O.conj() (Eq. 24a), dL/ds = dL/dO * dO/ds =
        real(-chi * P.conj() * grad_O.conj()), where grad_O is the spatial gradient of the object in x or y.

        For a sampled object patch O_q(u, v) = O_interp(u + q_y - c_y, v + q_x - c_x),
        the exact position derivative is dO_q/dq_y = (dO_interp/dy)(u + q_y - c_y,
        v + q_x - c_x), and similarly for x. Here O_interp is the interpolant of the
        complete object and c_y, c_x are fixed crop offsets. FULL_OBJECT sampling
        supplies these derivatives through object_gradients, evaluating them before
        cropping; fixed zero-padded margins have zero derivatives.

        PATCH sampling retains the existing gradient estimate from the extracted
        patches to limit computation for large objects in far-field ptychography.
        In particular, Fourier differentiation of a cropped patch uses the patch's
        own periodic interpolant. This generally differs from cropping the derivative
        of the full object's periodic interpolant: cropping and Fourier differentiation
        do not commute. The chain rule is exact, but this patch-gradient estimate is
        approximate.

        TODO: Benchmark exact full-object-interpolant derivatives against the current
        patch-gradient approximation for PATCH sampling, comparing runtime, memory,
        position-refinement accuracy, and reconstruction convergence.
        """
        # Just take the first slice.
        obj_patches = obj_patches[:, 0]
        
        # Take the first mode of probe and chi.
        probe = probe[:, 0, :, :]
        chi_m0 = chi[:, 0, :, :]
        
        if object_gradients is not None:
            dody, dodx = object_gradients
        elif self.options.differentiation_method == api.ImageGradientMethods.GAUSSIAN:
            dody, dodx = ip.gaussian_gradient(obj_patches, sigma=0.33)
        elif self.options.differentiation_method == api.ImageGradientMethods.FOURIER_DIFFERENTIATION:
            dody, dodx = ip.fourier_gradient(obj_patches)
        elif self.options.differentiation_method == api.ImageGradientMethods.FOURIER_SHIFT:
            dody, dodx = ip.fourier_shift_gradient(obj_patches)
        elif self.options.differentiation_method == api.ImageGradientMethods.NEAREST:
            dody, dodx = ip.nearest_neighbor_gradient(obj_patches, "backward")
        pdodx = dodx * probe
        dldx = (torch.real(pdodx.conj() * chi_m0)).sum(-1).sum(-1)
        denom_x = (pdodx.abs() ** 2).sum(-1).sum(-1)

        pdody = dody * probe
        dldy = (torch.real(pdody.conj() * chi_m0)).sum(-1).sum(-1)
        denom_y = (pdody.abs() ** 2).sum(-1).sum(-1)
        # Each axis uses its own maximum over the whole minibatch.
        maxima = torch.stack((denom_y.max(), denom_x.max()))
        if distributed:
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        max_y, max_x = maxima.clamp_min(eps).unbind()
        dldy = dldy / (denom_y + max_y)
        dldx = dldx / (denom_x + max_x)

        delta_pos = torch.stack([dldy, dldx], dim=1)

        return delta_pos
