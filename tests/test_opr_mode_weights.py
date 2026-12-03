import pytest
import torch

from ptychi.api.options.base import OPRModeWeightsOptions
from ptychi.data_structures.opr_mode_weights import OPRModeWeights


def test_primary_mode_weight_floor_is_applied_after_optimizer_step():
    options = OPRModeWeightsOptions(
        optimizable=True,
        step_size=1,
        primary_mode_weight_floor=0.5,
    )
    weights = OPRModeWeights(data=torch.tensor([[0.6, 0.2], [0.4, -0.2]]), options=options)
    weights.set_grad(torch.tensor([[0.3, 0.1], [0.1, -0.1]]))

    weights.step_optimizer()

    expected = torch.tensor([[0.5, 0.1], [0.5, -0.1]])
    assert torch.allclose(weights.data, expected)


def test_primary_mode_weight_floor_none_does_not_clip():
    options = OPRModeWeightsOptions(optimizable=True, step_size=1)
    weights = OPRModeWeights(data=torch.tensor([[0.6, 0.2]]), options=options)
    weights.set_grad(torch.tensor([[0.3, 0.1]]))

    weights.step_optimizer()

    assert torch.allclose(weights.data, torch.tensor([[0.3, 0.1]]))


@pytest.mark.parametrize(
    "residue_amplitude, mode_amplitude",
    [pytest.param(0.0, 2.0, id="zero-update"), pytest.param(0.5, 1.0, id="cancellation")],
)
def test_degenerate_eigenmode_update_retains_mode_and_updates_weights(
    residue_amplitude, mode_amplitude
):
    weights = OPRModeWeights(
        data=torch.tensor([[1.0, 1.0], [1.0, 3.0]], dtype=torch.float32),
        options=OPRModeWeightsOptions(),
    )
    weights_i = weights.data[:, 1]
    eigenmode = torch.full((2, 2), mode_amplitude, dtype=torch.complex64)
    residue_update = torch.stack((eigenmode, -eigenmode)) * residue_amplitude
    obj_patches = torch.ones((2, 1, 2, 2), dtype=eigenmode.dtype)

    updated_eigenmode, updated_weights = weights._calculate_updated_first_eigenmode_and_weight(
        residue_update,
        eigenmode,
        weights_i,
        relax_u=1.0,
        relax_v=1.0,
        obj_patches=obj_patches,
        chi=torch.ones_like(obj_patches),
    )

    torch.testing.assert_close(updated_eigenmode, eigenmode)
    torch.testing.assert_close(updated_weights, weights_i + 1.0 / (1.1 * mode_amplitude))
