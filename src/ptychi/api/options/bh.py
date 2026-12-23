# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

from dataclasses import field
from pydantic import Field as PydanticField
from pydantic.dataclasses import dataclass

import ptychi.api.options.base as base
import ptychi.api.options.task as task_options
import ptychi.api.enums as enums


@dataclass
class BHReconstructorOptions(base.ReconstructorOptions):
    method: str = "GD"
    """
    Reconstruction algorithm: 'GD' (Gradient Descent) or 'CG' (Conjugate Gradients). 
    Batch processing should be performed using the GD method, while CG is significantly 
    faster when using a single batch, i.e., when all positions are included in the update.
    """

    def get_reconstructor_type(self) -> enums.Reconstructors:
        return enums.Reconstructors.BH


@dataclass
class BHObjectOptions(base.ObjectOptions):
    pass


@dataclass
class BHProbeOptions(base.ProbeOptions):
    rho: float = PydanticField(default=1, gt=0)
    """
    Step weight of the probe relative to the object, in units of the RMS probe amplitude
    (dimensionless).
    """


@dataclass
class BHProbePositionOptions(base.ProbePositionOptions):
    rho: float = PydanticField(default=0.1, gt=0)
    """
    Step weight of the probe positions relative to the object, in pixels.
    """


@dataclass
class BHOPRModeWeightsOptions(base.OPRModeWeightsOptions):
    pass


@dataclass
class BHOptions(task_options.PtychographyTaskOptions):
    reconstructor_options: BHReconstructorOptions = field(default_factory=BHReconstructorOptions)

    object_options: BHObjectOptions = field(default_factory=BHObjectOptions)

    probe_options: BHProbeOptions = field(default_factory=BHProbeOptions)

    probe_position_options: BHProbePositionOptions = field(default_factory=BHProbePositionOptions)

    opr_mode_weight_options: BHOPRModeWeightsOptions = field(
        default_factory=BHOPRModeWeightsOptions
    )
