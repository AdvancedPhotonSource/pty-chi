# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

from enum import StrEnum, auto


class BatchingModes(StrEnum):
    RANDOM = auto()
    COMPACT = auto()
    UNIFORM = auto()


class Optimizers(StrEnum):
    SGD = auto()
    ADAM = auto()
    RMSPROP = auto()
    ADAGRAD = auto()
    ADADELTA = auto()
    LBFGS = auto()
    ASGD = auto()
    SPARSE_ADAM = auto()
    ADAMAX = auto()
    RADAM = auto()
    ADAMW = auto()


class OptimizerClosureModes(StrEnum):
    """Evaluations an optimizer requests from an automatic closure."""

    NONE = auto()
    LOSS = auto()
    LOSS_AND_GRADIENTS = auto()


class LossFunctions(StrEnum):
    MSE = auto()
    POISSON = auto()
    MSE_SQRT = auto()


class Reconstructors(StrEnum):
    base = auto()
    AD_GENERAL = auto()
    AD_PTYCHO = auto()
    LSQML = auto()
    PIE = auto()
    EPIE = auto()
    RPIE = auto()
    MAGPIE = auto()
    DM = auto()
    RAAR = auto()
    BH = auto()


class PositionCorrectionTypes(StrEnum):
    GRADIENT = auto()
    CROSS_CORRELATION = auto()


class NoiseModels(StrEnum):
    GAUSSIAN = auto()
    POISSON = auto()


class ObjProbeJointStepSizeMethods(StrEnum):
    PTYCHOSHELVES = auto()
    REAL_LSQ = auto()


class OrthogonalizationMethods(StrEnum):
    GS = auto()
    SVD = auto()


class ForwardModels(StrEnum):
    base = auto()
    PLANAR_PTYCHOGRAPHY = auto()


class Directions(StrEnum):
    X = auto()
    Y = auto()
    XY = auto()


class Devices(StrEnum):
    CPU = auto()
    GPU = auto()


class Dtypes(StrEnum):
    FLOAT16 = auto()
    FLOAT32 = auto()
    FLOAT64 = auto()


class ImageGradientMethods(StrEnum):
    FOURIER_DIFFERENTIATION = auto()
    FOURIER_SHIFT = auto()
    NEAREST = auto()
    GAUSSIAN = auto()
    
class ImageIntegrationMethods(StrEnum):
    FOURIER = auto()
    DECONVOLUTION = auto()
    DISCRETE = auto()


class PatchInterpolationMethods(StrEnum):
    FOURIER = auto()
    BILINEAR = auto()
    NEAREST = auto()
    CUBIC = auto()


class ShiftOperators(StrEnum):
    AUTO = auto()
    PATCH = auto()
    FULL_OBJECT = auto()


class NearFieldPropagators(StrEnum):
    UNSELECTED = auto()
    ANGULAR_SPECTRUM = auto()
    FRESNEL_TRANSFORM = auto()


class OPRWeightSmoothingMethods(StrEnum):
    MEDIAN = auto()
    POLYNOMIAL = auto()


class AffineDegreesOfFreedom(StrEnum):
    TRANSLATION = auto()
    ROTATION = auto()
    SCALE = auto()
    SHEAR = auto()
    ASYMMETRY = auto()


class DIPModels(StrEnum):
    UNET = auto()
    AUTOENCODER = auto()


class ObjectPosOriginCoordsMethods(StrEnum):
    POSITIONS = auto()
    SUPPORT = auto()
    SPECIFIED = auto()


class MagPhaseComponents(StrEnum):
    MAGNITUDE = auto()
    PHASE = auto()
    BOTH = auto()


class ProbeSupportMethods(StrEnum):
    NONE = auto()
    ELLIPSE = auto()
    RECTANGLE = auto()


class ProbeSmoothingMethods(StrEnum):
    GAUSSIAN = auto()
    MEDIAN = auto()
