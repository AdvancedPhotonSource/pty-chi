# Copyright © 2025 UChicago Argonne, LLC All right reserved
# Full license accessible at https://github.com//AdvancedPhotonSource/pty-chi/blob/main/LICENSE

from typing import Literal, Optional, Tuple, Union, Callable

import torch
import numpy as np

from ptychi.timing.timer_utils import timer

_use_double_precision_for_fft = True
_allow_nondeterministic_algorithms = False


@timer()
def trim_mean(
    x: torch.Tensor, 
    fraction: float = 0.1, 
    dim: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdim: bool = False
) -> torch.Tensor:
    """
    Calculate a trimmed mean using MATLAB ``trimmean`` rounding semantics.

    Parameters
    ----------
    x : Tensor
        Input tensor.
    fraction : float, optional
        The total fraction to trim, split equally between the lowest and highest
        values. Must be between 0 and 1. Default is 0.1.
    dim : int or tuple of int, optional
        The axis/axes along which to calculate the mean.

    Returns
    -------
    trimmed_mean : tensor
        The trimmed mean. NaN values are omitted; a slice with no remaining values
        returns NaN.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")

    if dim is None or dim == ():
        dims = tuple(range(x.ndim))
    else:
        requested_dims = (dim,) if isinstance(dim, int) else tuple(dim)
        if x.ndim == 0:
            if any(d not in (-1, 0) for d in requested_dims):
                raise IndexError(f"Dimension out of range for scalar tensor: {requested_dims}")
            dims = ()
        else:
            if any(d < -x.ndim or d >= x.ndim for d in requested_dims):
                raise IndexError(
                    f"Dimension out of range for tensor with {x.ndim} dimensions: {requested_dims}"
                )
            dims = tuple(d % x.ndim for d in requested_dims)
    if len(set(dims)) != len(dims):
        raise ValueError("dim must not contain duplicate dimensions")

    remaining_dims = tuple(d for d in range(x.ndim) if d not in dims)
    remaining_shape = tuple(x.shape[d] for d in remaining_dims)
    flattened = x.permute(remaining_dims + dims).reshape(*remaining_shape, -1)

    nan_mask = torch.isnan(flattened)
    if x.is_floating_point():
        values = torch.where(
            nan_mask,
            torch.full((), torch.inf, device=x.device, dtype=x.dtype),
            flattened,
        )
    else:
        values = flattened
    values = torch.sort(values, dim=-1).values

    valid_count = torch.sum(~nan_mask, dim=-1, keepdim=True)
    # MATLAB's default round(k - eps(k)) is round-half-down for nonnegative k.
    trim_count = torch.ceil(
        valid_count.to(torch.float64) * fraction / 2 - 0.5
    ).to(torch.int64)
    ranks = torch.arange(values.shape[-1], device=x.device)
    keep = (ranks >= trim_count) & (ranks < valid_count - trim_count)

    trimmed_sum = torch.sum(
        torch.where(keep, values, torch.zeros((), device=x.device, dtype=x.dtype)),
        dim=-1,
    )
    trimmed_mean = trimmed_sum / (valid_count.squeeze(-1) - 2 * trim_count.squeeze(-1))

    if keepdim:
        output_shape = tuple(1 if d in dims else x.shape[d] for d in range(x.ndim))
        return trimmed_mean.reshape(output_shape)
    return trimmed_mean
    
    
def get_use_double_precision_for_fft():
    return _use_double_precision_for_fft


def set_use_double_precision_for_fft(use_double_precision_for_fft: bool):
    global _use_double_precision_for_fft
    _use_double_precision_for_fft = use_double_precision_for_fft
    
    
def get_allow_nondeterministic_algorithms():
    return _allow_nondeterministic_algorithms


def set_allow_nondeterministic_algorithms(allow: bool):
    global _allow_nondeterministic_algorithms
    _allow_nondeterministic_algorithms = allow


def angle(x: torch.Tensor, eps=1e-5) -> torch.Tensor:
    """
    A stable version of `torch.angle()`, which calculates
    arctan(imag / (real + eps)) to prevent unstable results when
    the real part is small (so that the ratio dangles between -inf
    and inf).

    Parameters
    ----------
    x : torch.Tensor
        The complex tensor as input.
    eps : float
        The stablization constant.

    Returns
    -------
    torch.Tensor
        The phase of the complex tensor.
    """
    return torch.atan2(x.imag, x.real + eps)


@timer()
def orthogonalize_gs(
    x: torch.Tensor,
    dim: Union[int, Tuple[int, ...]] = -1,
    group_dim: Union[int, None] = None,
    return_transform: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Gram-schmidt orthogonalization for complex arrays. Adapted from
    Tike (https://github.com/AdvancedPhotonSource/tike).

    Parameters
    ----------
    x : Tensor
        Data to be orthogonalized.
    dim : int or tuple of int, optional
        The axis/axes to be orthogonalized. By default only the last axis is
        orthogonalized. If axis is a tuple, then the number of orthogonal
        vectors is the length of the last dimension not included in axis. The
        other dimensions are broadcast.
    group_dim : int, optional
        The axis along which to orthogonalize. Other dimensions are broadcast.
    return_transform : bool, optional
        Also return the matrix acting on the mode axis, with shape
        ``(*batch_shape, n_modes, n_modes)``.

    Returns
    -------
    Tensor
        Orthogonalized data.
    """
    x, dim, group_dim = _prepare_data_for_orthogonalization(x, dim, group_dim, move_group_dim_to=0)
    u = x.clone()
    if return_transform:
        transform = torch.eye(len(x), dtype=x.dtype, device=x.device)
        transform = transform.reshape(len(x), *([1] * (x.ndim - 1)), len(x))
        shape = [1 if d in dim else x.shape[d] for d in range(1, x.ndim)]
        transform = transform.expand(len(x), *shape, len(x)).clone()
    for i in range(1, len(x)):
        basis = u[i - 1 : i]
        denominator = inner(basis, basis, dim=dim, keepdims=True)
        denominator = torch.where(denominator == 0, torch.full_like(denominator, 1e-5), denominator)
        coefficient = inner(x[i:], basis, dim=dim, keepdims=True) / denominator
        u[i:] -= coefficient * basis
        if return_transform:
            transform[i:] -= coefficient[..., None] * transform[i - 1 : i]
    if return_transform:
        return torch.moveaxis(u, 0, group_dim), transform.squeeze(dim).movedim(0, -2)
    return torch.moveaxis(u, 0, group_dim)


@timer()
def orthogonalize_svd(
    x: torch.Tensor,
    dim: Union[int, Tuple[int, ...]] = -1,
    group_dim: Union[int, None] = None,
    preserve_norm: bool = False,
    return_transform: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    SVD orthogonalization for complex arrays. Adapted from PtychoShelves (probe_modes_ortho.m).

    Parameters
    ----------
    x : Tensor
        Data to be orthogonalized.
    dim : int or tuple of int, optional
        The axis/axes to be orthogonalized. By default only the last axis is
        orthogonalized. If axis is a tuple, then the number of orthogonal
        vectors is the length of the last dimension not included in axis. The
        other dimensions are broadcast.
    group_dim : int, optional
        The axis along which to orthogonalize. Other dimensions are broadcast.
    return_transform : bool, optional
        Also return the matrix acting on the mode axis, with shape
        ``(*batch_shape, n_modes, n_modes)``.

    Returns
    -------
    Tensor
        Orthogonalized data.
    """
    x, dim, group_dim = _prepare_data_for_orthogonalization(
        x, dim, group_dim, move_group_dim_to=None
    )
    if preserve_norm:
        orig_norm = norm(x, dim=list(dim) + [group_dim], keepdims=True)

    # Move group_dim to the end, and move dim right before group_dim.
    x = torch.moveaxis(x, list(sorted(dim)) + [group_dim], list(range(-len(dim) - 1, 0)))
    group_dim_shape = [x.shape[-1]]
    dim_shape = list(x.shape[-(len(dim) + 1) : -1])
    batch_dim_shape = list(x.shape[: -(len(dim) + 1)])

    # Now the axes of x is rearranged to (bcast_dims, *dim, group_dim).
    # Straighten dimensions given by `dim`.`
    # Shape of x:        (bcast_dims_shape, prod(dim_shape), group_dim_shape)
    x = x.reshape(batch_dim_shape + [-1] + group_dim_shape)
    
    # Use higher precision.
    orig_dtype = x.dtype
    if orig_dtype.is_complex:
        x = x.type(torch.complex128)
    else:
        x = x.type(torch.float64)

    # Creat an shape(group_dim) x shape(group_dim) covariance matrix and eigendecompose it.
    if x.ndim == 2:
        covmat = x.transpose(-1, -2) @ x.conj()
    else:
        covmat = torch.bmm(x.transpose(-1, -2), x.conj())

    evals, evecs = torch.linalg.eig(covmat)

    sorted_inds = torch.argsort(evals.abs(), dim=-1, descending=True)
    # Shape of evecs:    (bcast_dims_shape, group_dim_shape, group_dim_shape)
    evecs = torch.gather(
        evecs,
        dim=-1,
        index=sorted_inds[..., None, :].repeat(*([1] * (evecs.ndim - 2)), evecs.shape[-2], 1),
    )

    if x.ndim == 2:
        x = x @ evecs.conj()
    else:
        x = torch.bmm(x, evecs.conj())

    # Restore u to the original shape.
    # Unflatten `dim`.
    x = x.reshape(batch_dim_shape + dim_shape + group_dim_shape)
    # Then, Move `group_dim` and `dim` back.
    x = torch.moveaxis(x, list(range(-len(dim) - 1, 0)), list(sorted(dim)) + [group_dim])

    if preserve_norm:
        new_norm = norm(x, dim=list(dim) + [group_dim], keepdims=True)
        x = x * (orig_norm / new_norm)

    if return_transform:
        transform = evecs.mH
        if preserve_norm:
            scale = (orig_norm / new_norm).squeeze(tuple(dim) + (group_dim,))
            transform = transform * scale[..., None, None]
        return x.type(orig_dtype), transform.type(orig_dtype)
    return x.type(orig_dtype)


def project(a, b, dim=None, eps=1e-5):
    """Return complex vector projection of a onto b for along given axis."""
    denominator = inner(b, b, dim=dim, keepdims=True)
    denominator = torch.where(denominator == 0, torch.full_like(denominator, eps), denominator)
    projected_length = inner(a, b, dim=dim, keepdims=True) / denominator
    return projected_length * b

def inner(x, y, dim=None, keepdims=False):
    """Return the complex inner product; the order of the operands matters."""
    return (x * y.conj()).sum(dim, keepdims=keepdims)


def abs2(x):
    """Return squared magnitude without materializing `abs(x)` first."""
    if x.dtype.is_complex:
        return (x * x.conj()).real
    return x * x


def mnorm(x, dim=-1, keepdims=False):
    """Return the vector 2-norm of x but replace sum with mean."""
    return torch.sqrt(torch.mean(abs2(x), dim=dim, keepdims=keepdims))


def norm(x, dim=-1, keepdims=False):
    """Return the vector 2-norm of x along given axis."""
    return torch.sqrt(torch.sum(abs2(x), dim=dim, keepdims=keepdims))


def _prepare_data_for_orthogonalization(
    x: torch.Tensor,
    dim: Union[int, Tuple[int, ...]] = -1,
    group_dim: Union[int, None] = None,
    move_group_dim_to: Optional[Union[int, Literal["before_dim"]]] = None,
) -> Tuple[torch.Tensor, Tuple[int, ...], int]:
    """
    Find `dim` and `group_dim`.
    Permute the axes of x, such that group_dim is at the front.
    """
    # If dim contains negative indices, convert them to positive indices.
    try:
        dim = tuple(a % x.ndim for a in dim)
    except TypeError:
        dim = (dim % x.ndim,)
    # Find group_dim, the last dimension not included in axis; we iterate over N
    # vectors in the Gram-schmidt algorithm. Dimensions that are not N or
    # included in axis are leading dimensions for broadcasting.
    if group_dim is None:
        group_dim = x.ndim - 1
        while group_dim in dim:
            group_dim -= 1
    group_dim = group_dim % x.ndim
    if group_dim in dim:
        raise ValueError("Cannot orthogonalize a single vector.")
    if move_group_dim_to is not None:
        if move_group_dim_to == "before_dim":
            x = torch.moveaxis(x, group_dim, min(dim) - 1)
        else:
            x = torch.moveaxis(x, group_dim, move_group_dim_to)
    return x, dim, group_dim


def polyfit(x: torch.Tensor, y: torch.Tensor, deg: int = 1):
    """
    Fit a polynomial to the data and return the coefficients
    from high to low order.
    
    Parameters
    ----------
    x : torch.Tensor
        The independent variable.
    y : torch.Tensor
        The dependent variable.
    deg : int
        The degree of the polynomial to fit.
    
    Returns
    -------
    torch.Tensor
        The coefficients of the polynomial.
    """
    x_powers = x[:, None] ** torch.arange(deg, -1, -1)
    return torch.linalg.lstsq(x_powers, y, rcond=None)[0]


def polyval(x: torch.Tensor, coeffs: torch.Tensor):
    """
    Evaluate a polynomial at the given points.
    
    Parameters
    ----------
    x : torch.Tensor
        The independent variable.
    coeffs : torch.Tensor
        The coefficients of the polynomial from high to low order.
    
    Returns
    -------
    torch.Tensor
        The values of the polynomial at the given points.
    """
    return (coeffs * x.view(-1, 1) ** torch.arange(len(coeffs) - 1, -1, -1)).sum(1)


def real_dtype_to_complex(dtype: torch.dtype) -> torch.dtype:
    """Convert a real dtype to a complex dtype with the same precision.
    If a complex dtype is provided, it is returned unchanged.

    Parameters
    ----------
    dtype : torch.dtype
        The real dtype to convert.

    Returns
    -------
    torch.dtype
        The complex dtype with the same precision.
    """
    if dtype.is_complex:
        return dtype
    elif dtype == torch.float64:
        return torch.complex128
    elif dtype == torch.float32:
        return torch.complex64
    elif dtype == torch.float16:
        return torch.complex32
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    

def complex_dtype_to_real(dtype: torch.dtype) -> torch.dtype:
    """Convert a complex dtype to a real dtype with the same precision.
    If a real dtype is provided, it is returned unchanged.

    Parameters
    ----------
    dtype : torch.dtype
        The complex dtype to convert.

    Returns
    -------
    torch.dtype
        The real dtype with the same precision.
    """
    if not dtype.is_complex:
        return dtype
    elif dtype == torch.complex128:
        return torch.float64
    elif dtype == torch.complex64:
        return torch.float32
    elif dtype == torch.complex32:
        return torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def fft2_precise(x, norm=None):
    """
    2D FFT with double precision.
    """
    if get_use_double_precision_for_fft():
        final_dtype = real_dtype_to_complex(x.dtype)
        return torch.fft.fft2(x.type(torch.complex128), norm=norm).type(final_dtype)
    else:
        return torch.fft.fft2(x, norm=norm)


def ifft2_precise(x, norm=None):
    """
    2D FFT with double precision.
    """
    if get_use_double_precision_for_fft():
        final_dtype = real_dtype_to_complex(x.dtype)
        return torch.fft.ifft2(x.type(torch.complex128), norm=norm).type(final_dtype)
    else:
        return torch.fft.ifft2(x, norm=norm)


def is_all_integer(x: torch.Tensor) -> bool:
    """Check if all elements in a tensor are integers."""
    return torch.allclose(torch.eq(x, torch.round(x)), atol=1e-7)


def masked_argmax(
    x: torch.Tensor | np.ndarray, 
    mask: torch.Tensor | np.ndarray
) -> torch.Tensor | np.ndarray:
    """
    Find the index of the maximum value in a tensor within a mask.
    
    This function works for both torch and numpy arrays.
    
    Parameters
    ----------
    x : torch.Tensor | np.ndarray
        The input tensor.
    mask : torch.Tensor | np.ndarray
        The mask. Search is only performed within the masked region.
    
    Returns
    -------
    torch.Tensor | np.ndarray
        The index of the maximum value in the tensor within the mask.
    """
    if isinstance(x, torch.Tensor):
        x = torch.where(mask, x, -torch.inf)
        return torch.argmax(x)
    else:
        x = np.where(mask, x, -np.inf)
        return np.argmax(x)


def masked_argmin(
    x: torch.Tensor | np.ndarray, 
    mask: torch.Tensor | np.ndarray
) -> torch.Tensor | np.ndarray:
    """
    Find the index of the minimum value in a tensor within a mask.
    
    This function works for both torch and numpy arrays.
    
    Parameters
    ----------
    x : torch.Tensor | np.ndarray
        The input tensor.
    mask : torch.Tensor | np.ndarray
        The mask. Search is only performed within the masked region.
    
    Returns
    -------
    torch.Tensor | np.ndarray
        The index of the minimum value in the tensor within the mask.
    """
    if isinstance(x, torch.Tensor):
        x = torch.where(mask, x, torch.inf)
        return torch.argmin(x)
    else:
        x = np.where(mask, x, np.inf)
        return np.argmin(x)


def decompose_2x2_affine_transform_matrix(
    m: torch.Tensor
) -> torch.Tensor:
    """Decompose a 2x2 affine transformation matrix (without translation) into 
    scale, asymmetry, rotation, and shear.
    
    Let x1, x2, x3, x4 be the scale, asymmetry, rotation, and shear. The affine
    transformation matrix is decomposed into
    x1 * ((1+x2/2, 0     )  * ((cos x3,  sin x3)  * ((1,      0)
          (0,      1-x2/2))    (-sin x3, cos x3))    (tan x4, 1))
    and the 
    """
    def f(x):
        y = torch.stack([
            (1 + x[1] / 2) * (torch.cos(x[2]) + torch.sin(x[2]) * torch.tan(x[3])),
            (1 + x[1] / 2) * torch.sin(x[2]),
            (1 - x[1] / 2) * (-torch.sin(x[2]) + torch.cos(x[2]) * torch.tan(x[3])),
            (1 - x[1] / 2) * torch.cos(x[2])
        ]) * x[0]
        return y
    x = nonlinear_lsq(torch.tensor([1.0, 0.0, 0.0, 0.0]), m.reshape(-1), f)
    return x


def compose_2x2_affine_transform_matrix(
    scale: torch.Tensor,
    asymmetry: torch.Tensor,
    rotation: torch.Tensor,
    shear: torch.Tensor
) -> torch.Tensor:
    """
    Compose a 2x2 affine transformation matrix from scale, asymmetry, rotation, and shear.
    """
    x = [scale, asymmetry, rotation, shear]
    m = torch.stack([
        (1 + x[1] / 2) * (torch.cos(x[2]) + torch.sin(x[2]) * torch.tan(x[3])),
        (1 + x[1] / 2) * torch.sin(x[2]),
        (1 - x[1] / 2) * (-torch.sin(x[2]) + torch.cos(x[2]) * torch.tan(x[3])),
        (1 - x[1] / 2) * torch.cos(x[2])
    ]) * x[0]
    return m.reshape(2, 2)


def nonlinear_lsq(
    x0: torch.Tensor,
    y: torch.Tensor,
    f: Callable[[torch.Tensor], torch.Tensor],
    n_iter: int = 20,
    **kwargs
) -> torch.Tensor:
    """Solve a nonlinear least squares problem.
    
    Parameters
    ----------
    x0 : torch.Tensor
        The initial guess for the solution.
    y : torch.Tensor
        The data.
    f : Callable[torch.Tensor, torch.Tensor]
        The function to minimize.
    """
    x = x0.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([x], **kwargs)
    loss_history = []
    
    def compute_loss():
        return ((y - f(x)).abs() ** 2).sum()
    
    def closure():
        optimizer.zero_grad()
        loss = compute_loss()
        loss.backward()
        return loss
    
    for _ in range(n_iter):
        loss_history.append(compute_loss().item())
        optimizer.step(closure)
    
    # Convergence check.
    loss_history = torch.tensor(loss_history)
    window_size = max(len(loss_history) // 10, 1)
    avg_loss_1 = loss_history[-window_size:].mean()
    avg_loss_2 = loss_history[-2 * window_size:-window_size].mean()
    if torch.abs(avg_loss_2) > 0 and avg_loss_1 / avg_loss_2 > 1.1:
        raise ValueError("Non-linear least squares did not converge.")
    return x.detach()


def fit_linear_transform_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fit a linear transformation matrix A, so that y = A @ x.
    
    Parameters
    ----------
    x : torch.Tensor
        A (n_points, n_features_in) tensor of input data.
    y : torch.Tensor
        A (n_points, n_features_out) tensor of output data.
    
    Returns
    -------
    torch.Tensor
        The linear transformation matrix.
    """
    a_mat = torch.linalg.lstsq(x, y, rcond=None)[0]
    return a_mat

  
def reprod(a, b):
    """
    Real part of the product of 2 arrays
    """
    return a.real * b.real + a.imag * b.imag


def redot(a, b, axis=None):
    """
    Real part of the dot product of 2 arrays
    """
    batched = axis == tuple(range(1, a.ndim))
    if not (axis is None or batched) or a.shape != b.shape or a.dtype != b.dtype:
        return torch.sum(reprod(a, b), dim=axis)
    a, b = torch.view_as_real(a.resolve_conj()), torch.view_as_real(b.resolve_conj())
    if axis is None:
        return torch.dot(a.reshape(-1), b.reshape(-1))
    n = a.shape[0]
    return torch.bmm(a.reshape(n, 1, -1), b.reshape(n, -1, 1)).view(n)


def mad(x: torch.Tensor, dim=None):
    """
    Mean absolute deviation
    """
    return torch.mean(torch.abs(x - torch.mean(x, dim=dim)), dim=dim)
