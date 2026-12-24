# --- Numba implementations for CPU acceleration ---
import importlib.util
import platform

import numba
import numpy as np
from cil.optimisation.operators import LinearOperator

_BACKENDS = ("auto", "torch", "numba", "scipy")
_CANONICAL_SPATIAL_LABELS = ("vertical", "horizontal_y", "horizontal_x")
_SPATIAL_LABEL_SET = frozenset(_CANONICAL_SPATIAL_LABELS)


def _normalise_dimension_labels(geometry):
    """Return lowercased dimension label strings, or None if unavailable."""
    labels = getattr(geometry, "dimension_labels", None)
    if labels is None:
        return None
    return tuple(str(getattr(label, "value", label)).lower() for label in labels)


@numba.jit(nopython=True, parallel=True)
def _numba_convolve_3d(x, psf):
    D, H, W = x.shape
    pd, ph, pw = psf.shape
    out = np.zeros_like(x)
    for i in numba.prange(D):
        for j in range(H):
            for k in range(W):
                acc = 0.0
                for di in range(pd):
                    for dj in range(ph):
                        for dk in range(pw):
                            xi = i + di - pd//2
                            yj = j + dj - ph//2
                            zk = k + dk - pw//2
                            if 0 <= xi < D and 0 <= yj < H and 0 <= zk < W:
                                acc += x[xi, yj, zk] * psf[di, dj, dk]
                out[i, j, k] = acc
    return out


@numba.jit(nopython=True, parallel=True)
def _numba_convolve_axis0(x, kernel):
    """Zero-padded 1-D convolution along the first axis."""
    n = x.shape[0]
    r = len(kernel) // 2
    out = np.zeros_like(x)
    for i in numba.prange(n):
        for t in range(len(kernel)):
            s = i + t - r
            if 0 <= s < n:
                out[i] += kernel[len(kernel) - 1 - t] * x[s]
    return out


def _numba_convolve_separable(x, kernels):
    """3-D convolution with the outer product of three 1-D kernels, one pass per axis."""
    out = np.ascontiguousarray(x)
    for axis, kernel in enumerate(kernels):
        out = np.ascontiguousarray(np.moveaxis(_numba_convolve_axis0(np.moveaxis(out, axis, 0), kernel), 0, axis))
    return out


class GaussianBlurringOperator(LinearOperator):
    """Gaussian blurring of a single-channel 3-D volume.

    ``sigma`` is a 3-tuple ``(sigma_z, sigma_y, sigma_x)`` in physical units
    along ``('vertical', 'horizontal_y', 'horizontal_x')``. Both ``sigma`` and
    voxel spacing are mapped onto ``domain_geometry.dimension_labels``, so any
    3-D spatial axis permutation (for example after ``ImageData.reorder(...)``)
    is handled accurately across all backends ('numba', 'torch', 'scipy').
    Inputs and ``out`` buffers whose ``geometry.dimension_labels`` do not
    match the operator's ``domain_geometry.dimension_labels`` raise
    ``ValueError``.

    All backends ('numba', 'torch', 'scipy') use the same boundary condition:
    the volume is extended by zeros outside its domain (zero-padding), so
    blurred values are attenuated near the faces, edges and corners. This
    changed the scipy backend's behaviour relative to 0.4.0, which reflected
    at the boundary instead; numba and torch are unchanged.

    The Gaussian PSF is centred and point-symmetric, so the zero-padded
    operator is self-adjoint on every backend; the adjoint nevertheless
    applies the flipped PSF explicitly.
    """

    def __init__(self, sigma, domain_geometry, backend='auto'):
        if backend not in _BACKENDS:
            raise ValueError(
                f"Backend '{backend}' not supported. "
                "Use 'auto', 'torch', 'numba', or 'scipy'."
            )
        sigma = np.asarray(sigma, dtype=np.float64)
        if sigma.shape != (3,) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
            raise ValueError("sigma must contain three positive finite values.")
        if getattr(domain_geometry, "channels", 1) != 1:
            raise ValueError(
                "GaussianBlurringOperator only supports single-channel 3-D volumes; "
                f"the geometry has {domain_geometry.channels} channels."
            )
        labels = _normalise_dimension_labels(domain_geometry)
        if labels is None:
            labels = _CANONICAL_SPATIAL_LABELS
        elif len(labels) != 3 or frozenset(labels) != _SPATIAL_LABEL_SET:
            raise ValueError(
                "GaussianBlurringOperator only supports single-channel 3-D volumes "
                "with spatial dimension_labels ('vertical', 'horizontal_y', 'horizontal_x'); "
                f"got {labels}."
            )

        physical_sigma = {
            "vertical": sigma[0],
            "horizontal_y": sigma[1],
            "horizontal_x": sigma[2],
        }
        physical_voxel_size = {
            "vertical": domain_geometry.voxel_size_z,
            "horizontal_y": domain_geometry.voxel_size_y,
            "horizontal_x": domain_geometry.voxel_size_x,
        }
        sigma_ordered = np.array(
            [physical_sigma[label] for label in labels], dtype=np.float64
        )
        voxel_sizes = np.array(
            [physical_voxel_size[label] for label in labels], dtype=np.float64
        )
        if not np.all(np.isfinite(voxel_sizes)) or np.any(voxel_sizes <= 0.0):
            raise ValueError(
                "domain_geometry voxel sizes must be positive finite values."
            )

        super().__init__(domain_geometry=domain_geometry,
                         range_geometry=domain_geometry)
        self._dimension_labels = labels
        self.sigma = sigma_ordered / voxel_sizes
        self.psf = self._make_psf(self.sigma)
        # The Gaussian is separable, so the numba backend convolves one axis at a time with the PSF's marginals,
        # which equals the 3-D convolution up to rounding.
        self.psf_1d = tuple(self.psf.sum(axis=tuple(a for a in range(3) if a != axis)) for axis in range(3))
        # choose backend
        if backend == 'auto':
            if platform.system() == 'Darwin':
                backend = (
                    'numba' if importlib.util.find_spec('numba') is not None else 'scipy'
                )
            else:
                for b in ('torch', 'numba', 'scipy'):
                    try:
                        if b == 'torch':
                            import torch
                            if not torch.cuda.is_available():
                                continue  # Skip torch if CUDA not available
                        else:
                            __import__(b)
                        backend = b
                        break
                    except (ImportError, OSError, AttributeError):
                        continue
                if backend == 'auto':
                    backend = 'scipy'
        self.backend = backend
        if backend == 'torch':
            import torch
            self.torch = torch
            self.device = self._resolve_device()
            self.psf_t = torch.tensor(
                self.psf, dtype=torch.float32,
            ).unsqueeze(0).unsqueeze(0).to(self.device)
        # numba & scipy need no extra storage

    @staticmethod
    def _resolve_device():
        import torch
        if torch.cuda.is_available():
            return 'cuda'
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    @staticmethod
    def _make_psf(sigma, sd=3):
        rng = [int(np.ceil(s*sd)) for s in sigma]
        grids = np.meshgrid(*[np.arange(-r, r+1) for r in rng], indexing='ij')
        d2 = sum((g/s)**2 for g,s in zip(grids, sigma))
        psf = np.exp(-0.5*d2)
        return psf/psf.sum()

    def _as_volume(self, x):
        arr = x.as_array()
        if arr.ndim != 3:
            raise ValueError(
                "GaussianBlurringOperator only supports single-channel 3-D volumes."
            )
        geom = getattr(x, "geometry", None)
        channels = getattr(geom, "channels", 1)
        if channels != 1:
            raise ValueError(
                "GaussianBlurringOperator only supports single-channel 3-D volumes; "
                f"the image geometry has {channels} channels."
            )
        x_labels = _normalise_dimension_labels(geom) if geom is not None else None
        if x_labels is not None and x_labels != self._dimension_labels:
            raise ValueError(
                f"Input image dimension_labels {x_labels} do not match operator "
                f"domain_geometry dimension_labels {self._dimension_labels}."
            )
        return arr

    def _validate_out(self, out):
        if out is None:
            return
        out_geom = getattr(out, "geometry", None)
        out_labels = _normalise_dimension_labels(out_geom) if out_geom is not None else None
        if out_labels is not None and out_labels != self._dimension_labels:
            raise ValueError(
                f"Output image dimension_labels {out_labels} do not match operator "
                f"range_geometry dimension_labels {self._dimension_labels}."
            )

    def direct(self, x, out=None):
        arr = self._as_volume(x)
        self._validate_out(out)
        if   self.backend == 'torch':
            F = self.torch.nn.functional
            t = self.torch.tensor(arr, dtype=self.torch.float32
                                  ).unsqueeze(0).unsqueeze(0).to(self.device)
            kd,kh,kw = self.psf.shape
            blurred = F.conv3d(t, self.psf_t,
                               padding=(kd//2,kh//2,kw//2)
                              ).squeeze().cpu().numpy()
            del t
            self.clear_gpu()
        elif self.backend == 'numba':
            blurred = _numba_convolve_separable(arr, self.psf_1d)
        else:  # scipy
            from scipy.ndimage import convolve
            blurred = convolve(arr, self.psf, mode='constant', cval=0.0)
        if out is None:
            out = x.clone()
        out.fill(blurred)
        return out

    def adjoint(self, x, out=None):
        arr = self._as_volume(x)
        self._validate_out(out)
        if   self.backend == 'torch':
            F = self.torch.nn.functional
            t = self.torch.tensor(arr, dtype=self.torch.float32
                                  ).unsqueeze(0).unsqueeze(0).to(self.device)
            psf_flip = self.psf_t.flip(-1).flip(-2).flip(-3)
            kd,kh,kw = self.psf.shape
            result = F.conv3d(t, psf_flip,
                              padding=(kd//2,kh//2,kw//2)
                             ).squeeze().cpu().numpy()
            del t
            self.clear_gpu()
        elif self.backend == 'numba':
            # Flip the PSF for cross-correlation (adjoint)
            result = _numba_convolve_separable(arr, tuple(k[::-1].copy() for k in self.psf_1d))
        else:
            from scipy.ndimage import correlate
            result = correlate(arr, self.psf, mode='constant', cval=0.0)
        if out is None:
            out = x.clone()
        out.fill(result)
        return out

    def clear_gpu(self):
        """Release any cached GPU memory."""
        if self.backend == 'torch' and self.device == 'cuda':
            # free PyTorch’s CUDA cache
            self.torch.cuda.empty_cache()


def create_gaussian_blur(sigma, geometry, backend=None):
    """
    Factory: returns a GaussianBlurringOperator,
    defaulting to torch → numba → scipy.
    """
    return GaussianBlurringOperator(sigma, geometry, backend or 'auto')
