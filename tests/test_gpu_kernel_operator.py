"""Tests for GPU kernel operator (PyTorch backend)."""

import itertools
import os
import weakref

import pytest

# Importing torch alongside CIL's native libraries breaks OpenMP on some
# platforms, so torch-touching tests are opt-in via this environment variable.
if os.environ.get("KRL_RUN_GPU_TESTS") != "1":
    pytest.skip(
        "GPU tests disabled; set KRL_RUN_GPU_TESTS=1 to run them",
        allow_module_level=True,
    )

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from cil.framework import ImageGeometry

from krl.operators.kernel_operator import get_kernel_operator

CUDA_AVAILABLE = torch.cuda.is_available()

DEVICE_PARAMS = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available"),
    ),
]


@dataclass
class DummyGeometry:
    shape: Tuple[int, int, int]

    def allocate(self, value: float = 0.0):
        data = np.full(self.shape, value, dtype=np.float32)
        return DummyImage(data)


class DummyImage:
    def __init__(self, data: np.ndarray):
        self._data = np.asarray(data, dtype=np.float32)

    @property
    def shape(self):
        return self._data.shape

    def as_array(self):
        return self._data

    def clone(self):
        return DummyImage(self._data.copy())

    def fill(self, values):
        self._data[...] = np.asarray(values, dtype=np.float32)


@pytest.fixture
def small_geometry():
    """Small test geometry (8x8x8)."""
    return DummyGeometry((8, 8, 8))


@pytest.fixture
def anatomical_uniform(small_geometry):
    return small_geometry.allocate(1.0)


@pytest.fixture
def anatomical_gradient(small_geometry):
    img = small_geometry.allocate(0.0)
    grad = np.indices(small_geometry.shape).sum(axis=0).astype(np.float32)
    # Normalize to [0, 1]
    grad = grad / grad.max()
    img.fill(grad)
    return img


@pytest.fixture
def emission_spike(small_geometry):
    arr = np.zeros(small_geometry.shape, dtype=np.float32)
    arr[4, 4, 4] = 10.0
    return DummyImage(arr)


@pytest.fixture
def emission_uniform(small_geometry):
    return small_geometry.allocate(1.0)


@pytest.fixture
def emission_random(small_geometry):
    rng = np.random.default_rng(42)
    arr = rng.normal(size=small_geometry.shape).astype(np.float32)
    return DummyImage(arr)

class TestBasicImports:
    """Test basic imports and availability of GPU operator."""

    def test_gpu_operator_import(self):
        """Test GPU kernel operator can be imported."""
        op = get_kernel_operator(
            DummyGeometry((4, 4, 4)),
            backend='torch',
            dtype='float32',
            num_neighbours=3,
            mask_k=5,
        )
        assert op is not None
        assert op.backend == 'torch'


class TestGPUKernelOperatorBasics:
    """Test basic GPU kernel operator functionality."""

    def test_gpu_operator_creation(self, small_geometry):
        """Test GPU operator can be created."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
        )
        assert op.backend == 'torch'
        assert op.torch_dtype == torch.float32

    @pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")
    def test_gpu_device_selection(self, small_geometry):
        """Test GPU device is selected when available."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='auto',
        )
        assert op.device.type == 'cuda'

    def test_cpu_fallback(self, small_geometry):
        """Test CPU device works when forced."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
        )
        assert op.device.type == 'cpu'

    def test_anatomical_image_setting(self, small_geometry, anatomical_gradient):
        """Test anatomical image can be set."""
        op = get_kernel_operator(small_geometry, backend='torch')
        op.set_anatomical_image(anatomical_gradient)
        assert op.anatomical_image is not None


class TestGPUMaskPrecomputation:
    """Test GPU mask precomputation."""

    def test_mask_precomputation_shape(self, small_geometry, anatomical_gradient):
        """Test mask has correct shape."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            mask_k=10,
            use_mask=True,
        )
        op.set_anatomical_image(anatomical_gradient)
        mask = op.precompute_mask()

        s0, s1, s2 = small_geometry.shape
        k = 10
        assert mask.shape == (s0, s1, s2, k)
        assert mask.dtype == torch.int32

    def test_mask_indices_range(self, small_geometry, anatomical_gradient):
        """Test mask indices are within valid range."""
        n = 3
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=n,
            mask_k=10,
            use_mask=True,
        )
        op.set_anatomical_image(anatomical_gradient)
        mask = op.precompute_mask()

        # Indices should be in [0, n³)
        total = n ** 3
        assert (mask >= 0).all()
        assert (mask < total).all()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")
class TestGPUWeightPrecomputation:
    """Test GPU weight precomputation."""

    def test_sparse_weights_shape(self, small_geometry, anatomical_gradient):
        """Test sparse weights have correct shape."""
        k = 10
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            mask_k=k,
            use_mask=True,
        )
        op.set_anatomical_image(anatomical_gradient)
        weights = op.precompute_anatomical_weights()

        s0, s1, s2 = small_geometry.shape
        assert weights.shape == (s0, s1, s2, k)

    def test_dense_weights_shape(self, small_geometry, anatomical_gradient):
        """Test dense weights have correct shape."""
        n = 3
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=n,
            use_mask=False,
        )
        op.set_anatomical_image(anatomical_gradient)
        weights = op.precompute_anatomical_weights()

        s0, s1, s2 = small_geometry.shape
        total = n ** 3
        assert weights.shape == (s0, s1, s2, total)

    def test_weights_positive(self, small_geometry, anatomical_gradient):
        """Test weights are non-negative."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            mask_k=10,
        )
        op.set_anatomical_image(anatomical_gradient)
        weights = op.precompute_anatomical_weights()

        assert (weights >= 0).all()


class TestGPUForwardAdjoint:
    """Test GPU forward and adjoint operations."""

    def test_forward_pass_shape(self, small_geometry, anatomical_gradient, emission_uniform):
        """Test forward pass produces correct output shape."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            mask_k=10,
        )
        op.set_anatomical_image(anatomical_gradient)

        result = op.direct(emission_uniform)
        assert result.shape == emission_uniform.shape

    def test_adjoint_pass_shape(self, small_geometry, anatomical_gradient, emission_uniform):
        """Test adjoint pass produces correct output shape."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            mask_k=10,
        )
        op.set_anatomical_image(anatomical_gradient)

        # Need to call direct first for normalize_kernel
        _ = op.direct(emission_uniform)
        result = op.adjoint(emission_uniform)
        assert result.shape == emission_uniform.shape

    def test_uniform_kernel_identity(self, small_geometry, anatomical_uniform, emission_uniform):
        """Test uniform anatomical image with normalized kernel acts as identity."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            num_neighbours=3,
            normalize_kernel=True,
            use_mask=False,
        )
        op.set_anatomical_image(anatomical_uniform)

        result = op.direct(emission_uniform)
        result_arr = result.as_array()
        expected = emission_uniform.as_array()

        # Should be very close to identity
        np.testing.assert_allclose(result_arr, expected, rtol=1e-4)


class TestGPUAdjointCorrectness:
    """Adjoint-specific correctness checks."""

    @pytest.mark.parametrize("device", DEVICE_PARAMS)
    @pytest.mark.parametrize("use_mask", [True, False])
    def test_inner_product_matches_adjoint(
        self, small_geometry, anatomical_gradient, use_mask, device
    ):
        """Check ⟨Ax, y⟩ equals ⟨x, Aᵀy⟩ for masked and dense modes."""
        params = dict(
            backend="torch",
            device=device,
            dtype="float32",
            num_neighbours=5,
            sigma_anat=0.2,
            sigma_emission=0.1,
            normalize_kernel=True,
            use_mask=use_mask,
        )
        if use_mask:
            params["mask_k"] = 20

        op = get_kernel_operator(small_geometry, **params)
        op.set_anatomical_image(anatomical_gradient)

        rng = np.random.default_rng(123)
        x_arr = rng.normal(size=small_geometry.shape).astype(np.float32)
        y_arr = rng.normal(size=small_geometry.shape).astype(np.float32)

        x_img = DummyImage(x_arr)
        y_img = DummyImage(y_arr)

        ax = op.direct(x_img)
        lhs = float(np.vdot(ax.as_array().ravel(), y_arr.ravel()))

        adj_y = op.adjoint(y_img)
        rhs = float(np.vdot(x_arr.ravel(), adj_y.as_array().ravel()))

        denom = max(abs(lhs), abs(rhs), 1.0)
        assert abs(lhs - rhs) / denom < 5e-4

    @pytest.mark.parametrize("device", DEVICE_PARAMS)
    def test_normalisation_map_precision(self, small_geometry, anatomical_gradient, device):
        """Normalization map should preserve forward precision (no float16 downcast)."""
        op = get_kernel_operator(
            small_geometry,
            backend="torch",
            device=device,
            dtype="float32",
            num_neighbours=5,
            mask_k=20,
            use_mask=True,
            normalize_kernel=True,
            sigma_anat=0.2,
            sigma_emission=0.1,
        )
        op.set_anatomical_image(anatomical_gradient)

        img = small_geometry.allocate(1.0)
        _ = op.direct(img)

        assert op._normalisation_map is not None
        assert op._normalisation_map.dtype == np.float32


class TestBoundedDenseWeightSum:
    """Regression for adjoint-first normalisation in dense mode.

    The adjoint bootstrap must compute the per-voxel weight sum without
    materialising the full (s0, s1, s2, n³) weight tensor. These run on the
    torch CPU device; the CUDA path is covered by the CUDA-only tests.
    """

    def test_bounded_dense_sum_matches_materialised(self, small_geometry, anatomical_gradient):
        op = get_kernel_operator(
            small_geometry,
            backend="torch",
            device="cpu",
            dtype="float32",
            num_neighbours=3,
            use_mask=False,
            sigma_anat=0.5,
            sigma_dist=1.0,
            distance_weighting=True,
        )
        op.set_anatomical_image(anatomical_gradient)
        anat = op._validate_anatomical_image()
        anat_tensor = torch.from_numpy(
            np.ascontiguousarray(anat, dtype=op.numpy_dtype)
        ).to(op.device)

        bounded = op._torch_precompute_anatomical_weight_sum_dense(
            anat_tensor,
            3,
            op.parameters["sigma_anat"],
            op.parameters["sigma_dist"],
            op.parameters["distance_weighting"],
        )
        full = op._torch_precompute_anatomical_weights_dense(
            anat_tensor,
            3,
            op.parameters["sigma_anat"],
            op.parameters["sigma_dist"],
            op.parameters["distance_weighting"],
        ).sum(dim=-1)

        assert bounded.shape == small_geometry.shape
        torch.testing.assert_close(bounded, full, rtol=1e-5, atol=1e-6)

    def test_fixed_dense_weight_sum_avoids_full_weight_tensor(
        self, small_geometry, anatomical_gradient, monkeypatch
    ):
        op = get_kernel_operator(
            small_geometry,
            backend="torch",
            device="cpu",
            dtype="float32",
            num_neighbours=3,
            use_mask=False,
        )
        op.set_anatomical_image(anatomical_gradient)

        def fail_if_called(*args, **kwargs):
            raise AssertionError("dense full weight tensor was materialised")

        monkeypatch.setattr(op, "precompute_anatomical_weights", fail_if_called)

        wsum = op._torch_anatomical_weight_sum_fixed()
        assert wsum.shape == small_geometry.shape
        assert torch.isfinite(wsum).all()


class TestNativeTorchHelperMath:
    """Exercise the native torch kernel helpers directly on CPU tensors.

    The public ``device="cpu"`` path delegates to the numba backend, so these
    tests call the private ``_torch_*`` helpers and compare them with numba for
    the same mask and hybrid reference. Covers normalize/hybrid/distance toggles.
    """

    @staticmethod
    def _make_ops(geometry, anatomical, *, use_mask, normalize_kernel, hybrid, distance_weighting):
        params = dict(
            num_neighbours=3,
            sigma_anat=0.5,
            sigma_dist=1.0,
            sigma_emission=0.5,
            normalize_kernel=normalize_kernel,
            use_mask=use_mask,
            distance_weighting=distance_weighting,
            hybrid=hybrid,
        )
        if use_mask:
            params["mask_k"] = 10
        torch_op = get_kernel_operator(
            geometry, backend='torch', device='cpu', dtype='float32', **params
        )
        numba_op = get_kernel_operator(geometry, backend='numba', **params)
        torch_op.set_anatomical_image(anatomical)
        numba_op.set_anatomical_image(anatomical)
        return torch_op, numba_op

    @staticmethod
    def _to_torch(op, array):
        return torch.from_numpy(
            np.ascontiguousarray(array, dtype=op.numpy_dtype)
        ).to(op.device)

    @staticmethod
    def _norm_tensor(op, normalize_kernel, shape, normalisation_map=None):
        if normalisation_map is not None:
            return torch.from_numpy(
                np.ascontiguousarray(normalisation_map, dtype=op.numpy_dtype)
            ).to(op.device, dtype=op.torch_dtype)
        if normalize_kernel:
            return torch.zeros(shape, dtype=op.torch_dtype, device=op.device)
        return torch.zeros((1, 1, 1), dtype=op.torch_dtype, device=op.device)

    @pytest.mark.parametrize("distance_weighting", [False, True])
    @pytest.mark.parametrize("hybrid", [False, True])
    @pytest.mark.parametrize("normalize_kernel", [False, True])
    @pytest.mark.parametrize("use_mask", [False, True])
    def test_native_forward_matches_numba(
        self, small_geometry, anatomical_gradient, use_mask, normalize_kernel,
        hybrid, distance_weighting,
    ):
        torch_op, numba_op = self._make_ops(
            small_geometry,
            anatomical_gradient,
            use_mask=use_mask,
            normalize_kernel=normalize_kernel,
            hybrid=hybrid,
            distance_weighting=distance_weighting,
        )

        rng = np.random.default_rng(17)
        x_arr = rng.normal(size=small_geometry.shape).astype(np.float32)
        reference = numba_op.direct(DummyImage(x_arr)).as_array()

        anat_tensor = self._to_torch(torch_op, torch_op._validate_anatomical_image())
        x_tensor = self._to_torch(torch_op, x_arr)
        if hybrid:
            ref_tensor = self._to_torch(torch_op, torch_op._update_hybrid_reference(x_arr))
        else:
            ref_tensor = x_tensor
        norm_tensor = self._norm_tensor(torch_op, normalize_kernel, anat_tensor.shape)

        if use_mask:
            mask_cpu = torch_op._get_mask_cpu(dtype=torch.int16)
            result = torch_op._torch_kernel_forward_sparse(
                x_tensor,
                ref_tensor,
                anat_tensor,
                mask_cpu,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                normalize_kernel,
                hybrid,
                distance_weighting,
            )
        else:
            result = torch_op._torch_kernel_forward_dense(
                x_tensor,
                ref_tensor,
                anat_tensor,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                normalize_kernel,
                hybrid,
                distance_weighting,
            )

        np.testing.assert_allclose(result.cpu().numpy(), reference, rtol=1e-3, atol=1e-5)

    @pytest.mark.parametrize("distance_weighting", [False, True])
    @pytest.mark.parametrize("hybrid", [False, True])
    @pytest.mark.parametrize("normalize_kernel", [False, True])
    @pytest.mark.parametrize("use_mask", [False, True])
    def test_native_adjoint_matches_numba(
        self, small_geometry, anatomical_gradient, use_mask, normalize_kernel,
        hybrid, distance_weighting,
    ):
        torch_op, numba_op = self._make_ops(
            small_geometry,
            anatomical_gradient,
            use_mask=use_mask,
            normalize_kernel=normalize_kernel,
            hybrid=hybrid,
            distance_weighting=distance_weighting,
        )

        rng = np.random.default_rng(29)
        x_arr = rng.normal(size=small_geometry.shape).astype(np.float32)
        y_arr = rng.normal(size=small_geometry.shape).astype(np.float32)

        # direct() initialises the hybrid reference and the normalisation map.
        numba_op.direct(DummyImage(x_arr))
        reference = numba_op.adjoint(DummyImage(y_arr)).as_array()

        anat_tensor = self._to_torch(torch_op, torch_op._validate_anatomical_image())
        y_tensor = self._to_torch(torch_op, y_arr)
        if hybrid:
            ref_tensor = self._to_torch(torch_op, torch_op._update_hybrid_reference(x_arr))
        else:
            ref_tensor = y_tensor
        if normalize_kernel:
            norm_tensor = self._norm_tensor(
                torch_op, True, y_tensor.shape, numba_op._normalisation_map
            )
        else:
            norm_tensor = self._norm_tensor(torch_op, False, y_tensor.shape)

        if use_mask:
            mask_cpu = torch_op._get_mask_cpu(dtype=torch.int16)
            result = torch_op._torch_adjoint_sparse(
                y_tensor,
                ref_tensor,
                anat_tensor,
                mask_cpu,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                hybrid,
                distance_weighting,
            )
        else:
            result = torch_op._torch_adjoint_dense(
                y_tensor,
                ref_tensor,
                anat_tensor,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                hybrid,
                distance_weighting,
            )

        np.testing.assert_allclose(result.cpu().numpy(), reference, rtol=1e-3, atol=1e-5)


class TestSmallAcceptedSigmaNativeKernels:
    """A sigma that passes the float32 underflow guard must not yield NaN.

    The sigma used here is small enough to stress float32 but has a non-zero
    float32 squared denominator, so validation accepts it. These run on the
    torch CPU device with the private helpers (the public device="cpu" path
    delegates to numba); the same kernels run on CUDA in production, though the
    CUDA path itself remains unverified here.
    """

    SIGMA = 1e-20

    @pytest.mark.parametrize("use_mask", [False, True])
    def test_forward_native_kernels_finite(
        self, small_geometry, anatomical_gradient, use_mask
    ):
        params = dict(
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=self.SIGMA,
            normalize_kernel=False,
            use_mask=use_mask,
            distance_weighting=False,
            hybrid=False,
        )
        if use_mask:
            params["mask_k"] = 10
        op = get_kernel_operator(small_geometry, **params)
        op.set_anatomical_image(anatomical_gradient)

        # The guard must accept this sigma.
        op._validate_sigmas()

        anat = torch.from_numpy(
            np.ascontiguousarray(op._validate_anatomical_image(), dtype=op.numpy_dtype)
        ).to(op.device)
        rng = np.random.default_rng(3)
        x = torch.from_numpy(
            np.ascontiguousarray(
                rng.normal(size=small_geometry.shape).astype(np.float32),
                dtype=op.numpy_dtype,
            )
        ).to(op.device)
        norm = torch.zeros(x.shape, dtype=op.torch_dtype, device=op.device)

        if use_mask:
            mask = op._get_mask_cpu(dtype=torch.int16)
            out = op._torch_kernel_forward_sparse(
                x, x, anat, mask, norm, 3, self.SIGMA, 1.0, 0.5,
                False, False, False,
            )
        else:
            out = op._torch_kernel_forward_dense(
                x, x, anat, norm, 3, self.SIGMA, 1.0, 0.5,
                False, False, False,
            )

        assert torch.isfinite(out).all()


class TestSparseMaskIndexDtype:
    """Native sparse mask indices must widen past the int16 range.

    ``_torch_precompute_mask`` stores flat indices into the n³ neighbourhood;
    for ``num_neighbours >= 33`` that exceeds int16 (33³ = 35937), so the native
    mask must be int32 or the indices wrap negative. Small neighbourhoods keep
    int16 to avoid a memory regression. These exercise the native torch helpers
    directly, since the public device="cpu" path delegates to numba.
    """

    LARGE_N = 33
    LARGE_K = 20

    @pytest.fixture(autouse=True)
    def _single_threaded_torch(self):
        # torch and numba both bundle libomp; the large tensors here segfault in
        # torch's parallel kernels when both runtimes are loaded, so keep torch
        # single-threaded for these tests.
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    @staticmethod
    def _make_ops(geometry, n, k, anat_arr):
        torch_op = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=n,
            mask_k=k,
            use_mask=True,
            sigma_anat=0.5,
        )
        numba_op = get_kernel_operator(
            geometry,
            backend='numba',
            num_neighbours=n,
            mask_k=k,
            use_mask=True,
            sigma_anat=0.5,
        )
        torch_op.set_anatomical_image(DummyImage(anat_arr.astype(np.float32)))
        numba_op.set_anatomical_image(DummyImage(anat_arr))
        return torch_op, numba_op

    @staticmethod
    def _anat_tensor(op):
        anat = op._validate_anatomical_image()
        return torch.from_numpy(
            np.ascontiguousarray(anat, dtype=op.numpy_dtype)
        ).to(op.device)

    def test_large_neighbourhood_mask_is_int32_and_in_range(self):
        geometry = DummyGeometry((17, 17, 17))
        n, k = self.LARGE_N, self.LARGE_K
        rng = np.random.default_rng(0)
        torch_op, _ = self._make_ops(
            geometry, n, k, rng.normal(size=geometry.shape)
        )

        mask = torch_op._torch_precompute_mask(self._anat_tensor(torch_op), n, k)

        assert mask.dtype == torch.int32
        assert int(mask.min()) >= 0
        assert int(mask.max()) < n ** 3

    def test_small_neighbourhood_mask_stays_int16(self):
        geometry = DummyGeometry((17, 17, 17))
        n, k = 3, 10
        rng = np.random.default_rng(0)
        torch_op, _ = self._make_ops(
            geometry, n, k, rng.normal(size=geometry.shape)
        )

        mask = torch_op._torch_precompute_mask(self._anat_tensor(torch_op), n, k)

        assert mask.dtype == torch.int16
        assert int(mask.max()) < n ** 3

    def test_large_neighbourhood_sparse_forward_adjoint_match_numba(self):
        geometry = DummyGeometry((17, 17, 17))
        n, k = self.LARGE_N, self.LARGE_K
        rng = np.random.default_rng(5)
        torch_op, numba_op = self._make_ops(
            geometry, n, k, rng.normal(size=geometry.shape)
        )

        data_rng = np.random.default_rng(11)
        x_arr = data_rng.normal(size=geometry.shape).astype(np.float32)
        y_arr = data_rng.normal(size=geometry.shape).astype(np.float32)

        reference_forward = numba_op.direct(DummyImage(x_arr)).as_array()
        reference_adjoint = numba_op.adjoint(DummyImage(y_arr)).as_array()

        anat_tensor = self._anat_tensor(torch_op)
        x_tensor = torch.from_numpy(
            np.ascontiguousarray(x_arr, dtype=torch_op.numpy_dtype)
        ).to(torch_op.device)
        y_tensor = torch.from_numpy(
            np.ascontiguousarray(y_arr, dtype=torch_op.numpy_dtype)
        ).to(torch_op.device)
        mask_cpu = torch_op._torch_precompute_mask(anat_tensor, n, k).cpu()

        forward_norm = torch.zeros(
            anat_tensor.shape, dtype=torch_op.torch_dtype, device=torch_op.device
        )
        forward = torch_op._torch_kernel_forward_sparse(
            x_tensor,
            x_tensor,
            anat_tensor,
            mask_cpu,
            forward_norm,
            n,
            torch_op.parameters["sigma_anat"],
            torch_op.parameters["sigma_dist"],
            torch_op.parameters["sigma_emission"],
            True,
            False,
            False,
        )
        np.testing.assert_allclose(
            forward.cpu().numpy(), reference_forward, rtol=1e-3, atol=1e-5
        )

        adjoint_norm = torch.from_numpy(
            np.ascontiguousarray(numba_op._normalisation_map, dtype=torch_op.numpy_dtype)
        ).to(torch_op.device, dtype=torch_op.torch_dtype)
        adjoint = torch_op._torch_adjoint_sparse(
            y_tensor,
            y_tensor,
            anat_tensor,
            mask_cpu,
            adjoint_norm,
            n,
            torch_op.parameters["sigma_anat"],
            torch_op.parameters["sigma_dist"],
            torch_op.parameters["sigma_emission"],
            False,
            False,
        )
        np.testing.assert_allclose(
            adjoint.cpu().numpy(), reference_adjoint, rtol=1e-3, atol=1e-5
        )


class TestNeighbourhoodKernelValidation:
    """The public neighbourhood_kernel entry point validates sigma_anat.

    direct()/adjoint() validate through apply(), but neighbourhood_kernel is
    public and can be called directly, so it must reject non-positive sigma_anat
    instead of silently producing NaNs.
    """

    def test_rejects_non_positive_sigma_anat(
        self, small_geometry, anatomical_gradient, emission_uniform
    ):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.5,
            use_mask=False,
        )
        op.set_anatomical_image(anatomical_gradient)
        # Prime the delegate's cached weights so the CPU path would not
        # re-validate sigma_anat on its own.
        op.direct(emission_uniform)

        with pytest.raises(ValueError, match="sigma_anat"):
            op.neighbourhood_kernel(
                emission_uniform,
                op.anatomical_image,
                3,
                0.0,
                1.0,
                0.5,
                True,
                False,
                False,
                False,
                False,
            )


class TestGPUvsCPUConsistency:
    """Test GPU results match CPU results."""

    def test_forward_consistency(self, small_geometry, anatomical_gradient, emission_random):
        """Test GPU forward matches CPU forward."""
        # Create CPU operator
        op_cpu = get_kernel_operator(
            small_geometry,
            backend='numba',
            num_neighbours=3,
            mask_k=10,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )
        op_cpu.set_anatomical_image(anatomical_gradient)

        # Create GPU operator
        op_gpu = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',  # Use CPU for deterministic comparison
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )

        # Need to convert anatomical to float32 for GPU
        anat_f32 = DummyImage(anatomical_gradient.as_array().astype(np.float32))
        op_gpu.set_anatomical_image(anat_f32)

        # Run forward pass
        result_cpu = op_cpu.direct(emission_random)
        result_gpu = op_gpu.direct(emission_random)

        # Compare (allow some tolerance for float32 vs float64)
        cpu_arr = result_cpu.as_array().astype(np.float32)
        gpu_arr = result_gpu.as_array()

        np.testing.assert_allclose(gpu_arr, cpu_arr, rtol=1e-3, atol=1e-5)

    def test_adjoint_consistency(self, small_geometry, anatomical_gradient, emission_random):
        """Test GPU adjoint matches CPU adjoint."""
        # Create CPU operator
        op_cpu = get_kernel_operator(
            small_geometry,
            backend='numba',
            num_neighbours=3,
            mask_k=10,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )
        op_cpu.set_anatomical_image(anatomical_gradient)

        # Create GPU operator
        op_gpu = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )
        anat_f32 = DummyImage(anatomical_gradient.as_array().astype(np.float32))
        op_gpu.set_anatomical_image(anat_f32)

        # Run forward first (needed for normalization)
        _ = op_cpu.direct(emission_random)
        _ = op_gpu.direct(emission_random)

        # Run adjoint pass
        result_cpu = op_cpu.adjoint(emission_random)
        result_gpu = op_gpu.adjoint(emission_random)

        # Compare
        cpu_arr = result_cpu.as_array().astype(np.float32)
        gpu_arr = result_gpu.as_array()

        np.testing.assert_allclose(gpu_arr, cpu_arr, rtol=1e-3, atol=1e-5)

    def test_hybrid_mode_consistency(self, small_geometry, anatomical_gradient, emission_random):
        """Test GPU hybrid mode matches CPU hybrid mode."""
        # Create CPU operator
        op_cpu = get_kernel_operator(
            small_geometry,
            backend='numba',
            num_neighbours=3,
            mask_k=10,
            hybrid=True,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )
        op_cpu.set_anatomical_image(anatomical_gradient)

        # Create GPU operator
        op_gpu = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
            hybrid=True,
            sigma_anat=0.1,
            sigma_emission=0.1,
        )
        anat_f32 = DummyImage(anatomical_gradient.as_array().astype(np.float32))
        op_gpu.set_anatomical_image(anat_f32)

        # Run forward pass (HKRL)
        result_cpu = op_cpu.direct(emission_random)
        result_gpu = op_gpu.direct(emission_random)

        # Compare
        cpu_arr = result_cpu.as_array().astype(np.float32)
        gpu_arr = result_gpu.as_array()

        np.testing.assert_allclose(gpu_arr, cpu_arr, rtol=1e-3, atol=1e-5)


class TestKernelParameterEffectsGPU:
    """Ensure sigma parameters modulate the GPU kernel behaviour."""

    def test_sigma_anatomical_parameter_changes_weights(
        self, small_geometry, anatomical_gradient, emission_random
    ):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.1,
            sigma_dist=1.0,
            normalize_kernel=False,
            use_mask=False,
            distance_weighting=False,
            hybrid=False,
        )
        op.set_anatomical_image(anatomical_gradient)

        res_narrow = op.direct(emission_random).as_array()
        op.set_parameters({"sigma_anat": 5.0})
        res_wide = op.direct(emission_random).as_array()

        assert not np.allclose(res_narrow, res_wide, atol=1e-6, rtol=1e-5)
        assert float(np.linalg.norm(res_narrow - res_wide)) > 1e-3

    def test_sigma_distance_parameter_requires_distance_weighting(
        self, small_geometry, anatomical_gradient, emission_random
    ):
        op_no_dist = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.2,
            sigma_dist=0.1,
            normalize_kernel=False,
            use_mask=False,
            distance_weighting=False,
            hybrid=False,
        )
        op_no_dist.set_anatomical_image(anatomical_gradient)

        res_no_dist_tight = op_no_dist.direct(emission_random).as_array()
        op_no_dist.set_parameters({"sigma_dist": 5.0})
        res_no_dist_wide = op_no_dist.direct(emission_random).as_array()

        assert np.allclose(res_no_dist_tight, res_no_dist_wide, atol=1e-7, rtol=1e-6)

        op_dist = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.2,
            sigma_dist=0.1,
            normalize_kernel=False,
            use_mask=False,
            distance_weighting=True,
            hybrid=False,
        )
        op_dist.set_anatomical_image(anatomical_gradient)

        res_dist_tight = op_dist.direct(emission_random).as_array()
        op_dist.set_parameters({"sigma_dist": 5.0})
        res_dist_wide = op_dist.direct(emission_random).as_array()

        assert not np.allclose(res_dist_tight, res_dist_wide, atol=1e-6, rtol=1e-5)
        assert float(np.linalg.norm(res_dist_tight - res_dist_wide)) > 1e-3

    def test_sigma_emission_parameter_affects_hybrid_kernel(
        self, small_geometry, anatomical_gradient, emission_random
    ):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.2,
            sigma_dist=1.0,
            sigma_emission=0.1,
            normalize_kernel=False,
            use_mask=False,
            distance_weighting=False,
            hybrid=True,
        )
        op.set_anatomical_image(anatomical_gradient)

        res_emission_tight = op.direct(emission_random).as_array()
        op.set_parameters({"sigma_emission": 5.0})
        res_emission_wide = op.direct(emission_random).as_array()

        assert not np.allclose(res_emission_tight, res_emission_wide, atol=1e-6, rtol=1e-5)
        assert float(np.linalg.norm(res_emission_tight - res_emission_wide)) > 1e-3


class TestOperatorCacheLifecycle:
    """Deterministic checks on the operator-owned cache fields.

    These do not touch the CUDA allocator, so they run on CPU-only hosts too.
    """

    def test_clear_gpu_drops_cached_tensors(self, small_geometry):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
        )
        sentinel = torch.zeros(small_geometry.shape, dtype=torch.float32)
        op._mask_gpu = sentinel
        op._mask_cpu = sentinel
        op._normalisation_map_gpu = sentinel
        op._normalisation_map_cpu = sentinel

        op.clear_gpu()

        assert op._mask_gpu is None
        assert op._mask_cpu is None
        assert op._normalisation_map_gpu is None
        assert op._normalisation_map_cpu is None

    def test_clear_gpu_retains_cached_tensors_when_requested(self, small_geometry):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            mask_k=10,
        )
        sentinel = torch.zeros(small_geometry.shape, dtype=torch.float32)
        op._mask_gpu = sentinel
        op._mask_cpu = sentinel
        op._normalisation_map_gpu = sentinel
        op._normalisation_map_cpu = sentinel

        op.clear_gpu(release_cached_tensors=False)

        assert op._mask_gpu is sentinel
        assert op._mask_cpu is sentinel
        assert op._normalisation_map_gpu is sentinel
        assert op._normalisation_map_cpu is sentinel


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")
def test_cuda_clear_gpu_releases_cache_references(small_geometry):
    """CUDA-only: clear_gpu() drops the references to the cache tensors.

    NOTE: unverified in this environment (no CUDA); requires the CUDA run to
    confirm the weak references are actually released.
    """
    op = get_kernel_operator(
        small_geometry,
        backend='torch',
        device='cuda',
        dtype='float32',
        num_neighbours=3,
        mask_k=10,
    )
    op.set_anatomical_image(small_geometry.allocate(1.0))

    op._mask_gpu = torch.zeros(small_geometry.shape, dtype=torch.float32, device='cuda')
    op._mask_cpu = torch.zeros(small_geometry.shape, dtype=torch.int16)
    op._normalisation_map_gpu = torch.zeros(
        small_geometry.shape, dtype=torch.float32, device='cuda'
    )
    op._normalisation_map_cpu = torch.zeros(small_geometry.shape, dtype=torch.float32)

    mask_gpu_ref = weakref.ref(op._mask_gpu)
    norm_gpu_ref = weakref.ref(op._normalisation_map_gpu)

    torch.cuda.synchronize()
    op.clear_gpu()

    assert op._mask_gpu is None
    assert op._mask_cpu is None
    assert op._normalisation_map_gpu is None
    assert op._normalisation_map_cpu is None
    assert mask_gpu_ref() is None
    assert norm_gpu_ref() is None

    # The operator must remain usable once its caches have been cleared.
    result = op.direct(small_geometry.allocate(1.0))
    assert result.shape == small_geometry.shape


def make_cil_geometry(shape=(6, 6, 6), dtype=np.float64):
    z, y, x = shape
    return ImageGeometry(voxel_num_x=x, voxel_num_y=y, voxel_num_z=z, dtype=dtype)


def make_cil_image(geometry, array):
    image = geometry.allocate()
    image.fill(np.asarray(array, dtype=geometry.dtype))
    return image


class TestTorchCPUFallbackDelegate:
    """Regressions for the device='cpu' delegate to the numba KernelOperator.

    These run on the torch CPU delegate and do not exercise the CUDA kernels.
    """

    def test_mixed_dtype_forward_preserves_input_dtype(self):
        """float64 data with a float32 anatomy must round-trip through the delegate."""
        geometry = make_cil_geometry(dtype=np.float32)
        operator = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            num_neighbours=3,
            sigma_anat=0.4,
            normalize_kernel=True,
            normalize_features=False,
            use_mask=True,
            mask_k=10,
        )
        anatomy = geometry.allocate()
        anatomy.fill(np.random.default_rng(3).normal(size=geometry.shape).astype(np.float32))
        operator.set_anatomical_image(anatomy)

        data_geometry = make_cil_geometry(shape=geometry.shape, dtype=np.float64)
        rng = np.random.default_rng(5)
        x = make_cil_image(data_geometry, rng.normal(size=geometry.shape))
        y = make_cil_image(data_geometry, rng.normal(size=geometry.shape))

        forward = operator.direct(x).as_array()
        assert forward.dtype == np.float64

        dot_forward = float(np.sum(forward * y.as_array()))
        dot_adjoint = float(np.sum(x.as_array() * operator.adjoint(y).as_array()))
        assert np.isclose(dot_forward, dot_adjoint, atol=1e-10, rtol=1e-8)

    def test_normalized_hybrid_forward_adjoint_dot_product(self):
        """Normalized hybrid forward/adjoint must satisfy the dot-product identity."""
        geometry = make_cil_geometry()
        operator = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float64',
            num_neighbours=5,
            sigma_anat=0.5,
            sigma_dist=1.0,
            sigma_emission=0.5,
            normalize_kernel=True,
            use_mask=False,
            hybrid=True,
        )
        grid = np.indices(geometry.shape).sum(axis=0) / float(np.prod(geometry.shape))
        operator.set_anatomical_image(make_cil_image(geometry, grid))

        rng = np.random.default_rng(7)
        x = make_cil_image(geometry, rng.normal(size=geometry.shape))
        y = make_cil_image(geometry, rng.normal(size=geometry.shape))

        forward = operator.direct(x).as_array()
        adjoint = operator.adjoint(y).as_array()

        dot_forward = float(np.sum(forward * y.as_array()))
        dot_adjoint = float(np.sum(x.as_array() * adjoint))
        assert np.isclose(dot_forward, dot_adjoint, atol=1e-6, rtol=1e-5)

    def test_hybrid_frozen_reference_round_trips(self):
        """The frozen emission reference set via the delegate survives forward/adjoint."""
        geometry = make_cil_geometry()
        operator = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float64',
            num_neighbours=3,
            sigma_anat=1.0,
            sigma_emission=1.0,
            normalize_kernel=True,
            use_mask=False,
            hybrid=True,
        )
        operator.set_anatomical_image(make_cil_image(geometry, np.indices(geometry.shape).sum(axis=0)))

        rng = np.random.default_rng(11)
        emission_v1 = make_cil_image(geometry, rng.uniform(50, 150, geometry.shape))
        emission_v2 = make_cil_image(geometry, rng.uniform(50, 150, geometry.shape))

        operator.freeze_emission_kernel = True
        operator.direct(emission_v1)
        frozen = operator.frozen_emission_kernel.copy()
        np.testing.assert_array_equal(frozen, emission_v1.as_array())

        operator.direct(emission_v2)
        np.testing.assert_array_equal(operator.frozen_emission_kernel, frozen)

        operator.adjoint(geometry.allocate(1.0))
        np.testing.assert_array_equal(operator.frozen_emission_kernel, frozen)
        assert not np.allclose(frozen, emission_v2.as_array(), rtol=1e-10)

    def test_masked_anatomical_weights_on_cpu(self):
        """Masked weight precomputation on the CPU delegate must work and stay cached."""
        geometry = make_cil_geometry()
        operator = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float64',
            num_neighbours=3,
            sigma_anat=0.4,
            use_mask=True,
            mask_k=10,
        )
        operator.set_anatomical_image(make_cil_image(geometry, np.indices(geometry.shape).sum(axis=0)))

        weights = operator.precompute_anatomical_weights()

        s0, s1, s2 = geometry.shape
        assert weights.shape == (s0, s1, s2, 10)
        assert weights.dtype == torch.float64
        assert torch.isfinite(weights).all()

        # The caches must stay consistent for subsequent forward/adjoint calls.
        emission = make_cil_image(geometry, np.ones(geometry.shape))
        assert np.all(np.isfinite(operator.direct(emission).as_array()))
        assert np.all(np.isfinite(operator.adjoint(emission).as_array()))


class TestNormalizeFeaturesToggleCPUDelegate:
    """Toggling normalize_features on the torch CPU delegation path.

    The public ``device="cpu"`` path delegates to the numba backend, so this
    validates parameter propagation and cache invalidation, not the CUDA/MPS
    kernels.
    """

    PARAMS = dict(
        num_neighbours=3,
        sigma_anat=0.3,
        sigma_dist=1.0,
        normalize_kernel=True,
        hybrid=False,
    )

    @staticmethod
    def _anatomy(geometry):
        coords = np.indices(geometry.shape, dtype=np.float64)
        return 20.0 * (coords[0] + coords[1] + coords[2])

    def _make(self, geometry, anatomy, normalize_features, use_mask):
        params = dict(self.PARAMS)
        params["use_mask"] = use_mask
        if use_mask:
            params["mask_k"] = 10
        op = get_kernel_operator(
            geometry,
            backend='torch',
            device='cpu',
            dtype='float64',
            normalize_features=normalize_features,
            **params,
        )
        op.set_anatomical_image(anatomy)
        return op

    @pytest.mark.parametrize("use_mask", [False, True])
    def test_toggle_matches_fresh_and_invalidates_caches(self, small_geometry, use_mask):
        geometry = small_geometry
        anatomy = DummyImage(self._anatomy(geometry).astype(np.float32))
        rng = np.random.default_rng(101)
        x = DummyImage(rng.normal(size=geometry.shape).astype(np.float32))
        y = DummyImage(rng.normal(size=geometry.shape).astype(np.float32))

        op = self._make(geometry, anatomy, True, use_mask)
        op.precompute_mask()
        direct_true = op.direct(x).as_array()
        adjoint_true = op.adjoint(y).as_array()
        if use_mask:
            assert op._mask_cpu is not None
        assert op._normalisation_map_cpu is not None

        op.set_parameters({"normalize_features": False})
        assert op._mask_gpu is None
        assert op._mask_cpu is None
        assert op._normalisation_map_gpu is None
        assert op._normalisation_map_cpu is None
        assert op.mask is None
        assert op._anatomical_weights is None
        assert op._normalisation_map is None
        assert op._norm is None

        direct_false = op.direct(x).as_array()
        adjoint_false = op.adjoint(y).as_array()

        fresh_false = self._make(geometry, anatomy, False, use_mask)
        np.testing.assert_allclose(
            direct_false, fresh_false.direct(x).as_array(), atol=1e-10, rtol=1e-8
        )
        fresh_false_adjoint = self._make(geometry, anatomy, False, use_mask)
        fresh_false_adjoint.direct(x)
        np.testing.assert_allclose(
            adjoint_false, fresh_false_adjoint.adjoint(y).as_array(), atol=1e-10, rtol=1e-8
        )
        assert not np.allclose(direct_true, direct_false)

        op.set_parameters({"normalize_features": True})
        assert op._mask_cpu is None
        assert op._normalisation_map_cpu is None
        direct_back = op.direct(x).as_array()
        adjoint_back = op.adjoint(y).as_array()
        np.testing.assert_allclose(direct_back, direct_true, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(adjoint_back, adjoint_true, atol=1e-10, rtol=1e-8)

    def test_toggle_before_anatomy_set(self, small_geometry):
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float64',
            normalize_features=True,
            use_mask=True,
            mask_k=10,
            **self.PARAMS,
        )
        op.set_parameters({"normalize_features": False})
        assert op.anatomical_image is None
        assert op._raw_anatomical_image is None

        anatomy = DummyImage(self._anatomy(small_geometry).astype(np.float32))
        op.set_anatomical_image(anatomy)
        np.testing.assert_array_equal(
            op.anatomical_image.as_array(), anatomy.as_array()
        )


class TestNativeNormalizeFeaturesToggle:
    """Native torch forward helpers must honour the toggled feature state.

    These call the private ``_torch_*`` helpers on CPU tensors, so the CUDA/MPS
    kernels themselves remain unverified on CPU-only hosts.
    """

    @staticmethod
    def _anatomy(geometry):
        coords = np.indices(geometry.shape, dtype=np.float64)
        return 20.0 * (coords[0] + coords[1] + coords[2])

    @pytest.mark.parametrize("use_mask", [False, True])
    def test_native_forward_matches_numba_after_toggle(self, small_geometry, use_mask):
        params = dict(
            num_neighbours=3,
            sigma_anat=0.3,
            sigma_dist=1.0,
            sigma_emission=0.5,
            normalize_kernel=False,
            use_mask=use_mask,
            distance_weighting=False,
            hybrid=False,
        )
        if use_mask:
            params["mask_k"] = 10

        anatomy = DummyImage(self._anatomy(small_geometry).astype(np.float32))
        torch_op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
            dtype='float32',
            normalize_features=True,
            **params,
        )
        torch_op.set_anatomical_image(anatomy)
        torch_op.set_parameters({"normalize_features": False})

        numba_op = get_kernel_operator(
            small_geometry, backend='numba', normalize_features=False, **params
        )
        numba_op.set_anatomical_image(anatomy)

        rng = np.random.default_rng(202)
        x_arr = rng.normal(size=small_geometry.shape).astype(np.float32)
        reference = numba_op.direct(DummyImage(x_arr)).as_array()

        anat_tensor = torch.from_numpy(
            np.ascontiguousarray(
                torch_op._validate_anatomical_image(), dtype=torch_op.numpy_dtype
            )
        ).to(torch_op.device)
        x_tensor = torch.from_numpy(
            np.ascontiguousarray(x_arr, dtype=torch_op.numpy_dtype)
        ).to(torch_op.device)
        norm_tensor = torch.zeros(
            (1, 1, 1), dtype=torch_op.torch_dtype, device=torch_op.device
        )

        if use_mask:
            mask_cpu = torch_op._get_mask_cpu(dtype=torch.int16)
            result = torch_op._torch_kernel_forward_sparse(
                x_tensor,
                x_tensor,
                anat_tensor,
                mask_cpu,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                False,
                False,
                False,
            )
        else:
            result = torch_op._torch_kernel_forward_dense(
                x_tensor,
                x_tensor,
                anat_tensor,
                norm_tensor,
                3,
                torch_op.parameters["sigma_anat"],
                torch_op.parameters["sigma_dist"],
                torch_op.parameters["sigma_emission"],
                False,
                False,
                False,
            )

        np.testing.assert_allclose(result.cpu().numpy(), reference, rtol=1e-3, atol=1e-5)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_dtype_forward_adjoint_dot_product(dtype):
    """CUDA-only dtype regression for the real torch kernels (not the CPU delegate)."""
    geometry = make_cil_geometry(dtype=np.float64)
    operator = get_kernel_operator(
        geometry,
        backend='torch',
        device='cuda',
        dtype=dtype,
        num_neighbours=5,
        sigma_anat=0.5,
        sigma_dist=1.0,
        normalize_kernel=True,
        use_mask=False,
        hybrid=False,
    )
    assert operator.device.type == 'cuda'
    assert operator.torch_dtype == getattr(torch, dtype)

    grid = np.indices(geometry.shape).sum(axis=0) / float(np.prod(geometry.shape))
    operator.set_anatomical_image(make_cil_image(geometry, grid))

    rng = np.random.default_rng(21)
    x = make_cil_image(geometry, rng.normal(size=geometry.shape))
    y = make_cil_image(geometry, rng.normal(size=geometry.shape))

    forward = operator.direct(x).as_array()
    adjoint = operator.adjoint(y).as_array()

    dot_forward = float(np.sum(forward * y.as_array()))
    dot_adjoint = float(np.sum(x.as_array() * adjoint))
    assert np.isclose(dot_forward, dot_adjoint, atol=1e-6, rtol=1e-5)


class TestAutoBackendSelection:
    """Test automatic backend selection."""

    def test_auto_backend_selection(self, small_geometry):
        """Test auto backend selects appropriate backend."""
        op = get_kernel_operator(
            small_geometry,
            backend='auto',
        )

        # Should select torch if CUDA is available, otherwise numba
        if CUDA_AVAILABLE:
            assert op.backend == 'torch'
        else:
            assert op.backend == 'numba'

    def test_explicit_backend_override(self, small_geometry):
        """Test explicit backend selection overrides auto."""
        op = get_kernel_operator(
            small_geometry,
            backend='torch',
            device='cpu',
        )
        assert op.backend == 'torch'
        assert op.device.type == 'cpu'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


MPS_AVAILABLE = torch.backends.mps.is_available()

ON_THE_FLY_DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("mps", id="mps", marks=pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS not available")),
    pytest.param("cuda", id="cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")),
]

ON_THE_FLY_SETTINGS = [
    dict(num_neighbours=n, use_mask=True, mask_k=k, normalize_kernel=normalize, distance_weighting=distance,
         sigma_dist=2.0, hybrid=hybrid, sigma_anat=0.3, sigma_emission=0.4)
    for n, k, normalize, distance, hybrid in itertools.product(
        (3, 5), (7, 40), (True, False), (False, True), (False, True))
]


def _on_the_fly_images():
    # continuous random anatomy, so float32 and float64 rank neighbours the same way
    rng = np.random.default_rng(3)
    geometry = ImageGeometry(voxel_num_x=8, voxel_num_y=7, voxel_num_z=6)
    images = []
    for offset in (0.0, 0.5, 0.0):
        image = geometry.allocate()
        image.fill(rng.random((6, 7, 8)).astype(np.float32) + offset)
        images.append(image)
    return geometry, images


@pytest.mark.parametrize("device", ON_THE_FLY_DEVICES)
@pytest.mark.parametrize("parameters", ON_THE_FLY_SETTINGS)
def test_torch_on_the_fly_matches_numba(device, parameters):
    geometry, (anatomy, x, y) = _on_the_fly_images()
    numba_op = get_kernel_operator(geometry, backend="numba", precompute_weights=False, **parameters)
    torch_op = get_kernel_operator(geometry, backend="torch", device=device, precompute_weights=False, **parameters)
    for op in (numba_op, torch_op):
        op.set_anatomical_image(anatomy)
    np.testing.assert_allclose(torch_op.direct(x).as_array(), numba_op.direct(x).as_array(), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(torch_op.adjoint(y).as_array(), numba_op.adjoint(y).as_array(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("device", ON_THE_FLY_DEVICES)
def test_torch_on_the_fly_ties_keep_k_neighbours(device):
    geometry = ImageGeometry(voxel_num_x=8, voxel_num_y=7, voxel_num_z=6)
    anatomy = geometry.allocate(1.0)
    x = geometry.allocate(1.0)
    op = get_kernel_operator(geometry, backend="torch", device=device, precompute_weights=False,
                             num_neighbours=3, use_mask=True, mask_k=7, normalize_kernel=False)
    op.set_anatomical_image(anatomy)
    np.testing.assert_allclose(op.direct(x).as_array(), 7.0)
