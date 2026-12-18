"""PyTorch GPU implementation of the kernel operator for large-scale volumes.

This module provides a GPU-accelerated kernel operator using PyTorch CUDA kernels,
enabling processing of large volumes (e.g., 256³) on consumer GPUs with limited VRAM.

Key features:
- float32 precision (halves memory vs float64)
- Sparse neighbor masking for efficiency; mask indices are cached on CPU and
  transferred to the device in bounded batches, not kept resident on the GPU
- On-the-fly anatomical weights computed in bounded batches (only the CPU-delegation path caches them)
- Automatic device management
- Compatible API with BaseKernelOperator
"""

import numpy as np

# Import torch - define TORCH_AVAILABLE first, then try import
TORCH_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, OSError, AttributeError):
    torch = None  # type: ignore

from ..utils import get_array
from .kernel_operator import BaseKernelOperator, KernelOperator


class TorchKernelOperator(BaseKernelOperator):
    """
    GPU-accelerated kernel operator using PyTorch CUDA.

    Parameters
    ----------
    domain_geometry : ImageGeometry
        Domain geometry for the operator
    device : str, optional
        Device to use ('cuda', 'cuda:0', 'cpu', or 'auto'). Default: 'auto'
    dtype : str, optional
        Data type ('float32' or 'float64'). Default: 'float32' for memory efficiency
    **kwargs
        Additional parameters passed to BaseKernelOperator

    Attributes
    ----------
    device : torch.device
        PyTorch device (GPU or CPU)
    torch_dtype : torch.dtype
        PyTorch data type
    _mask_gpu : torch.Tensor or None
        Unused (always None); mask indices are cached on CPU (`_mask_cpu`) and
        transferred to the device in batches
    """

    def __init__(self, domain_geometry, device='auto', dtype='float32', **kwargs):
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not available. Install torch to use TorchKernelOperator."
            )

        max_gpu_batch_slices = kwargs.pop("max_gpu_batch_slices", 16)
        mask_chunk_limit_mb = kwargs.pop("mask_chunk_limit_mb", 256)

        cpu_kwargs = kwargs.copy()
        cpu_kwargs.pop("device", None)
        cpu_kwargs.pop("dtype", None)

        super().__init__(domain_geometry, **kwargs)
        self.backend = "torch"

        # Set device
        if device == 'auto':
            self.device = torch.device(self._resolve_device())
        else:
            self.device = torch.device(device)

        # Set dtype
        if dtype == 'float32':
            self.torch_dtype = torch.float32
            self.numpy_dtype = np.float32
        elif dtype == 'float64':
            self.torch_dtype = torch.float64
            self.numpy_dtype = np.float64
        else:
            raise ValueError(f"Unsupported dtype: {dtype}. Use 'float32' or 'float64'.")

        # GPU-specific caches
        self._mask_gpu = None
        self._mask_cpu = None
        self._normalisation_map_gpu = None
        self._normalisation_map_cpu = None
        self._thresholds = None
        self._cpu_operator = None
        self.max_gpu_batch_slices = max(1, int(max_gpu_batch_slices))
        if mask_chunk_limit_mb is None or mask_chunk_limit_mb <= 0:
            self.mask_chunk_limit_bytes = None
        else:
            self.mask_chunk_limit_bytes = int(mask_chunk_limit_mb * 1024 * 1024)

        if self.device.type == 'cpu':
            try:
                self._cpu_operator = KernelOperator(domain_geometry, **cpu_kwargs)
                self._cpu_operator.freeze_emission_kernel = self.freeze_emission_kernel
            except RuntimeError:
                self._cpu_operator = None

        # Print device info
        if self.device.type == 'cuda':
            gpu_name = torch.cuda.get_device_name(self.device)
            gpu_mem_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            print(f"TorchKernelOperator: Using {gpu_name} ({gpu_mem_gb:.1f} GB)")
        elif self.device.type == 'mps':
            print("TorchKernelOperator: Using Apple MPS")
        else:
            print("TorchKernelOperator: Using CPU (GPU not available)")

    @staticmethod
    def _resolve_device():
        if torch.cuda.is_available():
            return 'cuda'
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    @staticmethod
    def _pad_reflect_inclusive(tensor, pad):
        """
        Pad tensor along the last three dimensions using inclusive reflection,
        matching the boundary handling of the CPU kernels.
        """
        if pad <= 0:
            return tensor
        result = tensor
        dims = (-1, -2, -3)
        for dim in dims:
            size = result.size(dim)
            if pad > size:
                raise ValueError(f"Pad size {pad} exceeds dimension {size}")
            left = result.narrow(dim, 0, pad).flip(dim)
            right = result.narrow(dim, size - pad, pad).flip(dim)
            result = torch.cat([left, result, right], dim=dim)
        return result

    @staticmethod
    def _reflect_indices(indices, size):
        """Reflect indices into [0, size) with inclusive mirroring."""
        if size <= 1:
            return torch.zeros_like(indices, dtype=torch.int64)
        reflected = torch.where(indices < 0, -indices - 1, indices)
        reflected = torch.where(
            reflected >= size, 2 * size - reflected - 1, reflected
        )
        return reflected

    def _clear_cached_state(self):
        self._mask_gpu = None
        self._mask_cpu = None
        self._normalisation_map_gpu = None
        self._normalisation_map_cpu = None
        self._thresholds = None

    def set_anatomical_image(self, image):
        """Override to clear GPU caches when anatomical image changes."""
        super().set_anatomical_image(image)
        self._clear_cached_state()
        if self._cpu_operator is not None:
            self._cpu_operator.set_anatomical_image(image)

    def set_parameters(self, parameters):
        """Override to clear GPU caches when parameters change."""
        super().set_parameters(parameters)
        self._clear_cached_state()
        if self._cpu_operator is not None:
            self._cpu_operator.set_parameters(parameters)

    def precompute_mask(self, dtype=None):
        """
        Precompute sparse mask as integer indices using PyTorch.

        Returns
        -------
        torch.Tensor
            Mask indices of shape (s0, s1, s2, k) with indices in [0, n³)
        """
        if dtype is None:
            if not TORCH_AVAILABLE or torch is None:
                raise RuntimeError("PyTorch is required for TorchKernelOperator.")
            dtype = torch.int32

        if self.device.type == 'cpu':
            # Reuse the well-tested CPU implementation and convert to torch tensor
            mask_np = super().precompute_mask()
            mask_tensor = torch.from_numpy(mask_np.astype(np.int32)).to(self.device)
            mask_tensor = mask_tensor.to(dtype=dtype)
            self._mask_cpu = mask_tensor.cpu()
            self._mask_gpu = None
            return mask_tensor

        anat = self._validate_anatomical_image()
        n = self._validate_neighbourhood(anat.shape)
        total = n ** 3
        mask_k = self.parameters["mask_k"]
        k = mask_k if mask_k is not None else total
        k = max(1, min(int(k), total))

        # Get anatomical array and convert to torch tensor
        arr = np.ascontiguousarray(anat, dtype=self.numpy_dtype)
        anat_tensor = torch.from_numpy(arr).to(self.device)

        # Compute mask on GPU
        mask_indices = self._torch_precompute_mask(anat_tensor, n, k)
        if mask_indices.dtype != dtype:
            mask_indices = mask_indices.to(dtype=dtype)

        # Cache CPU copy and release GPU cache to minimise VRAM usage
        self._mask_cpu = mask_indices.cpu()
        self._mask_gpu = None

        return mask_indices

    @staticmethod
    def _mask_index_dtype(n):
        """Flat neighbour indices fit in int16 only while n³ stays within range."""
        return torch.int16 if n ** 3 <= 32767 else torch.int32

    def _get_mask_cpu(self, force_recompute=False, dtype=None):
        """Ensure the sparse mask is available on CPU with the desired dtype."""
        if dtype is None:
            if torch is None:
                raise RuntimeError("PyTorch is required for mask operations.")
            dtype = self._mask_index_dtype(int(self.parameters["num_neighbours"]))
        if force_recompute or self._mask_cpu is None or self._mask_cpu.dtype != dtype:
            self.precompute_mask(dtype=dtype)
            if self._mask_cpu is None:
                raise RuntimeError("Failed to precompute mask on CPU.")
            if self._mask_cpu.dtype != dtype:
                self._mask_cpu = self._mask_cpu.to(dtype)
        return self._mask_cpu

    def _select_batch_size(self, s0, s1, s2, k, mask_elem_bytes):
        """Select a batch size that respects mask chunk size limits."""
        base = min(s0, self.max_gpu_batch_slices)
        limit = self.mask_chunk_limit_bytes
        if limit is None or k <= 0:
            return base
        denom = s1 * s2 * k * max(1, int(mask_elem_bytes))
        if denom <= 0:
            return base
        max_from_limit = max(1, limit // denom)
        return max(1, min(base, max_from_limit))

    def precompute_anatomical_weights(self):
        """
        Pre-compute anatomical kernel weights. For GPU this computes weights on-the-fly
        in manageable batches and returns them as a torch tensor.
        """
        if self.device.type == 'cpu':
            if self._cpu_operator is None:
                raise RuntimeError(
                    "Numba backend required for TorchKernelOperator CPU fallback."
                )
            weights_np = self._cpu_operator.precompute_anatomical_weights()
            self.mask = self._cpu_operator.mask
            self._anatomical_weights = weights_np
            return torch.from_numpy(weights_np.astype(self.numpy_dtype)).to(self.device)

        anat = self._validate_anatomical_image()
        n = self._validate_neighbourhood(anat.shape)
        self._validate_sigmas()

        sigma_anat = self.parameters["sigma_anat"]
        sigma_dist = self.parameters["sigma_dist"]
        distance_weighting = self.parameters["distance_weighting"]
        use_mask = self.parameters["use_mask"]

        arr = np.ascontiguousarray(anat, dtype=self.numpy_dtype)
        anat_tensor = torch.from_numpy(arr).to(self.device)

        if use_mask:
            mask_cpu = self._get_mask_cpu(dtype=self._mask_index_dtype(n))
            weights = self._torch_precompute_anatomical_weights_sparse(
                anat_tensor, mask_cpu, n, sigma_anat, sigma_dist, distance_weighting
            )
        else:
            weights = self._torch_precompute_anatomical_weights_dense(
                anat_tensor, n, sigma_anat, sigma_dist, distance_weighting
            )

        return weights

    def _torch_precompute_anatomical_weights_sparse(self, anat_arr, mask_cpu, n,
                                                    sigma_anat, sigma_dist, distance_weighting):
        """
        Pre-compute anatomical weights for sparse masked neighbors (GPU).
        """
        s0, s1, s2 = anat_arr.shape
        half = n // 2
        k = mask_cpu.shape[3]
        sig2_an = 2.0 * sigma_anat * sigma_anat
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_dist = distance_weighting and sigma_dist > 0

        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        weights = torch.empty((s0, s1, s2, k), dtype=self.torch_dtype, device=self.device)

        mask_elem_bytes = mask_cpu.element_size()
        batch_size = self._select_batch_size(s0, s1, s2, k, mask_elem_bytes)
        j_base = torch.arange(s1, device=self.device, dtype=torch.int64).view(1, -1, 1) + half
        k_base = torch.arange(s2, device=self.device, dtype=torch.int64).view(1, 1, -1) + half

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            center_vals = anat_arr[i_start:i_end, :, :]
            mask_chunk = mask_cpu[i_start:i_end].to(self.device, non_blocking=True)
            i_base = (
                torch.arange(i_start, i_end, device=self.device, dtype=torch.int64)
                .view(-1, 1, 1)
                + half
            )

            for k_idx in range(k):
                flat_indices = mask_chunk[:, :, :, k_idx].to(torch.int64)

                dk = (flat_indices % n) - half
                dj = ((flat_indices // n) % n) - half
                di = (flat_indices // (n * n)) - half

                i_indices = i_base + di
                j_indices = j_base + dj
                k_indices = k_base + dk

                neighbor_vals = anat_padded[i_indices, j_indices, k_indices]
                diff_an = neighbor_vals - center_vals

                wi_an = torch.exp(-diff_an * diff_an / sig2_an)

                if use_dist:
                    di_f = di.to(self.torch_dtype)
                    dj_f = dj.to(self.torch_dtype)
                    dk_f = dk.to(self.torch_dtype)
                    dist_sq = di_f * di_f + dj_f * dj_f + dk_f * dk_f
                    wi_an = wi_an * torch.exp(-dist_sq / dist2_an)

                weights[i_start:i_end, :, :, k_idx] = wi_an

        return weights

    def _torch_precompute_anatomical_weights_dense(self, anat_arr, n, sigma_anat,
                                                   sigma_dist, distance_weighting):
        """
        Pre-compute anatomical weights for all n³ neighbors (GPU).
        """
        s0, s1, s2 = anat_arr.shape
        half = n // 2
        total = n ** 3
        sig2_an = 2.0 * sigma_anat * sigma_anat
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_dist = distance_weighting and sigma_dist > 0

        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        weights = torch.empty((s0, s1, s2, total), dtype=self.torch_dtype, device=self.device)

        offsets = []
        for di in range(-half, half + 1):
            for dj in range(-half, half + 1):
                for dk in range(-half, half + 1):
                    offsets.append((di, dj, dk))

        batch_size = min(s0, self.max_gpu_batch_slices)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            center_vals = anat_arr[i_start:i_end, :, :].unsqueeze(-1)

            for idx, (di, dj, dk) in enumerate(offsets):
                ii = slice(i_start + half + di, i_end + half + di)
                jj = slice(half + dj, half + dj + s1)
                kk = slice(half + dk, half + dk + s2)

                neighbor_vals = anat_padded[ii, jj, kk].unsqueeze(-1)
                diff_an = neighbor_vals - center_vals

                wi_an = torch.exp(-diff_an * diff_an / sig2_an)

                if use_dist:
                    dist_sq = (di * di + dj * dj + dk * dk)
                    dist_weight = torch.tensor(
                        np.exp(-dist_sq / dist2_an), dtype=self.torch_dtype, device=self.device
                    )
                    wi_an = wi_an * dist_weight

                weights[i_start:i_end, :, :, idx] = wi_an.squeeze(-1)

        return weights

    def _torch_precompute_anatomical_weight_sum_dense(self, anat_arr, n, sigma_anat,
                                                      sigma_dist, distance_weighting,
                                                      thresholds=None):
        """
        Per-voxel sum of dense anatomical weights, computed in batches over rows
        and neighbours so the full (s0, s1, s2, n³) weight tensor is never allocated.
        """
        s0, s1, s2 = anat_arr.shape
        half = n // 2
        sig2_an = 2.0 * sigma_anat * sigma_anat
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_dist = distance_weighting and sigma_dist > 0

        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        offsets = []
        for di in range(-half, half + 1):
            for dj in range(-half, half + 1):
                for dk in range(-half, half + 1):
                    offsets.append((di, dj, dk))

        wsum = torch.zeros((s0, s1, s2), dtype=self.torch_dtype, device=self.device)
        batch_size = min(s0, self.max_gpu_batch_slices)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            center_anat = anat_arr[i_start:i_end, :, :]
            batch_sum = torch.zeros(
                (i_end - i_start, s1, s2), dtype=self.torch_dtype, device=self.device
            )
            if thresholds is not None:
                limit, last = thresholds[0][i_start:i_end], thresholds[1][i_start:i_end]

            for idx, (di, dj, dk) in enumerate(offsets):
                ii = slice(i_start + half + di, i_end + half + di)
                jj = slice(half + dj, half + dj + s1)
                kk = slice(half + dk, half + dk + s2)

                neighbor_anat = anat_padded[ii, jj, kk]
                diff_an = neighbor_anat - center_anat
                w = torch.exp(-diff_an * diff_an / sig2_an)
                if thresholds is not None:
                    w = w * self._within_threshold(diff_an, limit, last, idx)

                if use_dist:
                    dist_sq = di * di + dj * dj + dk * dk
                    w = w * float(np.exp(-dist_sq / dist2_an))

                batch_sum += w

            wsum[i_start:i_end, :, :] = batch_sum

        return wsum

    def _torch_anatomical_weight_sum_fixed(self):
        """
        Per-voxel weight sum for a fixed (non-hybrid) kernel, using bounded memory.
        """
        anat = self._validate_anatomical_image()
        n = self._validate_neighbourhood(anat.shape)
        self._validate_sigmas()

        if self.parameters["use_mask"] and self.parameters["precompute_weights"]:
            # Sparse weights only materialise k neighbours per voxel.
            return self.precompute_anatomical_weights().sum(dim=-1)

        arr = np.ascontiguousarray(anat, dtype=self.numpy_dtype)
        anat_tensor = torch.from_numpy(arr).to(self.device)
        return self._torch_precompute_anatomical_weight_sum_dense(
            anat_tensor,
            n,
            self.parameters["sigma_anat"],
            self.parameters["sigma_dist"],
            self.parameters["distance_weighting"],
            self._get_thresholds() if self.parameters["use_mask"] else None,
        )

    def _torch_precompute_mask(self, anat_arr, n, k_keep):
        """
        PyTorch implementation of sparse mask precomputation.

        For each voxel, find k_keep neighbors with smallest anatomical intensity differences.

        Parameters
        ----------
        anat_arr : torch.Tensor
            Anatomical image of shape (s0, s1, s2)
        n : int
            Neighborhood size (n×n×n cube)
        k_keep : int
            Number of neighbors to keep per voxel

        Returns
        -------
        torch.Tensor
            Integer indices of shape (s0, s1, s2, k_keep) with values in [0, n³)
        """
        s0, s1, s2 = anat_arr.shape
        half = n // 2
        total = n ** 3
        index_dtype = self._mask_index_dtype(n)

        # Create output tensor for mask indices
        mask_indices = torch.empty((s0, s1, s2, k_keep), dtype=index_dtype, device=self.device)

        # Pad anatomical array for boundary handling (reflection)
        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        # Build all n³ neighbor offsets
        offsets = []
        for di in range(-half, half + 1):
            for dj in range(-half, half + 1):
                for dk in range(-half, half + 1):
                    offsets.append((di, dj, dk))

        offset_indices = torch.arange(total, device=self.device, dtype=torch.int64)

        # For each voxel, gather neighbor values and compute differences
        # Process in batches to avoid OOM on very large volumes
        mask_elem_bytes = mask_indices.element_size()
        batch_size = self._select_batch_size(s0, s1, s2, k_keep, mask_elem_bytes)
        chunk_size = 32  # Number of neighbor offsets to process at once

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            batch_size_actual = i_end - i_start

            center_vals = anat_arr[i_start:i_end, :, :].unsqueeze(-1)  # (batch, s1, s2, 1)

            # Track best k differences/indices so far
            best_vals = torch.full(
                (batch_size_actual, s1, s2, k_keep),
                float("inf"),
                dtype=anat_arr.dtype,
                device=self.device,
            )
            best_idx = torch.zeros(
                (batch_size_actual, s1, s2, k_keep),
                dtype=index_dtype,
                device=self.device,
            )

            for chunk_start in range(0, total, chunk_size):
                chunk_end = min(chunk_start + chunk_size, total)
                current_size = chunk_end - chunk_start

                # Gather neighbor values for this chunk
                neighbor_vals = torch.empty(
                    (batch_size_actual, s1, s2, current_size),
                    dtype=anat_arr.dtype,
                    device=self.device,
                )

                for local_idx, global_idx in enumerate(range(chunk_start, chunk_end)):
                    di, dj, dk = offsets[global_idx]
                    ii = i_start + half + di
                    jj = slice(half + dj, half + dj + s1)
                    kk = slice(half + dk, half + dk + s2)
                    neighbor_vals[:, :, :, local_idx] = anat_padded[
                        ii:ii + batch_size_actual, jj, kk
                    ]

                diffs = torch.abs(neighbor_vals - center_vals)

                combined_vals = torch.cat([best_vals, diffs], dim=-1)
                combined_idx = torch.cat(
                    [
                        best_idx.to(torch.int64),
                        offset_indices[chunk_start:chunk_end]
                        .view(1, 1, 1, current_size)
                        .expand(batch_size_actual, s1, s2, current_size),
                    ],
                    dim=-1,
                )

                top_vals, top_pos = torch.topk(
                    combined_vals, k_keep, dim=-1, largest=False, sorted=True
                )
                best_vals = top_vals
                best_idx = torch.gather(combined_idx, -1, top_pos).to(index_dtype)

            mask_indices[i_start:i_end, :, :, :] = best_idx

        return mask_indices

    # With precompute_weights=False the sparse mask is replaced by each voxel's k-th neighbour feature distance
    # and window index, as in the numba backend, and the masked kernel runs through the dense per-offset loops.

    def _get_thresholds(self, force_recompute=False):
        if force_recompute or self._thresholds is None:
            anat = self._validate_anatomical_image()
            n = self._validate_neighbourhood(anat.shape)
            mask_k = self.parameters["mask_k"]
            k = n ** 3 if mask_k is None else max(1, min(int(mask_k), n ** 3))
            anat_tensor = torch.from_numpy(np.ascontiguousarray(anat, dtype=self.numpy_dtype)).to(self.device)
            self._thresholds = self._torch_neighbour_thresholds(anat_tensor, n, k)
        return self._thresholds

    def _torch_neighbour_thresholds(self, anat_arr, n, k):
        s0, s1, s2 = anat_arr.shape
        half = n // 2
        total = n ** 3
        anat_padded = self._pad_reflect_inclusive(anat_arr, half)
        offsets = [
            (di, dj, dk)
            for di in range(-half, half + 1)
            for dj in range(-half, half + 1)
            for dk in range(-half, half + 1)
        ]

        limit = torch.empty((s0, s1, s2), dtype=self.torch_dtype, device=self.device)
        last = torch.empty((s0, s1, s2), dtype=torch.int32, device=self.device)
        # Distances plus the int64 cumulative tie count.
        batch_size = self._select_batch_size(s0, s1, s2, total, anat_arr.element_size() + 8)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            center_anat = anat_arr[i_start:i_end, :, :]
            diffs = torch.empty(
                (i_end - i_start, s1, s2, total), dtype=self.torch_dtype, device=self.device
            )
            for idx, (di, dj, dk) in enumerate(offsets):
                diffs[..., idx] = (
                    anat_padded[
                        i_start + half + di:i_end + half + di,
                        half + dj:half + dj + s1,
                        half + dk:half + dk + s2,
                    ]
                    - center_anat
                ).abs()

            kth = torch.kthvalue(diffs, k, dim=-1, keepdim=True).values
            closer = (diffs < kth).sum(dim=-1, keepdim=True)
            ties_seen = (diffs == kth).cumsum(dim=-1)
            limit[i_start:i_end] = kth.squeeze(-1)
            last[i_start:i_end] = (ties_seen < k - closer).sum(dim=-1).to(torch.int32)

        return limit, last

    @staticmethod
    def _within_threshold(diff_an, limit, last, idx):
        d = diff_an.abs()
        return (d < limit) | ((d == limit) & (idx <= last))

    def neighbourhood_kernel(self, x, image, num_neighbours, sigma_anat, sigma_dist,
                            sigma_emission, normalize_kernel, use_mask, recalc_mask,
                            distance_weighting, hybrid):
        """
        Apply the kernel operator forward pass (GPU implementation).

        This is the main entry point called by direct().
        """
        self._validate_sigma("sigma_anat", sigma_anat)
        if self.device.type == 'cpu':
            if self._cpu_operator is None:
                raise RuntimeError(
                    "Numba backend required for TorchKernelOperator CPU fallback."
                )
            self._cpu_operator.freeze_emission_kernel = self.freeze_emission_kernel
            self._cpu_operator.frozen_emission_kernel = self.frozen_emission_kernel
            result = self._cpu_operator.neighbourhood_kernel(
                x,
                image,
                num_neighbours,
                sigma_anat,
                sigma_dist,
                sigma_emission,
                normalize_kernel,
                use_mask,
                recalc_mask,
                distance_weighting,
                hybrid,
            )
            self.frozen_emission_kernel = self._cpu_operator.frozen_emission_kernel
            norm = self._cpu_operator._normalisation_map
            if norm is not None:
                self._normalisation_map = norm.astype(self.numpy_dtype, copy=False)
                if torch is not None:
                    self._normalisation_map_cpu = torch.from_numpy(self._normalisation_map).to(
                        self.device, dtype=self.torch_dtype
                    )
                else:
                    self._normalisation_map_cpu = None
            else:
                self._normalisation_map = None
                self._normalisation_map_cpu = None
            self._normalisation_map_gpu = None
            return result

        # Get arrays and convert to torch tensors
        arr = get_array(image)
        x_arr = get_array(x)

        # Convert to torch tensors on GPU
        x_tensor = torch.from_numpy(np.ascontiguousarray(x_arr, dtype=self.numpy_dtype)).to(self.device)
        anat_tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=self.numpy_dtype)).to(self.device)

        # Handle hybrid mode
        if hybrid:
            ref_arr = self._update_hybrid_reference(x_arr)
            ref_tensor = torch.from_numpy(np.ascontiguousarray(ref_arr, dtype=self.numpy_dtype)).to(self.device)
        else:
            ref_tensor = x_tensor

        # Normalization array
        if normalize_kernel:
            norm_tensor = torch.zeros_like(anat_tensor, dtype=self.torch_dtype)
        else:
            norm_tensor = torch.zeros((1, 1, 1), dtype=self.torch_dtype, device=self.device)

        n = num_neighbours

        # Use sparse or dense kernel based on masking
        if use_mask and self.parameters["precompute_weights"]:
            mask_cpu = self._get_mask_cpu(
                force_recompute=recalc_mask, dtype=self._mask_index_dtype(n)
            )
            res_tensor = self._torch_kernel_forward_sparse(
                x_tensor,
                ref_tensor,
                anat_tensor,
                mask_cpu,
                norm_tensor,
                n,
                sigma_anat,
                sigma_dist,
                sigma_emission,
                normalize_kernel,
                hybrid,
                distance_weighting,
            )
        else:
            res_tensor = self._torch_kernel_forward_dense(
                x_tensor,
                ref_tensor,
                anat_tensor,
                norm_tensor,
                n,
                sigma_anat,
                sigma_dist,
                sigma_emission,
                normalize_kernel,
                hybrid,
                distance_weighting,
                self._get_thresholds(recalc_mask) if use_mask else None,
            )

        # Convert back to numpy
        res = res_tensor.cpu().numpy()

        # Store normalization map
        if normalize_kernel:
            norm_cpu = norm_tensor.cpu()
            self._normalisation_map = norm_cpu.numpy()
            self._normalisation_map_cpu = norm_cpu
            self._normalisation_map_gpu = None
        else:
            self._normalisation_map = None
            self._normalisation_map_gpu = None
            self._normalisation_map_cpu = None

        # Fill output; clone the input (not the anatomical image) so the
        # output dtype follows the data being transformed.
        out = x.clone()
        out.fill(res)

        if use_mask:
            self._mask_gpu = None

        return out

    def _torch_kernel_forward_sparse(self, x_arr, ref_arr, anat_arr, mask_cpu,
                                     norm_arr, n, sigma_anat, sigma_dist,
                                     sigma_emission, normalize, hybrid, distance_weighting):
        """
        Forward kernel computing anatomical weights on-the-fly (sparse version).

        Parameters
        ----------
        x_arr : torch.Tensor
            Input emission data (s0, s1, s2)
        ref_arr : torch.Tensor
            Reference emission data for hybrid mode (s0, s1, s2)
        anat_arr : torch.Tensor
            Anatomical data (s0, s1, s2)
        mask_cpu : torch.Tensor
            Sparse mask indices stored on CPU (s0, s1, s2, k) as int16 or int32
        norm_arr : torch.Tensor
            Normalization array (s0, s1, s2) or (1, 1, 1)
        n : int
            Neighborhood size
        sigma_anat : float
            Anatomical similarity sigma
        sigma_dist : float
            Distance weighting sigma
        sigma_emission : float
            Emission similarity sigma
        normalize : bool
            Whether to normalize kernel
        hybrid : bool
            Whether to use hybrid mode (HKRL)
        distance_weighting : bool
            Whether to apply geometric distance weighting

        Returns
        -------
        torch.Tensor
            Filtered output (s0, s1, s2)
        """
        s0, s1, s2 = x_arr.shape
        half = n // 2
        k = mask_cpu.shape[3]
        sig2_an = 2.0 * sigma_anat * sigma_anat
        sig2_em = 2.0 * sigma_emission * sigma_emission
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_em = hybrid and sigma_emission > 0
        use_dist = distance_weighting and sigma_dist > 0

        out = torch.empty_like(x_arr)

        # Pad arrays for boundary handling
        x_padded = self._pad_reflect_inclusive(x_arr, half)
        ref_padded = self._pad_reflect_inclusive(ref_arr, half)
        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        # Process in batches to manage memory
        mask_elem_bytes = mask_cpu.element_size()
        batch_size = self._select_batch_size(s0, s1, s2, k, mask_elem_bytes)
        j_base = torch.arange(s1, device=self.device, dtype=torch.int64).view(1, -1, 1) + half
        k_base = torch.arange(s2, device=self.device, dtype=torch.int64).view(1, 1, -1) + half
        sumv_buf = torch.empty((batch_size, s1, s2), dtype=self.torch_dtype, device=self.device)
        wsum_buf = torch.empty((batch_size, s1, s2), dtype=self.torch_dtype, device=self.device)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            batch_size_actual = i_end - i_start
            center_anat = anat_arr[i_start:i_end, :, :]
            mask_chunk = mask_cpu[i_start:i_end].to(self.device, non_blocking=True)
            i_base = (
                torch.arange(i_start, i_end, device=self.device, dtype=torch.int64)
                .view(-1, 1, 1)
                + half
            )

            # Get center reference values if hybrid
            if hybrid:
                c_ref = ref_arr[i_start:i_end, :, :]  # (batch, s1, s2)

            # Accumulate weighted sum and weight sum
            sumv = sumv_buf[:batch_size_actual]
            wsum = wsum_buf[:batch_size_actual]
            sumv.zero_()
            wsum.zero_()

            # Iterate over k neighbors
            for k_idx in range(k):
                # Get flat indices for this neighbor
                flat_indices = mask_chunk[:, :, :, k_idx].to(torch.int64)

                # Convert flat index to offset (di, dj, dk)
                dk = (flat_indices % n) - half
                dj = ((flat_indices // n) % n) - half
                di = (flat_indices // (n * n)) - half

                # Create index grids for gathering
                i_indices = i_base + di
                j_indices = j_base + dj
                k_indices = k_base + dk

                # Gather neighbor values
                x_neighbor = x_padded[i_indices, j_indices, k_indices]
                neighbor_anat = anat_padded[i_indices, j_indices, k_indices]

                # Compute anatomical weight
                diff_an = neighbor_anat - center_anat
                w = torch.exp(-diff_an * diff_an / sig2_an)

                if use_dist:
                    di_f = di.to(self.torch_dtype)
                    dj_f = dj.to(self.torch_dtype)
                    dk_f = dk.to(self.torch_dtype)
                    dist_sq = di_f * di_f + dj_f * dj_f + dk_f * dk_f
                    w = w * torch.exp(-dist_sq / dist2_an)

                # Apply emission weight if hybrid
                if use_em:
                    ref_neighbor = ref_padded[i_indices, j_indices, k_indices]
                    diff_em = ref_neighbor - c_ref
                    w = w * torch.exp(-diff_em * diff_em / sig2_em)

                # Accumulate
                sumv += x_neighbor * w
                wsum += w

            # Normalize if requested
            if normalize:
                valid = wsum > 1e-12
                sumv = torch.where(valid, sumv / wsum, sumv)
                norm_update = torch.where(valid, wsum, torch.ones_like(wsum))
                norm_arr[i_start:i_end, :, :] = norm_update.to(norm_arr.dtype)

            out[i_start:i_end, :, :] = sumv

        return out

    def _torch_kernel_forward_dense(self, x_arr, ref_arr, anat_arr, norm_arr, n,
                                    sigma_anat, sigma_dist, sigma_emission,
                                    normalize, hybrid, distance_weighting,
                                    thresholds=None):
        """
        Forward kernel computing anatomical weights on-the-fly (dense version, all n³ neighbors).

        This is similar to sparse but iterates over all n³ neighbors.
        """
        s0, s1, s2 = x_arr.shape
        half = n // 2
        sig2_an = 2.0 * sigma_anat * sigma_anat
        sig2_em = 2.0 * sigma_emission * sigma_emission
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_em = hybrid and sigma_emission > 0
        use_dist = distance_weighting and sigma_dist > 0

        out = torch.empty_like(x_arr)

        # Pad arrays
        x_padded = self._pad_reflect_inclusive(x_arr, half)
        ref_padded = self._pad_reflect_inclusive(ref_arr, half)
        anat_padded = self._pad_reflect_inclusive(anat_arr, half)

        # Build offsets
        offsets = []
        for di in range(-half, half + 1):
            for dj in range(-half, half + 1):
                for dk in range(-half, half + 1):
                    offsets.append((di, dj, dk))

        # Process in batches
        batch_size = min(s0, self.max_gpu_batch_slices)
        sumv_buf = torch.empty((batch_size, s1, s2), dtype=self.torch_dtype, device=self.device)
        wsum_buf = torch.empty((batch_size, s1, s2), dtype=self.torch_dtype, device=self.device)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)
            batch_size_actual = i_end - i_start

            center_anat = anat_arr[i_start:i_end, :, :]

            if hybrid:
                c_ref = ref_arr[i_start:i_end, :, :]
            if thresholds is not None:
                limit, last = thresholds[0][i_start:i_end], thresholds[1][i_start:i_end]

            sumv = sumv_buf[:batch_size_actual]
            wsum = wsum_buf[:batch_size_actual]
            sumv.zero_()
            wsum.zero_()

            for idx, (di, dj, dk) in enumerate(offsets):
                ii = slice(i_start + half + di, i_end + half + di)
                jj = slice(half + dj, half + dj + s1)
                kk = slice(half + dk, half + dk + s2)

                x_neighbor = x_padded[ii, jj, kk]
                neighbor_anat = anat_padded[ii, jj, kk]
                diff_an = neighbor_anat - center_anat
                w = torch.exp(-diff_an * diff_an / sig2_an)
                if thresholds is not None:
                    w = w * self._within_threshold(diff_an, limit, last, idx)

                if use_dist:
                    dist_sq = (di * di + dj * dj + dk * dk)
                    dist_weight = torch.tensor(
                        np.exp(-dist_sq / dist2_an), dtype=self.torch_dtype, device=self.device
                    )
                    w = w * dist_weight

                if use_em:
                    ref_neighbor = ref_padded[ii, jj, kk]
                    diff_em = ref_neighbor - c_ref
                    w = w * torch.exp(-diff_em * diff_em / sig2_em)

                sumv += x_neighbor * w
                wsum += w

            if normalize:
                valid = wsum > 1e-12
                sumv = torch.where(valid, sumv / wsum, sumv)
                norm_update = torch.where(valid, wsum, torch.ones_like(wsum))
                norm_arr[i_start:i_end, :, :] = norm_update.to(norm_arr.dtype)

            out[i_start:i_end, :, :] = sumv

        return out

    def adjoint(self, x, out=None):
        """
        Adjoint operator (GPU implementation).
        """
        self._validate_inputs(x)
        if self.device.type == 'cpu':
            if self._cpu_operator is None:
                raise RuntimeError(
                    "Numba backend required for TorchKernelOperator CPU fallback."
                )
            self._cpu_operator.freeze_emission_kernel = self.freeze_emission_kernel
            self._cpu_operator.frozen_emission_kernel = self.frozen_emission_kernel
            res = self._cpu_operator.adjoint(x, out=out)
            self.frozen_emission_kernel = self._cpu_operator.frozen_emission_kernel
            norm = self._cpu_operator._normalisation_map
            if norm is not None:
                self._normalisation_map = norm.astype(self.numpy_dtype, copy=False)
                if torch is not None:
                    self._normalisation_map_cpu = torch.from_numpy(self._normalisation_map).to(
                        self.device, dtype=self.torch_dtype
                    )
                else:
                    self._normalisation_map_cpu = None
            else:
                self._normalisation_map = None
                self._normalisation_map_cpu = None
            self._normalisation_map_gpu = None
            return res

        x_arr = get_array(x)
        p = self.parameters

        # Convert to torch tensors
        x_tensor = torch.from_numpy(np.ascontiguousarray(x_arr, dtype=self.numpy_dtype)).to(self.device)

        # Get normalization map
        if p["normalize_kernel"]:
            if self._normalisation_map_gpu is None:
                if self._normalisation_map_cpu is None:
                    if p["hybrid"]:
                        self._get_hybrid_reference()
                        raise RuntimeError(
                            "Normalization map has not been initialised. "
                            "Call direct() before adjoint() when using a hybrid kernel."
                        )
                    wsum = self._torch_anatomical_weight_sum_fixed()
                    wsum = torch.where(wsum > 1e-12, wsum, torch.ones_like(wsum))
                    self._normalisation_map_cpu = wsum.to(self.torch_dtype).cpu()
                    self._normalisation_map = self._normalisation_map_cpu.numpy()
                self._normalisation_map_gpu = self._normalisation_map_cpu.to(
                    self.device, dtype=self.torch_dtype
                )
            norm_tensor = self._normalisation_map_gpu
        else:
            norm_tensor = torch.zeros((1, 1, 1), dtype=self.torch_dtype, device=self.device)

        n = p["num_neighbours"]

        if self.anatomical_image is None:
            raise RuntimeError("An anatomical image must be set before calling adjoint().")
        anat_arr = np.ascontiguousarray(get_array(self.anatomical_image), dtype=self.numpy_dtype)
        anat_tensor = torch.from_numpy(anat_arr).to(self.device)

        # Get reference for hybrid mode
        if p["hybrid"]:
            ref_arr = self._get_hybrid_reference()
            ref_tensor = torch.from_numpy(np.ascontiguousarray(ref_arr, dtype=self.numpy_dtype)).to(self.device)
        else:
            ref_tensor = x_tensor

        # Use sparse or dense adjoint based on masking
        if p["use_mask"] and p["precompute_weights"]:
            mask_cpu = self._get_mask_cpu(dtype=self._mask_index_dtype(n))
            res_tensor = self._torch_adjoint_sparse(
                x_tensor,
                ref_tensor,
                anat_tensor,
                mask_cpu,
                norm_tensor,
                n,
                p["sigma_anat"],
                p["sigma_dist"],
                p["sigma_emission"],
                p["hybrid"],
                p["distance_weighting"],
            )
        else:
            res_tensor = self._torch_adjoint_dense(
                x_tensor,
                ref_tensor,
                anat_tensor,
                norm_tensor,
                n,
                p["sigma_anat"],
                p["sigma_dist"],
                p["sigma_emission"],
                p["hybrid"],
                p["distance_weighting"],
                self._get_thresholds() if p["use_mask"] else None,
            )

        # Convert back to numpy
        res = res_tensor.cpu().numpy()

        # Fill output
        img = x.clone()
        img.fill(res)
        if p["use_mask"]:
            self._mask_gpu = None
        if p["normalize_kernel"]:
            self._normalisation_map_gpu = None

        if out is None:
            return img
        out.fill(res)
        return out

    def _torch_adjoint_sparse(self, x_arr, ref_arr, anat_arr, mask_cpu,
                              norm_arr, n, sigma_anat, sigma_dist,
                              sigma_emission, hybrid, distance_weighting):
        """
        Adjoint kernel computing anatomical weights on-the-fly (sparse version).
        """
        s0, s1, s2 = x_arr.shape
        half = n // 2
        k = mask_cpu.shape[3]
        sig2_an = 2.0 * sigma_anat * sigma_anat
        sig2_em = 2.0 * sigma_emission * sigma_emission
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_em = hybrid and sigma_emission > 0
        use_dist = distance_weighting and sigma_dist > 0

        out = torch.zeros((s0, s1, s2), dtype=self.torch_dtype, device=self.device)
        out_flat = out.view(-1)

        # Process in batches
        mask_elem_bytes = mask_cpu.element_size()
        batch_size = self._select_batch_size(s0, s1, s2, k, mask_elem_bytes)
        j_base = torch.arange(s1, device=self.device, dtype=torch.int64).view(1, -1, 1)
        k_base = torch.arange(s2, device=self.device, dtype=torch.int64).view(1, 1, -1)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)

            val = x_arr[i_start:i_end, :, :]
            if norm_arr.numel() > 1:
                norm = norm_arr[i_start:i_end, :, :]
                val = torch.where(norm > 1e-12, val / norm, torch.zeros_like(val))

            center_anat = anat_arr[i_start:i_end, :, :]
            mask_chunk = mask_cpu[i_start:i_end].to(self.device, non_blocking=True)
            i_base = torch.arange(i_start, i_end, device=self.device, dtype=torch.int64).view(-1, 1, 1)

            if hybrid:
                c_ref = ref_arr[i_start:i_end, :, :]

            for k_idx in range(k):
                flat_indices = mask_chunk[:, :, :, k_idx].to(torch.int64)

                dk = (flat_indices % n) - half
                dj = ((flat_indices // n) % n) - half
                di = (flat_indices // (n * n)) - half

                i_indices = self._reflect_indices(i_base + di, s0)
                j_indices = self._reflect_indices(j_base + dj, s1)
                k_indices = self._reflect_indices(k_base + dk, s2)

                neighbor_anat = anat_arr[i_indices, j_indices, k_indices]
                diff_an = neighbor_anat - center_anat
                w = torch.exp(-diff_an * diff_an / sig2_an)

                if use_dist:
                    di_f = di.to(self.torch_dtype)
                    dj_f = dj.to(self.torch_dtype)
                    dk_f = dk.to(self.torch_dtype)
                    dist_sq = di_f * di_f + dj_f * dj_f + dk_f * dk_f
                    w = w * torch.exp(-dist_sq / dist2_an)

                if use_em:
                    ref_neighbor = ref_arr[i_indices, j_indices, k_indices]
                    diff_em = ref_neighbor - c_ref
                    w = w * torch.exp(-diff_em * diff_em / sig2_em)

                contrib = val * w
                linear_idx = (i_indices * s1 + j_indices) * s2 + k_indices
                out_flat.scatter_add_(0, linear_idx.reshape(-1), contrib.reshape(-1))

        return out

    def _torch_adjoint_dense(self, x_arr, ref_arr, anat_arr, norm_arr,
                             n, sigma_anat, sigma_dist, sigma_emission,
                             hybrid, distance_weighting, thresholds=None):
        """
        Adjoint kernel computing anatomical weights on-the-fly (dense version).
        """
        s0, s1, s2 = x_arr.shape
        half = n // 2
        sig2_an = 2.0 * sigma_anat * sigma_anat
        sig2_em = 2.0 * sigma_emission * sigma_emission
        dist2_an = 2.0 * sigma_dist * sigma_dist
        use_em = hybrid and sigma_emission > 0
        use_dist = distance_weighting and sigma_dist > 0

        out = torch.zeros((s0, s1, s2), dtype=self.torch_dtype, device=self.device)
        out_flat = out.view(-1)

        offsets = []
        for di in range(-half, half + 1):
            for dj in range(-half, half + 1):
                for dk in range(-half, half + 1):
                    offsets.append((di, dj, dk))

        batch_size = min(s0, self.max_gpu_batch_slices)
        j_base = torch.arange(s1, device=self.device, dtype=torch.int64).view(1, -1, 1)
        k_base = torch.arange(s2, device=self.device, dtype=torch.int64).view(1, 1, -1)

        for i_start in range(0, s0, batch_size):
            i_end = min(i_start + batch_size, s0)

            val = x_arr[i_start:i_end, :, :]
            if norm_arr.numel() > 1:
                norm = norm_arr[i_start:i_end, :, :]
                val = torch.where(norm > 1e-12, val / norm, torch.zeros_like(val))

            center_anat = anat_arr[i_start:i_end, :, :]
            i_base = torch.arange(i_start, i_end, device=self.device, dtype=torch.int64).view(-1, 1, 1)

            if hybrid:
                c_ref = ref_arr[i_start:i_end, :, :]
            if thresholds is not None:
                limit, last = thresholds[0][i_start:i_end], thresholds[1][i_start:i_end]

            for idx, (di, dj, dk) in enumerate(offsets):
                i_indices = self._reflect_indices(i_base + di, s0)
                j_indices = self._reflect_indices(j_base + dj, s1)
                k_indices = self._reflect_indices(k_base + dk, s2)

                neighbor_anat = anat_arr[i_indices, j_indices, k_indices]
                diff_an = neighbor_anat - center_anat
                w = torch.exp(-diff_an * diff_an / sig2_an)
                if thresholds is not None:
                    w = w * self._within_threshold(diff_an, limit, last, idx)

                if use_dist:
                    dist_sq = (di * di + dj * dj + dk * dk)
                    dist_weight = float(np.exp(-dist_sq / dist2_an))
                    w = w * dist_weight

                if use_em:
                    ref_neighbor = ref_arr[i_indices, j_indices, k_indices]
                    diff_em = ref_neighbor - c_ref
                    w = w * torch.exp(-diff_em * diff_em / sig2_em)

                contrib = val * w
                linear_idx = (i_indices * s1 + j_indices) * s2 + k_indices
                out_flat.scatter_add_(0, linear_idx.reshape(-1), contrib.reshape(-1))

        return out

    def clear_gpu(self, release_cached_tensors=True):
        """
        Release GPU memory cache and optionally drop cached tensors.

        Parameters
        ----------
        release_cached_tensors : bool, optional
            If True (default), clears cached tensors such as masks and
            normalization maps so memory can be reclaimed by the CUDA allocator.
        """
        if release_cached_tensors:
            self._mask_gpu = None
            self._mask_cpu = None
            self._normalisation_map_gpu = None
            self._normalisation_map_cpu = None
            self._thresholds = None

        if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __del__(self):
        """Clean up GPU memory on deletion."""
        # Safe cleanup: torch might be None during interpreter shutdown
        if TORCH_AVAILABLE and torch is not None:
            try:
                self.clear_gpu()
            except Exception:
                pass  # Ignore errors during cleanup


def get_torch_kernel_operator(domain_geometry, **kwargs):
    """
    Factory function to create a TorchKernelOperator.

    Parameters
    ----------
    domain_geometry : ImageGeometry
        Domain geometry
    **kwargs
        Parameters passed to TorchKernelOperator

    Returns
    -------
    TorchKernelOperator
        GPU-accelerated kernel operator
    """
    return TorchKernelOperator(domain_geometry, **kwargs)
