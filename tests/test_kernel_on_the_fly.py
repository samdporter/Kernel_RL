import itertools

import numpy as np
import pytest
from cil.framework import ImageGeometry

from krl.operators.kernel_operator import KernelOperator


def make_image(array):
    z, y, x = array.shape
    geometry = ImageGeometry(voxel_num_x=x, voxel_num_y=y, voxel_num_z=z, dtype=np.float64)
    image = geometry.allocate()
    image.fill(array)
    return image


def make_operator(anatomy, **parameters):
    op = KernelOperator(anatomy.geometry, **parameters)
    op.set_anatomical_image(anatomy)
    return op


@pytest.fixture
def images():
    # continuous random anatomy, so there are no ties in feature distance
    rng = np.random.default_rng(3)
    shape = (6, 7, 8)
    return make_image(rng.random(shape)), make_image(rng.random(shape) + 0.5), make_image(rng.random(shape))


SETTINGS = [
    dict(num_neighbours=n, use_mask=use_mask, mask_k=k, normalize_kernel=normalize,
         distance_weighting=distance, sigma_dist=2.0, hybrid=hybrid, sigma_anat=0.3, sigma_emission=0.4)
    for n, (use_mask, k), normalize, distance, hybrid in itertools.product(
        (3, 5), ((True, 7), (True, 40), (False, None)), (True, False), (False, True), (False, True))
]


@pytest.mark.parametrize("parameters", SETTINGS)
def test_matches_precomputed_weights(images, parameters):
    anatomy, x, y = images
    stored = make_operator(anatomy, **parameters)
    on_the_fly = make_operator(anatomy, precompute_weights=False, **parameters)
    forward, expected = on_the_fly.direct(x).as_array(), stored.direct(x).as_array()
    if parameters["use_mask"] and parameters["distance_weighting"]:
        # Mirrored voxels at the edge tie in feature distance with the voxels they copy but not in distance, and the
        # precomputed mask breaks such ties arbitrarily, so only the interior is comparable.
        h = parameters["num_neighbours"] // 2
        np.testing.assert_allclose(forward[h:-h, h:-h, h:-h], expected[h:-h, h:-h, h:-h], rtol=1e-10)
        return
    np.testing.assert_allclose(forward, expected, rtol=1e-10)
    np.testing.assert_allclose(on_the_fly.adjoint(y).as_array(), stored.adjoint(y).as_array(), rtol=1e-10)


@pytest.mark.parametrize("parameters", SETTINGS)
def test_adjoint(images, parameters):
    anatomy, x, y = images
    op = make_operator(anatomy, precompute_weights=False, **parameters)
    forward = op.direct(x).as_array()
    np.testing.assert_allclose((forward * y.as_array()).sum(), (x.as_array() * op.adjoint(y).as_array()).sum(),
                               rtol=1e-10)


def test_ties_keep_exactly_k_neighbours():
    # a two-valued anatomy makes almost every voxel's k-th distance a tie
    anatomy = make_image(np.indices((6, 6, 6)).sum(0) % 2 * 1.0)
    k = 10
    op = make_operator(anatomy, precompute_weights=False, num_neighbours=3, mask_k=k, normalize_kernel=False,
                       normalize_features=False, sigma_anat=1e6)
    counts = op.direct(anatomy.geometry.allocate(1.0)).as_array()
    np.testing.assert_allclose(counts, k)


def test_parameter_change_rebuilds_thresholds(images):
    anatomy, x, _ = images
    op = make_operator(anatomy, precompute_weights=False, num_neighbours=3, mask_k=5)
    op.direct(x)
    op.set_parameters(dict(mask_k=20))
    expected = make_operator(anatomy, num_neighbours=3, mask_k=20).direct(x).as_array()
    np.testing.assert_allclose(op.direct(x).as_array(), expected, rtol=1e-10)

