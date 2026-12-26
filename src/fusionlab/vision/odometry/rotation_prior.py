"""PnP when another sensor already says how the camera turned.

Plain PnP finds rotation and translation together. When landmarks are few or
their depths are poor, a sideways step and a small turn look almost the same in
the image, so PnP can report a wrong turn that still fits the points. A gyro
measures the turn directly, which settles the question:

1. Predict the rotation: the previous frame's, turned by the measured amount.
2. With the rotation fixed, find the translation by RANSAC. This is linear and
   needs only two landmarks per sample.
3. Refine both on the inliers, adding a cost for leaving the predicted
   rotation. The images can still correct slow gyro drift.

Poses are world-to-camera, X_camera = R X_world + t, and rays are normalized
image coordinates, as in `pnp.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import radians, sqrt
from typing import TYPE_CHECKING, Protocol

from fusionlab.vision.odometry.pnp import (
    MIN_REFINEMENT_CORRESPONDENCES,
    PNP_INLIER_THRESHOLD_PX,
    PnpCandidate,
    positive_depth_support,
)

if TYPE_CHECKING:
    from fusionlab._typing import Array

# How far the refined rotation may drift from the predicted one: one standard
# deviation, growing with the square root of time (a random walk). Chosen on
# the Stray development walks (docs/3_experiment_results.md); it is a tuning
# weight, not a measured gyro specification.
ROTATION_SIGMA_DEG_PER_SQRT_S = 0.1
# Translation RANSAC: number of two-landmark samples.
TRANSLATION_SAMPLES = 100
# Refinement: Gauss–Newton steps, and the pixel error above which an
# observation's pull stops growing (Huber loss).
REFINEMENT_STEPS = 8
HUBER_PX = 1.0
# Tiny diagonal terms that keep degenerate linear systems solvable.
DAMPING = 1e-9


class RotationSource(Protocol):
    """Something that measured how the camera turned, e.g. a gyro."""

    def rotation(self, start_ns: int, end_ns: int) -> Array | None:
        """3×3 rotation from camera axes at `start_ns` to those at `end_ns`,
        or None when it is not known."""
        ...


@dataclass(frozen=True)
class RotationPrior:
    """The predicted world-to-camera rotation of a frame and its uncertainty."""

    rotation: Array  # 3×3
    sigma_rad: float


def predict_rotation(
    source: RotationSource, pose: Array, pose_time_ns: int, time_ns: int
) -> RotationPrior | None:
    """The prior for a frame at `time_ns` that follows the 3×4 `pose`, or None
    when the source does not cover the interval."""
    turn = source.rotation(pose_time_ns, time_ns)
    if turn is None:
        return None
    elapsed_s = (time_ns - pose_time_ns) / 1e9
    sigma = radians(ROTATION_SIGMA_DEG_PER_SQRT_S) * sqrt(elapsed_s)
    return RotationPrior(turn @ pose[:, :3], sigma)


def solve_pnp_with_rotation_prior(
    objects: Array, rays: Array, focal: float, prior: RotationPrior
) -> PnpCandidate:
    """The pose that fits the landmarks while staying close to the prior.

    The candidate is already refined and its inliers are recounted at the
    final pose; the caller applies the usual support gates.
    """
    import cv2

    rotation = prior.rotation
    translation, inliers = _translation_ransac(objects @ rotation.T, rays, focal)
    # The second pass refines on the support the first one recovered.
    for _ in range(2):
        if len(inliers) < MIN_REFINEMENT_CORRESPONDENCES:
            break
        rotation, translation = _refine(
            objects[inliers], rays[inliers], rotation, translation, focal, prior
        )
        inliers = positive_depth_support(
            objects,
            rays,
            cv2.Rodrigues(rotation)[0],
            translation.reshape(3, 1),
            focal,
        ).ravel()
    return PnpCandidate(
        objects,
        rays,
        cv2.Rodrigues(rotation)[0],
        translation.reshape(3, 1),
        inliers.reshape(-1, 1),
        refined=True,
    )


def _translation_ransac(
    rotated: Array, rays: Array, focal: float
) -> tuple[Array, Array]:
    """Translation supported by most landmarks, for a known rotation.

    `rotated` are the landmarks R X. A ray (x, y) then gives two equations that
    are linear in t: t_x - x t_z = x Z - X and t_y - y t_z = y Z - Y. Returns
    (translation, inlier indices).
    """
    import numpy as np

    count = len(rotated)
    coefficients = np.zeros((count, 2, 3))
    coefficients[:, 0, 0] = coefficients[:, 1, 1] = 1.0
    coefficients[:, :, 2] = -rays
    constants = rays * rotated[:, 2:3] - rotated[:, :2]
    # A fixed seed per call keeps runs reproducible.
    samples = np.random.default_rng(0).integers(0, count, (TRANSLATION_SAMPLES, 2))
    a = coefficients[samples].reshape(TRANSLATION_SAMPLES, 4, 3)
    b = constants[samples].reshape(TRANSLATION_SAMPLES, 4, 1)
    normal = a.transpose(0, 2, 1) @ a + DAMPING * np.eye(3)
    translations = np.linalg.solve(normal, a.transpose(0, 2, 1) @ b)[..., 0]
    camera = rotated[None] + translations[:, None]
    depth = camera[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.linalg.norm(camera[..., :2] / depth[..., None] - rays, axis=2)
    supported = (errors * focal <= PNP_INLIER_THRESHOLD_PX) & (depth > 0)
    best = int(supported.sum(axis=1).argmax())
    return translations[best], np.flatnonzero(supported[best])


def _refine(
    objects: Array,
    rays: Array,
    rotation: Array,
    translation: Array,
    focal: float,
    prior: RotationPrior,
) -> tuple[Array, Array]:
    """Gauss–Newton on Huber-weighted pixel errors plus the rotation prior.

    A step (w, v) updates R to exp(w) R and t to t + v. The prior adds
    |log(R R_prior^T)|^2 / sigma^2 to the squared pixel errors.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    prior_weight = 1.0 / prior.sigma_rad**2
    for _ in range(REFINEMENT_STEPS):
        rotated = objects @ rotation.T
        errors, jacobian = _pixel_errors(rotated, translation, rays, focal)
        weights = 1.0 / np.maximum(1.0, np.linalg.norm(errors, axis=1) / HUBER_PX)
        hessian = np.einsum("n,nki,nkj->ij", weights, jacobian, jacobian)
        gradient = np.einsum("n,nki,nk->i", weights, jacobian, errors)
        deviation = Rotation.from_matrix(rotation @ prior.rotation.T).as_rotvec()
        hessian[:3, :3] += prior_weight * np.eye(3)
        gradient[:3] += prior_weight * deviation
        step = -np.linalg.solve(hessian + DAMPING * np.eye(6), gradient)
        rotation = Rotation.from_rotvec(step[:3]).as_matrix() @ rotation
        translation = translation + step[3:]
    return rotation, translation


def _pixel_errors(
    rotated: Array, translation: Array, rays: Array, focal: float
) -> tuple[Array, Array]:
    """Reprojection errors (N, 2) in approximate pixels at R X + t, and their
    (N, 2, 6) derivatives with respect to the step (w, v) of `_refine`."""
    import numpy as np

    camera = rotated + translation
    depth = camera[:, 2]
    errors = (camera[:, :2] / depth[:, None] - rays) * focal
    # Derivative of the projection with respect to the camera-frame point.
    projection = np.zeros((len(camera), 2, 3))
    projection[:, 0, 0] = projection[:, 1, 1] = focal / depth
    projection[:, :, 2] = -focal * camera[:, :2] / depth[:, None] ** 2
    # d(exp(w) R X)/dw = -[R X]_x: column j is e_j x (R X).
    turning = np.cross(np.eye(3)[None], rotated[:, None]).transpose(0, 2, 1)
    return errors, np.concatenate((projection @ turning, projection), axis=2)
