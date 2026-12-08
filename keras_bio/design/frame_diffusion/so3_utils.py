"""SO(3) and SE(3) Lie group utilities, IGSO(3) sampling, and backbone frame conversions.

Pure `keras.ops` + NumPy implementation supporting TensorFlow, PyTorch, and JAX
for SE(3) protein backbone diffusion (FrameDiff / RFdiffusion style).
"""

from typing import Optional, Tuple

from keras import ops
import numpy as np

from keras_bio.structure.esmfold.geometry import Rigid, Rotation

# Ideal Engh & Huber backbone coordinates in the local CA-centered frame (Angstroms):
# N lies in the xy-plane, CA at origin, C along +x axis.
IDEAL_N_POS = np.array([-0.525, 1.363, 0.0], dtype=np.float32)
IDEAL_CA_POS = np.array([0.0, 0.0, 0.0], dtype=np.float32)
IDEAL_C_POS = np.array([1.526, 0.0, 0.0], dtype=np.float32)
IDEAL_O_POS = np.array([2.153, -1.062, 0.0], dtype=np.float32)
IDEAL_BACKBONE_LOCAL = np.stack(
    [IDEAL_N_POS, IDEAL_CA_POS, IDEAL_C_POS, IDEAL_O_POS], axis=0
)  # [4, 3]


def hat(v):
    """Maps 3D axis-angle vectors `[..., 3]` to skew-symmetric `so(3)` matrices `[..., 3, 3]`."""
    vx = v[..., 0]
    vy = v[..., 1]
    vz = v[..., 2]
    z = ops.zeros_like(vx)
    row0 = ops.stack([z, -vz, vy], axis=-1)
    row1 = ops.stack([vz, z, -vx], axis=-1)
    row2 = ops.stack([-vy, vx, z], axis=-1)
    return ops.stack([row0, row1, row2], axis=-2)


def vee(mat):
    """Maps skew-symmetric `so(3)` matrices `[..., 3, 3]` to 3D vectors `[..., 3]`."""
    return ops.stack(
        [
            mat[..., 2, 1] - mat[..., 1, 2],
            mat[..., 0, 2] - mat[..., 2, 0],
            mat[..., 1, 0] - mat[..., 0, 1],
        ],
        axis=-1,
    ) * 0.5


def exp_so3(rot_vec, eps: float = 1e-6):
    """Rodrigues exponential map from axis-angle `[..., 3]` to rotation matrix `[..., 3, 3]`."""
    theta_sq = ops.sum(ops.square(rot_vec), axis=-1, keepdims=True)
    theta = ops.sqrt(theta_sq + eps * eps)
    small = theta < 1e-3

    # Taylor expansions for small angles: sin(t)/t ~ 1 - t^2/6, (1-cos(t))/t^2 ~ 0.5 - t^2/24
    c1 = ops.where(small, 1.0 - theta_sq / 6.0, ops.sin(theta) / theta)
    c2 = ops.where(small, 0.5 - theta_sq / 24.0, (1.0 - ops.cos(theta)) / (theta_sq + eps * eps))

    K = hat(rot_vec)
    K2 = ops.matmul(K, K)
    eye = ops.eye(3, dtype=rot_vec.dtype)
    return eye + ops.expand_dims(c1, axis=-1) * K + ops.expand_dims(c2, axis=-1) * K2


def log_so3(rot_mat, eps: float = 1e-6):
    """Logarithm map from rotation matrix `[..., 3, 3]` to axis-angle vector `[..., 3]`."""
    trace = rot_mat[..., 0, 0] + rot_mat[..., 1, 1] + rot_mat[..., 2, 2]
    cos_theta = ops.clip(0.5 * (trace - 1.0), -1.0 + eps, 1.0 - eps)
    theta = ops.arccos(cos_theta)  # [...]
    sin_theta = ops.sin(theta)

    small = theta < 1e-3
    # theta / (2 * sin(theta)) ~ 0.5 + theta^2 / 12
    scale = ops.where(
        small,
        0.5 + ops.square(theta) / 12.0,
        theta / (2.0 * sin_theta + eps),
    )
    skew_vec = ops.stack(
        [
            rot_mat[..., 2, 1] - rot_mat[..., 1, 2],
            rot_mat[..., 0, 2] - rot_mat[..., 2, 0],
            rot_mat[..., 1, 0] - rot_mat[..., 0, 1],
        ],
        axis=-1,
    )
    return ops.expand_dims(scale, axis=-1) * skew_vec


def geodesic_distance_so3(rot_a, rot_b, eps: float = 1e-6):
    """Computes geodesic angle in `[0, pi]` between rotation matrices `[..., 3, 3]`."""
    rel = ops.matmul(ops.swapaxes(rot_a, -1, -2), rot_b)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = ops.clip(0.5 * (trace - 1.0), -1.0 + eps, 1.0 - eps)
    return ops.arccos(cos_theta)


def backbone_to_rigids(backbone_coords, eps: float = 1e-8) -> Rigid:
    """Constructs SE(3) `Rigid` frames from `[..., 4, 3]` (`[N, CA, C, O]`) backbone coordinates.

    Uses Gram-Schmidt orthogonalization centered at `CA` with `+x` along `C - CA`
    and `N - CA` in the `xy`-plane (matching AlphaFold2 / FrameDiff convention).
    """
    n_pos = backbone_coords[..., 0, :]
    ca_pos = backbone_coords[..., 1, :]
    c_pos = backbone_coords[..., 2, :]

    e1 = c_pos - ca_pos
    e1 = e1 / ops.sqrt(ops.sum(ops.square(e1), axis=-1, keepdims=True) + eps)

    u2 = n_pos - ca_pos
    proj = ops.sum(u2 * e1, axis=-1, keepdims=True) * e1
    e2 = u2 - proj
    e2 = e2 / ops.sqrt(ops.sum(ops.square(e2), axis=-1, keepdims=True) + eps)

    e3 = ops.cross(e1, e2)
    rot_mats = ops.stack([e1, e2, e3], axis=-1)  # columns are [e1, e2, e3]
    return Rigid(Rotation(rot_mats=rot_mats), ca_pos)


def rigids_to_backbone(rigids: Rigid):
    """Reconstructs `[..., 4, 3]` (`[N, CA, C, O]`) coordinates from SE(3) `Rigid` frames."""
    rot_mats = rigids.get_rots().get_rot_mats()  # [..., 3, 3]
    trans = rigids.get_trans()  # [..., 3]
    local = ops.convert_to_tensor(IDEAL_BACKBONE_LOCAL, dtype=trans.dtype)  # [4, 3]
    # Rotate ideal local coordinates: [..., 3, 3] @ [4, 3]^T -> [..., 4, 3]
    rotated = ops.einsum("...ij,kj->...ki", rot_mats, local)
    return rotated + ops.expand_dims(trans, axis=-2)


def _igso3_angle_cdf(sigma: float, num_omega: int = 1000, max_l: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Computes CDF of rotation angle omega in [0, pi] for IGSO(3)(sigma)."""
    omegas = np.linspace(1e-4, np.pi, num_omega, dtype=np.float64)
    # Series density: f(w) = sum_{l=0}^{L} (2l+1) exp(-l(l+1) sigma^2) sin((l+0.5)w)/sin(w/2)
    l_vals = np.arange(max_l, dtype=np.float64)[:, None]  # [L, 1]
    w_row = omegas[None, :]  # [1, M]
    weights = (2.0 * l_vals + 1.0) * np.exp(-l_vals * (l_vals + 1.0) * (sigma ** 2))
    sin_ratio = np.sin((l_vals + 0.5) * w_row) / np.sin(0.5 * w_row)
    density = np.sum(weights * sin_ratio, axis=0)
    # Haar measure factor (1 - cos(w)) / pi
    pdf = np.maximum(density * (1.0 - np.cos(omegas)) / np.pi, 0.0)
    cdf = np.cumsum(pdf)
    cdf = cdf / max(cdf[-1], 1e-12)
    return omegas, cdf


def sample_igso3_rotvec(
    shape: Tuple[int, ...],
    sigma: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Samples isotropic Gaussian axis-angle vectors on SO(3) with std `sigma`."""
    if rng is None:
        rng = np.random.default_rng()
    if sigma <= 1e-6:
        return np.zeros(shape + (3,), dtype=np.float32)

    if sigma < 0.1:
        # Small-angle Gaussian approximation on tangent space so(3)
        return (rng.standard_normal(shape + (3,)) * sigma).astype(np.float32)

    omegas, cdf = _igso3_angle_cdf(float(sigma))
    u = rng.uniform(0.0, 1.0, size=shape)
    angles = np.interp(u, cdf, omegas)

    axes = rng.standard_normal(shape + (3,))
    axes = axes / np.maximum(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-8)
    return (axes * angles[..., None]).astype(np.float32)


class SE3NoiseSchedule:
    """Continuous-time SE(3) diffusion noise schedule for translations and rotations.

    - Translations (`R^3`): Variance-preserving (VP) linear beta schedule.
    - Rotations (`SO(3)`): Logarithmic interpolation from `min_sigma` to `max_sigma`.
    """

    def __init__(
        self,
        min_beta: float = 0.1,
        max_beta: float = 20.0,
        min_sigma_rot: float = 0.01,
        max_sigma_rot: float = 1.5,
        coord_scale: float = 10.0,
    ):
        self.min_beta = float(min_beta)
        self.max_beta = float(max_beta)
        self.min_sigma_rot = float(min_sigma_rot)
        self.max_sigma_rot = float(max_sigma_rot)
        self.coord_scale = float(coord_scale)

    def trans_alpha_bar(self, t):
        """Returns VP-SDE cumulative signal retention `exp(-int_0^t beta(s) ds)`."""
        t = ops.cast(t, "float32")
        integral = self.min_beta * t + 0.5 * (self.max_beta - self.min_beta) * ops.square(t)
        return ops.exp(-integral)

    def trans_sigma(self, t):
        """Returns translation noise std `sqrt(1 - alpha_bar(t))`."""
        return ops.sqrt(ops.maximum(1.0 - self.trans_alpha_bar(t), 1e-6))

    def rot_sigma(self, t):
        """Returns SO(3) IGSO(3) noise scale sigma(t) in `[min_sigma_rot, max_sigma_rot]`."""
        t = ops.cast(t, "float32")
        log_min = float(np.log(self.min_sigma_rot))
        log_max = float(np.log(self.max_sigma_rot))
        return ops.exp(log_min + t * (log_max - log_min))


__all__ = [
    "IDEAL_BACKBONE_LOCAL",
    "hat",
    "vee",
    "exp_so3",
    "log_so3",
    "geodesic_distance_so3",
    "backbone_to_rigids",
    "rigids_to_backbone",
    "sample_igso3_rotvec",
    "SE3NoiseSchedule",
]
