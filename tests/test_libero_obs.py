"""EXP-001: the observation transforms copied from allenai/molmoact2@6070080 (see src/knr/libero_env.py)."""
import numpy as np
import pytest
import torch

from knr.libero_env import policy_image, policy_state, quat2axisangle


def test_quat2axisangle_identity_and_pi():
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0],            # identity -> zeros (masked)
                      [1.0, 0.0, 0.0, 0.0],            # pi about x
                      [0.0, 0.0, 1.0, 0.0]])           # pi about z
    out = quat2axisangle(q)
    assert out.dtype == torch.float32
    np.testing.assert_allclose(out.numpy(), [[0, 0, 0], [np.pi, 0, 0], [0, 0, np.pi]], atol=1e-6)


def test_quat2axisangle_matches_rotation():
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(0)
    q = rng.normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rv = quat2axisangle(torch.from_numpy(q)).double().numpy()
    a = R.from_rotvec(rv).as_matrix()
    b = R.from_quat(q).as_matrix()            # scipy quats are xyzw, like robosuite
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_policy_state_order_and_dtype():
    raw = {"robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
           "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
           "robot0_gripper_qpos": np.array([0.04, -0.04])}
    s = policy_state(raw)
    assert s.dtype == np.float32 and s.shape == (8,)
    np.testing.assert_allclose(s, [0.1, 0.2, 0.3, 0, 0, 0, 0.04, -0.04], atol=1e-7)


def test_policy_image_flip_and_upstream_rounding():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
    out = policy_image(img)
    assert out.dtype == np.uint8 and out.shape == img.shape
    ref = img[::-1, ::-1]
    # upstream chain: float32 /255 then *255 and truncation -> equal or one below
    diff = ref.astype(int) - out.astype(int)
    assert set(np.unique(diff)) <= {0, 1}
    # exact replica of the chain in numpy float32
    f = (img.astype(np.float32) / np.float32(255))[::-1, ::-1]
    np.testing.assert_array_equal(out, np.clip(f * 255.0, 0, 255).astype(np.uint8))
