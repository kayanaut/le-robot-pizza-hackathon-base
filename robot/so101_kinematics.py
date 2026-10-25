"""SO-101 forward/inverse kinematics from the URDF, numpy only (runs in the LeRobot venv as is).

Joint angles are LeRobot 0.6.1 degrees (`use_degrees=True`): 0 deg = centre of each joint's
calibrated range, which is the zero of `so101_new_calib.urdf` (the URDF LeRobot's own
kinematics uses). Positions are in metres in the URDF `base_link` frame unless noted.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path(__file__).with_name("so101_new_calib.urdf")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TIP = "gripper_frame_link"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class SO101:
    def __init__(self, urdf: Path = URDF, tip: str = TIP):
        root = ET.parse(urdf).getroot()
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            a = j.find("axis")
            lim = j.find("limit")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
                T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            joints[j.find("child").get("link")] = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "T": T, "axis": np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None,
                "limit": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None}
        chain, link = [], tip
        while link in joints:                      # walk from the tip back to base_link
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]
        self.limits_deg = {j["name"]: np.degrees(j["limit"]) for j in self.chain
                           if j["type"] == "revolute"}

    def frames(self, q_deg) -> list[np.ndarray]:
        """4x4 frame after each joint of the chain (the last one is the tip)."""
        q = dict(zip(ARM_JOINTS, np.radians(np.asarray(q_deg, float))))
        T = np.eye(4)
        out = []
        for j in self.chain:
            T = T @ j["T"]
            if j["type"] == "revolute":
                R = np.eye(4)
                R[:3, :3] = _axis_angle(j["axis"], q[j["name"]])
                T = T @ R
            out.append(T.copy())
        return out

    def fk(self, q_deg) -> tuple[np.ndarray, list[np.ndarray]]:
        """q_deg: 5 arm joint angles (ARM_JOINTS order). Returns tip pose 4x4 and joint origins."""
        fr = self.frames(q_deg)
        return fr[-1], [np.zeros(3)] + [f[:3, 3].copy() for f in fr]

    def tip(self, q_deg) -> np.ndarray:
        return self.frames(q_deg)[-1][:3, 3]

    def approach(self, q_deg) -> np.ndarray:
        """Unit vector along the wrist-roll axis toward the fingertips (where the gripper points).

        The fingers extend along -z of gripper_link (the frame after wrist_roll); the URDF tip
        sits 8 mm off that axis, so the wrist-to-tip vector would be tilted by ~5 degrees.
        """
        return -self.frames(q_deg)[-2][:3, 2]

    def ik(self, target, q0, approach=(0.0, 0.0, -1.0), w_approach=0.05, iters=200, tol=5e-4):
        """Damped least squares for the tip position plus a pointing direction.

        Solves pan, lift, elbow and wrist_flex; wrist_roll stays at q0's value (it only turns
        the fingers about the approach axis). Respects the URDF joint limits. Returns
        (q_deg, position error m, approach error deg).
        """
        q = np.asarray(q0, float).copy()
        target = np.asarray(target, float)
        a_star = np.asarray(approach, float) / np.linalg.norm(approach)
        lo = np.array([self.limits_deg[n][0] for n in ARM_JOINTS[:4]])
        hi = np.array([self.limits_deg[n][1] for n in ARM_JOINTS[:4]])

        def resid(qq):
            return np.r_[self.tip(qq) - target, w_approach * (self.approach(qq) - a_star)]

        lam = 1e-3
        for _ in range(iters):
            r = resid(q)
            if np.linalg.norm(r[:3]) < tol and np.linalg.norm(r[3:]) / w_approach < 0.02:
                break
            J = np.zeros((6, 4))
            for k in range(4):
                dq = np.zeros(5)
                dq[k] = 0.05
                J[:, k] = (resid(q + dq) - r) / 0.05
            step = np.linalg.solve(J.T @ J + lam * np.eye(4), -J.T @ r)
            q_new = q.copy()
            q_new[:4] = np.clip(q[:4] + np.clip(step, -10, 10), lo, hi)
            if np.linalg.norm(resid(q_new)) < np.linalg.norm(r):
                q, lam = q_new, max(lam / 3, 1e-6)
            else:
                lam *= 5
        pos_err = float(np.linalg.norm(self.tip(q) - target))
        ang_err = float(np.degrees(np.arccos(np.clip(self.approach(q) @ a_star, -1, 1))))
        return q, pos_err, ang_err
