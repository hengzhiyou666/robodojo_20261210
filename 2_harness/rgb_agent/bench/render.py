"""Generate three independent, calibrated stills of a synthetic tabletop.

Run from the project root with python3 2_harness/rgb_agent/bench/render.py.
Only RGB and camera calibration leave the renderer. Lengths are in metres.
"""
from pathlib import Path

import numpy as np
from PIL import Image


WIDTH, HEIGHT = 640, 480
OUT = Path("6_runs/rgb_scene_test")
INTRINSICS = np.array([[610., 0., 319.5], [0., 610., 239.5], [0., 0., 1.]])
EYES = [(-.225, -.475, .49), (-.005, -.515, .545), (.215, -.47, .50)]
# Shape, centre, half-extents, yaw in degrees, pigment.
PROPS = [
    ("box", (.042, -.03, .033), (.033, .033, .033), 27, (225, 36, 31)),
    ("box", (-.147, .071, .028), (.044, .028, .028), -16, (41, 100, 215)),
    ("cylinder", (.179, .11, .046), (.036, .036, .046), 0, (36, 159, 114)),
    ("sphere", (-.111, -.13, .039), (.039, .039, .039), 0, (246, 173, 37)),
]


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def calibration(eye):
    """Return world-to-camera with x right, y down, z forward."""
    fwd = unit(np.array([0., 0., .025]) - eye)
    right = unit(np.cross(fwd, [0., 0., 1.]))
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(fwd, right), fwd])
    pose[:3, 3] = -pose[:3, :3] @ eye
    return pose


def hit(kind, origin, rays, half):
    """Intersect rays with a primitive in its own local coordinates."""
    if kind == "box":
        a, b = (-half - origin) / rays, (half - origin) / rays
        near = np.minimum(a, b)
        t = near.max(axis=-1)
        ok = t < np.maximum(a, b).min(axis=-1)
        normal = -np.sign(rays) * np.eye(3)[near.argmax(axis=-1)]
    else:
        n = 3 if kind == "sphere" else 2
        d, p = rays[..., :n], origin[:n]
        a = (d * d).sum(axis=-1)
        b = (d * p).sum(axis=-1)
        disc = b * b - a * (p @ p - half[0] ** 2)
        t = (-b - np.sqrt(np.maximum(0., disc))) / a
        ok = disc >= 0.
        normal = origin + rays * t[..., None]
        if kind == "cylinder":
            cap = (half[2] - origin[2]) / rays[..., 2]
            top = ((origin[:2] + cap[..., None] * d) ** 2).sum(axis=-1) <= half[0] ** 2
            ok = (ok & (np.abs(normal[..., 2]) <= half[2])) | top
            normal[..., 2] = 0.
            normal[top] = (0., 0., 1.)
            t = np.where(top, cap, t)
    return np.where(ok & (t > 0.), t, np.inf), unit(normal)


def tabletop(x, y):
    # Stationary multiscale knots and flecks give each view the same surface detail.
    rng = np.random.default_rng(239)
    grain = np.zeros_like(x)
    for sx, sy, strength in [(45, 160, 4), (150, 450, 7), (680, 800, 10), (1320, 1430, 8)]:
        a, b = x * sx, y * sy
        i, j = np.floor(a).astype(int), np.floor(b).astype(int)
        a, b = a - i, b - j
        noise = rng.normal(0., strength, (512, 512))
        for u, w in [(0, 1 - a), (1, a)]:
            for v, h in [(0, 1 - b), (1, b)]:
                grain += w * h * noise[(i + u) % 512, (j + v) % 512]
    grain += 2.5 * np.sin(y * 480. + 1.9 * np.sin(x * 19 + y * 20))
    return np.array([197., 177., 150.]) + grain[..., None]


def render(eye, pose):
    v, u = np.mgrid[:HEIGHT, :WIDTH]
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ (np.linalg.inv(INTRINSICS).T @ pose[:3, :3])
    depth = -eye[2] / rays[..., 2]
    xy = eye[:2] + rays[..., :2] * depth[..., None]
    rgb = tabletop(xy[..., 0], xy[..., 1])
    light = unit(np.array([-.52, -.38, .86]))
    for kind, centre, size, yaw, color in PROPS:
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        centre, size = np.asarray(centre), np.asarray(size)
        offset = xy - centre[:2]
        for fraction, strength, blur in [(0., .35, .84), (.9, .24, 1.05), (1.6, .12, 1.14)]:
            delta = offset + light[:2] * fraction * size[2] / light[2]
            q = (delta @ rotation[:2, :2]) / (size[:2] * blur)
            falloff = (q ** 4).sum(axis=-1) if kind == "box" else (q ** 2).sum(axis=-1)
            rgb *= (1. - strength * np.exp(-falloff))[..., None]
        # Trace only the rectangle surrounding the projected bounding sphere.
        dc = (centre - eye) @ pose[:3, :3].T
        uv = (INTRINSICS @ dc)[:2] / dc[2]
        radius = int(1.6 * INTRINSICS[0, 0] * np.linalg.norm(size) / dc[2]) + 2
        x, y = uv.astype(int)
        region = np.s_[max(0, y-radius):y+radius, max(0, x-radius):x+radius]
        local = rays[region]
        t, normal = hit(kind, (eye - centre) @ rotation, local @ rotation, size)
        visible = t < depth[region]
        depth[region][visible] = t[visible]
        n = normal[visible] @ rotation.T
        lambert = np.maximum(0., n @ light)
        halfway = unit(light - unit(local[visible]))
        specular = np.clip((n * halfway).sum(axis=-1), 0., 1.) ** 32
        tint = .60 + .42 * lambert + .055 * n[:, 2]
        rgb[region][visible] = tint[:, None] * color + 23. * specular[:, None]
    return np.clip(rgb + .5, 0, 255).astype(np.uint8)


def main():
    eyes = np.array(EYES)
    poses = np.stack([calibration(eye) for eye in eyes])
    images = np.stack([render(eye, pose) for eye, pose in zip(eyes, poses)])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "views.npz", images=images,
                        K=np.stack([INTRINSICS] * len(eyes)), world_to_optical=poses)
    Image.fromarray(np.concatenate(images, axis=1)).save(OUT / "contact.png")


if __name__ == "__main__":
    main()
