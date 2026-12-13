"""RGB observations in, candidate poses out. External model runtimes are isolated."""
from __future__ import annotations

import numpy as np

from .perception.cloud import build_clouds, select_masks
from .perception.scale import refine_scale
from .perception.surface import refine_if_needed
from .workers import infer


def estimate(views):
    """Infer optical Z only from calibrated RGB. Never import a depth observation."""
    images, K, poses = (np.stack([v[k] for v in views.values()])
                        for k in ("rgb", "K", "world_to_optical"))
    output = infer("depth", images=images, K=K, world_to_optical=poses)
    depth, info = refine_scale(images, K, poses, output["depth_m"])
    depth, info = refine_if_needed(images, K, poses, depth, info)
    if depth.shape != images.shape[:3]:
        raise ValueError("Predicted depth and RGB grids differ")
    return dict(zip(views, depth)), info


def generate(target, background):
    return infer("grasp", target=target, background=background)


class Snapshot:
    """All detections, depths and poses expire together on the next robot observation."""

    def __init__(self, views, frame, models, robot=None):
        self.robot = robot
        self.views = views
        self.frame = frame
        self.models = models
        self.depths = None
        self.scale = None
        self.detections = {}
        self.objects = {}
        self._object_ids = {}
        self.measurement = self.candidates = None
        self.masks = {}
        self.target = self.background = None

    def _segment(self, name, query):
        key = (name, query)
        if key not in self.detections:
            self.detections[key] = self.models.segment(self.views[name]["rgb"], query)
        return self.detections[key]

    def find(self, name, query):
        if not isinstance(query, str) or not 0 < len(query.strip()) <= 128:
            raise ValueError("Expected a short visual query")
        objects = []
        for index, det in enumerate(self._segment(name, query)):
            v, u = np.nonzero(det["mask"])
            if not len(v):
                continue
            # A cached detection is the same instance. Repeated queries in
            # one observation must not inflate the list of selectable IDs.
            ref = (name, query, index)
            if ref not in self._object_ids:
                key = self._object_ids[ref] = f"o{self.frame}_{len(self.objects)}"
                self.objects[key] = (name, query, det["mask"])
            key = self._object_ids[ref]
            objects.append(dict(object_id=key, score=round(float(det["score"]), 4),
                                box_xyxy=list(map(int, [u.min(), v.min(), u.max(), v.max()]))))
        return dict(camera=name, count=len(objects), objects=objects)

    def _depths(self):
        if self.depths is None:
            depths, self.scale = estimate(self.views)
            if self.robot is not None:
                from .motion.self_mask import robot_masks
                planner, state = self.robot
                exclude = robot_masks(planner, state, self.views, depths, depth_grid=504)
                depths = {k: np.where(exclude[k], np.nan, d) for k, d in depths.items()}
            self.depths = depths
        return self.depths

    def clouds(self, masks):
        return build_clouds(self.views, self._depths(), masks)

    def measure(self, object_id):
        if object_id not in self.objects:
            raise ValueError("Unknown or stale object_id")
        self.measurement = self.candidates = None
        name, query, mask = self.objects[object_id]
        others = {v: [d["mask"] for d in self._segment(v, query)]
                  for v in self.views if v != name}
        self.masks = select_masks(self.views, self._depths(), name, mask, others)
        self.target, self.background, stats = self.clouds(self.masks)
        if not len(self.target):
            raise ValueError("No valid depth inside the selected mask")
        self.measurement = object_id
        return dict(object_id=object_id, matched_views=list(self.masks),
                    surface_median_xyz_m=np.median(self.target, axis=0).astype(float).round(5).tolist(),
                    target_points=stats["target_points"], background_points=stats["background_points"],
                    scale_check=self.scale["reason"])

    def propose(self, object_id, background):
        self.candidates = None
        if not self.measurement or self.measurement != object_id:
            raise ValueError("Need a current measurement for this object_id")
        result = generate(self.target, background)
        count = len(result["confidence"])
        if not count:
            raise ValueError("No finite grasp hypotheses")
        self.candidates = result
        return dict(object_id=object_id, count=count,
                    observed_obstacle_overlap_count=int(np.sum(result["occupied_voxels"] > 0)),
                    best=[dict(candidate_id=i, confidence=round(float(result["confidence"][i]), 4),
                               risk=round(float(result["risk"][i]), 4),
                               link6_xyz_m=result["grasp_world"][i, :3, 3].round(5).tolist())
                          for i in range(min(count, 6))])
