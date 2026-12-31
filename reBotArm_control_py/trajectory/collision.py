"""B601 path checks using the official URDF collision meshes, Pinocchio and Coal."""
from functools import lru_cache
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin

from ..kinematics import _resolve_urdf, load_robot_model

# A mesh check is discrete. Check every edge, including all spline/detour
# interiors, with no more than this angular distance between samples.
RESOLUTION = np.deg2rad(.5)


def _edge_samples(a, b):
    count = max(1, int(np.ceil(np.linalg.norm(b - a) / RESOLUTION)))
    return (a, b) if count == 1 else np.linspace(a, b, count + 1)


def _swept_surface(obj, model):
    """Convex envelope of one moving finger part over its full slide range."""
    joint_id = obj.parentJoint
    joint = model.joints[joint_id]
    if not joint.shortname().startswith("JointModelP"):
        raise ValueError("Expected two prismatic finger joints")
    axis = obj.placement.rotation.T @ np.asarray(joint.createData().S[:3]).reshape(3)
    points = obj.geometry.vertices()
    ends = [points + axis * limits[joint.idx_q]
            for limits in (model.lowerPositionLimit, model.upperPositionLimit)]
    cloud = coal.BVHModelOBBRSS()
    cloud.beginModel(0, 2 * len(points))
    cloud.addVertices(np.vstack(ends))
    cloud.endModel()
    cloud.buildConvexHull(True, "Qt")
    hull = cloud.convex
    # Use a triangle BVH for mesh-mesh broadphase, like the other URDF surfaces.
    if hull is None or hull.num_polygons < 4:
        raise ValueError(f"Degenerate swept mesh: {obj.name}")
    faces = np.array([[hull.polygons(i)[k] for k in range(3)] for i in range(hull.num_polygons)],
                     dtype=np.int64)
    surface = coal.BVHModelOBBRSS()
    surface.beginModel(len(faces), hull.num_points)
    surface.addVertices(hull.points())
    surface.addTriangles(faces)
    surface.endModel()
    surface.computeLocalAABB()
    return surface


@lru_cache(maxsize=2)
def _geometry(path, modified_ns):
    """Cache read-only meshes, never per-query placements or collision results."""
    model = load_robot_model(path)
    if model.nq != 8 or model.nv != 8:
        raise ValueError("Expected a B601 model with two finger slides")
    geometry = pin.buildGeomFromUrdf(
        model, path, pin.GeometryType.COLLISION, package_dirs=_resolve_urdf(path)[1])
    objects = geometry.geometryObjects
    if {o.parentJoint for o in objects} != set(range(9)):
        raise ValueError("Incomplete collision geometry for B601 links or fingers")
    for obj in objects:
        if obj.parentJoint > 6:
            obj.geometry = _swept_surface(obj, model)
    # The entire reach of either arm lies inside this slab's horizontal footprint.
    floor = geometry.addGeometryObject(pin.GeometryObject(
        "ground", 0, pin.SE3(np.eye(3), np.array([0., 0., -1.])), coal.Box(4., 4., 2.)))
    for i in range(floor):
        a = objects[i].parentJoint
        if a:
            geometry.addCollisionPair(pin.CollisionPair(i, floor))
        for j in range(i):
            b = objects[j].parentJoint
            # Internal gripper contacts, rigid parts and adjacent mounting
            # surfaces are intentional. Check fingers against the wrist too.
            if abs(min(a, 6) - min(b, 6)) > 1 or (min(a, b) == 5 and max(a, b) > 6):
                geometry.addCollisionPair(pin.CollisionPair(i, j))
    return model, geometry


class CollisionChecker:
    """One scratch buffer per caller. Construct outside the servo thread."""
    def __init__(self, urdf_path, *, clearance=0., checkpoint=None):
        self.checkpoint = checkpoint
        path = Path(_resolve_urdf(urdf_path)[0]).resolve(strict=True)
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("Clearance must be nonnegative")
        self.model, self.geometry = _geometry(str(path), path.stat().st_mtime_ns)
        self.low = self.model.lowerPositionLimit[:6].copy()
        self.high = self.model.upperPositionLimit[:6].copy()
        self._q = np.zeros(8)
        self._data = self.model.createData()
        self._geom_data = pin.GeometryData(self.geometry)
        for request in self._geom_data.collisionRequests:
            request.security_margin = clearance

    def contact(self, q):
        """Return a colliding pair, including ground. For monitoring, also accept out-of-range q."""
        if self.checkpoint is not None:
            self.checkpoint()
        if np.shape(q) != (6,):
            raise ValueError("Expected six arm coordinates")
        self._q[:6] = q
        if not np.isfinite(self._q).all():
            raise ValueError("Non-finite collision query")
        if pin.computeCollisions(self.model, self._data, self.geometry, self._geom_data, self._q, True):
            index = next(i for i, result in enumerate(self._geom_data.collisionResults) if result.isCollision())
            pair = self.geometry.collisionPairs[index]
            objects = self.geometry.geometryObjects
            return objects[pair.first].name, objects[pair.second].name
        return None

    def validate(self, q):
        if (np.shape(q) != (6,) or not np.isfinite(q).all() or np.any(q < self.low - 1e-12)
                or np.any(q > self.high + 1e-12)):
            raise ValueError("Joint limit or invalid six-axis target")
        pair = self.contact(q)
        if pair:
            raise ValueError(f"Collision or insufficient clearance: {pair[0]} / {pair[1]}")

    def edge_clear(self, a, b):
        return all(self.contact(q) is None for q in _edge_samples(a, b))

    def step_contact(self, measured, previous, target):
        """Return the first colliding pair, probing a pose once per outgoing step."""
        seen = set()
        for start in (measured, previous):
            for q in _edge_samples(start, target):
                key = q.tobytes()
                if key in seen:
                    continue
                if (pair := self.contact(q)) is not None:
                    return pair
                seen.add(key)
        return None

    def route(self, start, goal, *, attempts=120):
        """Try direct motion, then a bounded bidirectional joint-space RRT-Connect search."""
        self.validate(start)
        self.validate(goal)
        if self.edge_clear(start, goal):
            return [start, goal]
        trees = [[(start, -1)], [(goal, -1)]]
        rng = np.random.default_rng(601)

        def extend(tree, target):
            index = int(np.argmin(np.linalg.norm(np.array([q for q, _ in tree]) - target, axis=1)))
            q = tree[index][0]
            delta = target - q
            length = np.linalg.norm(delta)
            next_q = target if length <= .32 else q + (.32 / length) * delta
            if not self.edge_clear(q, next_q):
                return None
            tree.append((next_q, index))
            return next_q

        def trace(tree):
            path, i = [], len(tree) - 1
            while i >= 0:
                q, i = tree[i]
                path.append(q)
            return path

        for attempt in range(attempts):
            goal_sample = (self.low + self.high) * .5 if attempt == 0 else rng.uniform(self.low, self.high)
            left, right = trees[attempt % 2], trees[1 - attempt % 2]
            meet = extend(left, goal_sample)
            if meet is None:
                continue
            while True:
                other = extend(right, meet)
                if other is None:
                    break
                if other is meet:
                    path = trace(trees[0])[::-1] + trace(trees[1])[1:]
                    # Shortcut only edges with a fresh full-resolution check.
                    out, i = [start], 0
                    while i < len(path) - 1:
                        j = len(path) - 1
                        while j > i and not self.edge_clear(path[i], path[j]):
                            j -= 1
                        if j == i:
                            raise ValueError("Failed collision recheck")
                        out.append(path[j])
                        i = j
                    return out
        raise ValueError("No collision-free path within the search budget")
