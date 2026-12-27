"""Offline access to a BeamNG level archive: drivable roads, named zones, minimap.

Reads straight from ``content/levels/<level>.zip`` so the road network can be
inspected and routes planned without launching the simulator. Everything is in
BeamNG world coordinates (right-handed, Z up, meters).

Road geometry here is the authored DecalRoad node list, i.e. the control points
of the road spline, not the sampled road surface. It is accurate enough for
picking an area and planning a route; for evaluation, prefer the edges returned
live by ``bng.scenario.get_road_network()``.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as cfg


def _loads_lenient(raw: bytes) -> dict:
    # BeamNG JSON allows // comments, trailing commas and leaving out the comma
    # at the end of a line (italy's map.json).
    text = raw.decode("utf-8", errors="ignore")
    text = re.sub(r"^\s*//[^\n]*", "", text, flags=re.MULTILINE)
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    text = re.sub(r'([}\]"\w])([ \t\r]*\n\s*)(?=["{\[])', r"\1,\2", text)
    return json.loads(text)


@dataclass
class Road:
    # One AI-drivable DecalRoad. `nodes` is Nx4: x, y, z, width.
    pid: str
    group: str
    nodes: np.ndarray
    drivability: float
    one_way: bool = False
    flip_direction: bool = False
    looped: bool = False
    lanes_left: int | None = None
    lanes_right: int | None = None
    speed_limit: float | None = None
    material: str = ""

    @property
    def xy(self) -> np.ndarray:
        return self.nodes[:, :2]

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.nodes[:, :3], axis=0), axis=1).sum())


@dataclass
class Zone:
    # Named polygon from <level>/city.sites.json (e.g. "Downtown Belasco").
    name: str
    vertices: np.ndarray  # Nx3 world points; polygon in XY
    extras: dict = field(default_factory=dict)

    def contains(self, xy: np.ndarray) -> np.ndarray:
        return points_in_polygon(np.atleast_2d(xy), self.vertices[:, :2])


@dataclass
class MinimapTile:
    image: Image.Image
    # World-space extent: left, right, bottom, top (matplotlib imshow order).
    extent: tuple[float, float, float, float]


def points_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    # Even-odd ray casting, vectorized over points.
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    px, py = poly[:, 0], poly[:, 1]
    for i in range(len(poly)):
        x0, y0, x1, y1 = px[i - 1], py[i - 1], px[i], py[i]
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < x_at)
    return inside


class LevelArchive:
    def __init__(self, level: str = cfg.LEVEL, home: str | Path = cfg.BNG_HOME):
        self.level = level
        self.path = Path(home) / "content" / "levels" / f"{level}.zip"
        if not self.path.exists():
            raise FileNotFoundError(f"level archive not found: {self.path}")
        self._zip = zipfile.ZipFile(self.path)
        self._prefix = f"levels/{level}/"

    def read(self, rel: str) -> bytes:
        return self._zip.read(self._prefix + rel)

    @cached_property
    def info(self) -> dict:
        return _loads_lenient(self.read("info.json"))

    def _scene_objects(self, cls: str):
        # Yields (group, object) for every scene-tree object of class `cls`.
        tag = f'"{cls}"'
        for name in self._zip.namelist():
            if not (name.startswith(self._prefix) and name.endswith("items.level.json")):
                continue
            group = name[len(self._prefix):].removeprefix("main/MissionGroup/").rsplit("/", 1)[0]
            for line in self._zip.read(name).decode("utf-8", errors="ignore").splitlines():
                if tag in line:
                    obj = json.loads(line)
                    if obj.get("class") == cls:
                        yield group, obj

    @cached_property
    def waypoints(self) -> dict[str, tuple[np.ndarray, float]]:
        # BeamNGWaypoint name -> (position, radius).
        return {
            obj["name"]: (np.asarray(obj["position"], dtype=np.float64), float(obj.get("scale", [4.0])[0]))
            for _, obj in self._scene_objects("BeamNGWaypoint")
            if "name" in obj and "position" in obj
        }

    @cached_property
    def roads(self) -> list[Road]:
        # The AI navgraph is built from two sources, both returned here:
        # every DecalRoad with drivability > 0 (decorative decals such as lane
        # lines leave it at the -1 default), and the hand-placed waypoint chains
        # in map.json, which carry many junctions and ramps in the city.
        return self._decal_roads() + self._map_segments()

    def _map_segments(self) -> list[Road]:
        try:
            segments = _loads_lenient(self.read("map.json")).get("segments", {})
        except KeyError:
            return []
        roads = []
        for seg_name, seg in segments.items():
            pts = [self.waypoints[n] for n in seg.get("nodes", []) if n in self.waypoints]
            if len(pts) < 2 or seg.get("drivability", 1) <= 0:
                continue
            nodes = np.asarray([[*p, 2.0 * r] for p, r in pts], dtype=np.float64)
            roads.append(
                Road(
                    pid=f"map:{seg_name}",
                    group="map.json",
                    nodes=nodes,
                    drivability=float(seg.get("drivability", 1)),
                    one_way=bool(seg.get("oneWay", False)),
                    flip_direction=bool(seg.get("flipDirection", False)),
                    lanes_left=seg.get("lanesLeft"),
                )
            )
        return roads

    def _decal_roads(self) -> list[Road]:
        roads: list[Road] = []
        for group, obj in self._scene_objects("DecalRoad"):
            if obj.get("drivability", -1) <= 0:
                continue
            nodes = np.asarray(obj.get("nodes", []), dtype=np.float64)
            if nodes.ndim != 2 or len(nodes) < 2:
                continue
            roads.append(
                Road(
                    pid=obj.get("persistentId") or obj.get("name", ""),
                    group=group,
                    nodes=nodes[:, :4],
                    drivability=float(obj["drivability"]),
                    one_way=bool(obj.get("oneWay", False)),
                    flip_direction=bool(obj.get("flipDirection", False)),
                    looped=bool(obj.get("looped", False)),
                    lanes_left=obj.get("lanesLeft"),
                    lanes_right=obj.get("lanesRight"),
                    speed_limit=obj.get("speedLimit"),
                    material=obj.get("material", ""),
                )
            )
        return roads

    @cached_property
    def zones(self) -> list[Zone]:
        sites = _loads_lenient(self.read("city.sites.json"))
        out = []
        for z in sites.get("zones", []):
            verts = np.asarray([v["pos"] if isinstance(v, dict) else v for v in z.get("vertices", [])],
                               dtype=np.float64)
            if len(verts) >= 3:
                extras = {k: v for k, v in z.items() if k not in ("vertices", "name")}
                out.append(Zone(z.get("name", ""), verts, extras))
        return out

    def zones_named(self, *names: str) -> list[Zone]:
        # Some builds name zones by display name ("Downtown Belasco"), others by
        # localization key ("levels.west_coast_usa.zones.downtown_belasco").
        def key(n: str) -> str:
            return n.rsplit(".", 1)[-1].strip().lower().replace(" ", "_")

        wanted = {key(n) for n in names}
        found = [z for z in self.zones if key(z.name) in wanted]
        missing = wanted - {key(z.name) for z in found}
        if missing:
            raise KeyError(f"no zone named {sorted(missing)} in {self.level}")
        return found

    def minimap(self) -> list[MinimapTile]:
        # info.json gives each tile's world size and top-left offset (x, y).
        tiles = []
        for entry in self.info.get("minimap", []):
            img = Image.open(io.BytesIO(self.read(entry["file"]))).convert("RGBA")
            (w, h), (x0, y_top) = entry["size"], entry["offset"]
            tiles.append(MinimapTile(img, (x0, x0 + w, y_top - h, y_top)))
        return tiles
