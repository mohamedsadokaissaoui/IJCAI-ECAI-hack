"""Template geometry: which document group an image belongs to and where its fields are.

Every image of a group shares the template's pixel size, so the group is found from the
image size alone and one set of boxes (``annotations/type_fields.json``) covers the group.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

KINDS = ("face", "text")


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2

    def scaled(self, sx: float, sy: float, dx: float = 0.0, dy: float = 0.0) -> "Field":
        x1, y1, x2, y2 = self.box
        return Field(self.name, self.kind, (x1 * sx + dx, y1 * sy + dy, x2 * sx + dx, y2 * sy + dy))

    @property
    def kind_id(self) -> int:
        return KINDS.index(self.kind)


class TemplateBank:
    """Loads ``type_fields.json`` and matches images to groups by their pixel size."""

    def __init__(self, path: str | Path | None = None, groups: dict | None = None, tol: float = 0.01):
        if groups is None:
            groups = json.loads(Path(path).read_text())["groups"] if path else {}
        self.tol = tol
        self.groups: dict[str, dict] = {}
        for name, g in groups.items():
            fields = [Field(f["name"], f["kind"], tuple(map(float, f["box"]))) for f in g["fields"]]
            for f in fields:
                if f.kind not in KINDS:
                    raise ValueError(f"{name}/{f.name}: unknown kind {f.kind!r}")
                x1, y1, x2, y2 = f.box
                w, h = g["size"]
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                    raise ValueError(f"{name}/{f.name}: box {f.box} outside template {w}x{h}")
            self.groups[name] = {"size": tuple(g["size"]), "fields": fields}
        self.names = sorted(self.groups)

    def __len__(self) -> int:
        return len(self.groups)

    def match(self, width: int, height: int) -> str | None:
        """Group whose template size matches (within ``tol``), else None (unknown type)."""
        best, best_err = None, None
        for name, g in self.groups.items():
            tw, th = g["size"]
            err = max(abs(width - tw) / tw, abs(height - th) / th)
            if err <= self.tol and (best_err is None or err < best_err):
                best, best_err = name, err
        return best

    def index(self, group: str | None) -> int:
        """Stable integer id; unknown groups get -1."""
        return self.names.index(group) if group in self.groups else -1

    def fields(self, group: str | None, width: int, height: int) -> list[Field]:
        """Fields of ``group`` scaled to an image of size ``width`` x ``height``."""
        if group not in self.groups:
            return []
        tw, th = self.groups[group]["size"]
        return [f.scaled(width / tw, height / th) for f in self.groups[group]["fields"]]

    def fields_for_image(self, width: int, height: int) -> tuple[str | None, list[Field]]:
        group = self.match(width, height)
        return group, self.fields(group, width, height)
