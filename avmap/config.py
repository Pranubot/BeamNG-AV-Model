"""Paths and defaults shared by every script. Environment variables override."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BNG_HOME = os.environ.get("BNG_HOME", r"D:\BeamNG Stuff\BeamNG.tech.v0.40.6.0")
LEVEL = os.environ.get("BNG_LEVEL", "west_coast_usa")

# Licence plate on the ego car. Unset -> each script's own default (PRANU, POLICY).
PLATE = os.environ.get("BNG_PLATE") or None

# Zones from city.sites.json that make up the operating area.
AREA_ZONES = ("Downtown Belasco",)

OUTPUT_DIR = REPO_ROOT / "outputs"
ROUTES_DIR = REPO_ROOT / "routes"
