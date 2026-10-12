"""Paths and defaults shared by every script. Environment variables override."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BNG_HOME = os.environ.get("BNG_HOME", r"C:\Users\yadav\OneDrive\Pictures\Documents\BeamNG.tech.v0.38.3.0")
LEVEL = os.environ.get("BNG_LEVEL", "west_coast_usa")

# Zones from city.sites.json that make up the operating area.
AREA_ZONES = ("Downtown Belasco",)

OUTPUT_DIR = REPO_ROOT / "outputs"
ROUTES_DIR = REPO_ROOT / "routes"
