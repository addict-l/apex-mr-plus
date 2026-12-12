"""Check the installed physical workcell before solving the motion tasks."""
from itertools import combinations
import math

import pytest
import tomli

from dualarm_motion_tpg.audit import CASES, fixture_assets


def read_toml(path):
    with path.open("rb") as stream:
        return tomli.load(stream)


def test_parts_and_stock_layout():
    root = fixture_assets() / "panda_workcell"
    catalog = read_toml(root / "panda_blocks_catalog.toml")["type"]
    for name, part in catalog.items():
        length, width, height = part["size"]
        assert width == 0.045 and part["grasp_axis"] == "y"
        if name == "beam_type":
            assert (length, height, part["mass"]) == (0.220, 0.030, 0.18)
        elif name in {"temporary_type1", "temporary_type2"}:
            assert (length, height) == (0.060, 0.020)
        else:
            assert (length, height) == (0.060, 0.040)
            assert 0.08 <= part["mass"] <= 0.15
    for label in CASES:
        task = read_toml(root / f"{label}.toml")
        assert task["slot_z_reference"] == "bottom"
        assert task["pregrasp_width_m"] == 0.072
        assert task["blocks_catalog"] == "panda_blocks_catalog.toml"
        sites = {item["id"]: item for item in task["location"]}
        boxes = []
        for item in task["block"]:
            site = sites[item["at"]]
            assert site["pos"][2] == 0.0 and site["support_surfaces"] == ["worktable"]
            boxes.append((site["pos"][:2], catalog[item["type"]]["size"][:2]))
        for (a, sa), (b, sb) in combinations(boxes, 2):
            assert math.dist(a, b) >= 0.14 - 1e-12
            assert any(abs(a[i]-b[i]) > (sa[i]+sb[i])/2 for i in (0, 1))


def test_stack_faces_and_cantilever_balance():
    root = fixture_assets() / "panda_workcell"
    catalog = read_toml(root / "panda_blocks_catalog.toml")["type"]
    for label in ("tower", "cantilever"):
        slots = {s["id"]: s for s in read_toml(root / f"{label}.toml")["slot"]}
        for slot in slots.values():
            for support in slot["support_surfaces"]:
                if support == "worktable":
                    assert slot["pos"][2] == 0.
                    continue
                lower = slots[support]
                sizes = [catalog[s["type"]]["size"] for s in (slot, lower)]
                assert slot["pos"][2] == pytest.approx(lower["pos"][2]+sizes[1][2], abs=1e-14)
                assert all(abs(slot["pos"][i]-lower["pos"][i]) < (sizes[0][i]+sizes[1][i])/2
                           for i in (0, 1))
        if label == "cantilever":
            beam, weight, pillar = (next(s for s in slots.values() if s["type"] == name)
                                    for name in ("beam_type", "counterweight_type", "pillar_type"))
            p_half = catalog["pillar_type"]["size"][0] / 2
            # Before anchoring, the beam needs an additional support. With the
            # counterweight installed its centre of mass projects onto the pillar.
            assert abs(beam["pos"][0]-pillar["pos"][0]) > p_half
            bm, wm = (catalog[s["type"]]["mass"] for s in (beam, weight))
            for axis in (0, 1):
                com = (bm*beam["pos"][axis]+wm*weight["pos"][axis]) / (bm+wm)
                assert abs(com-pillar["pos"][axis]) < catalog["pillar_type"]["size"][axis]/2
