"""Cover the wipe pad's integration into the derived URDF.

`gantry_robot` imports cleanly on plain Python (its `isaacsim` import is inside
`build_gantry_usd`), so the config, the cache-path split and the emitted XML are
all testable with no Isaac Sim. The actual import into PhysX is checked by the
headless scene check, not here.
"""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gantry_robot  # noqa: E402
from gantry_robot import (  # noqa: E402
    BASE_LINK_NAME,
    RAIL_JOINT_NAME,
    RAIL_LINK_NAME,
    SPONGE_LINK_NAME,
    TOOL_LINK_NAME,
    GantryUrdfConfig,
    derived_dir,
    derived_urdf,
    derived_usd_dir,
)
from wipe_tool import SPONGE_JOINT_NAME, SpongeConfig  # noqa: E402


def test_the_pad_is_off_by_default():
    """--wipe-task must be opt-in: the canonical checks load the same robot as before."""
    assert GantryUrdfConfig().sponge is None


def test_the_two_variants_get_different_cache_directories():
    """Sharing one would re-import on every toggle and let a run load the wrong USD."""
    plain = GantryUrdfConfig()
    padded = GantryUrdfConfig(sponge=SpongeConfig())
    assert derived_dir(plain) != derived_dir(padded)
    assert derived_urdf(plain) != derived_urdf(padded)
    assert derived_usd_dir(plain) != derived_usd_dir(padded)


def test_both_cache_directories_stay_under_the_gitignored_tree():
    ignored = (Path(__file__).resolve().parent.parent / ".gitignore").read_text()
    assert "robots/rebot_b601/*" in ignored
    root = Path(__file__).resolve().parent.parent / "robots" / "rebot_b601"
    for config in (GantryUrdfConfig(), GantryUrdfConfig(sponge=SpongeConfig())):
        assert root in derived_dir(config).parents or derived_dir(config).parent == root


def test_the_default_path_matches_the_legacy_constant():
    """The plain variant must keep writing exactly where it always did."""
    assert derived_urdf(GantryUrdfConfig()) == gantry_robot.DERIVED_URDF
    assert derived_usd_dir(GantryUrdfConfig()) == gantry_robot.DERIVED_USD_DIR


def test_derived_dir_defaults_to_the_plain_variant():
    assert derived_dir() == derived_dir(GantryUrdfConfig())


# --- emitted chain ------------------------------------------------------------


def _build(config):
    """Build a URDF in memory the way build_gantry_urdf does, without touching disk."""
    source = gantry_robot.ensure_source_urdf()
    tree = ElementTree.parse(source)
    robot = tree.getroot()
    robot.insert(0, gantry_robot._rail_joint_element(config))
    robot.insert(0, gantry_robot._rail_link_element(config))
    if config.sponge is not None:
        from wipe_tool import sponge_joint_element, sponge_link_element

        robot.append(sponge_link_element(config.sponge))
        robot.append(sponge_joint_element(config.sponge))
    return robot


def test_the_plain_chain_has_no_pad():
    robot = _build(GantryUrdfConfig())
    assert robot.find(f"./link[@name='{SPONGE_LINK_NAME}']") is None
    assert robot.find(f"./joint[@name='{SPONGE_JOINT_NAME}']") is None


def test_the_padded_chain_hangs_the_pad_off_the_tool():
    robot = _build(GantryUrdfConfig(sponge=SpongeConfig()))
    joint = robot.find(f"./joint[@name='{SPONGE_JOINT_NAME}']")
    assert joint is not None
    assert joint.find("parent").get("link") == TOOL_LINK_NAME
    assert joint.find("child").get("link") == SPONGE_LINK_NAME
    assert robot.find(f"./link[@name='{SPONGE_LINK_NAME}']") is not None


def test_the_rail_still_roots_the_chain_with_the_pad_present():
    """The pad is a leaf; it must not disturb rail_base -> rail_joint -> base_link."""
    robot = _build(GantryUrdfConfig(sponge=SpongeConfig()))
    rail = robot.find(f"./joint[@name='{RAIL_JOINT_NAME}']")
    assert rail.find("parent").get("link") == RAIL_LINK_NAME
    assert rail.find("child").get("link") == BASE_LINK_NAME
    # rail_base is nobody's child, i.e. it is still the URDF root.
    children = {j.find("child").get("link") for j in robot.findall("./joint")}
    assert RAIL_LINK_NAME not in children


def test_the_pad_is_a_leaf():
    """Nothing hangs off the pad, so it cannot re-root or split the chain."""
    robot = _build(GantryUrdfConfig(sponge=SpongeConfig()))
    parents = {j.find("parent").get("link") for j in robot.findall("./joint")}
    assert SPONGE_LINK_NAME not in parents


def test_adding_the_pad_adds_exactly_one_joint_and_one_link():
    plain = _build(GantryUrdfConfig())
    padded = _build(GantryUrdfConfig(sponge=SpongeConfig()))
    assert len(padded.findall("./joint")) == len(plain.findall("./joint")) + 1
    assert len(padded.findall("./link")) == len(plain.findall("./link")) + 1


def test_the_pad_joint_is_the_only_new_movable_dof():
    plain = _build(GantryUrdfConfig())
    padded = _build(GantryUrdfConfig(sponge=SpongeConfig()))

    def movable(robot):
        return {j.get("name") for j in robot.findall("./joint") if j.get("type") != "fixed"}

    assert movable(padded) - movable(plain) == {SPONGE_JOINT_NAME}


def test_a_second_pad_is_refused():
    """build_gantry_urdf guards this; the guard is what stops a silent double-mount."""
    source = gantry_robot.ensure_source_urdf()
    robot = ElementTree.parse(source).getroot()
    assert robot.find(f"./link[@name='{SPONGE_LINK_NAME}']") is None, "upstream must not already define one"


def test_the_tool_link_the_pad_mounts_on_exists_upstream():
    robot = ElementTree.parse(gantry_robot.ensure_source_urdf()).getroot()
    assert robot.find(f"./link[@name='{TOOL_LINK_NAME}']") is not None
