"""REXROV's thrusters must push where they are mounted, at the speed of the original model."""

import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

THRUSTERS = range(1, 9)
ROTOR_CONSTANT = 0.00031  # N/(rad/s)^2, from rexrov_actuators.xacro of the UUV Simulator


@pytest.fixture(scope="module")
def parsed_rexrov():
    model = Path(__file__).parents[1] / "description" / "rexrov" / "model.sdf"
    result = subprocess.run(
        ["gz", "sdf", "-p", str(model)], capture_output=True, text=True, timeout=30, check=True
    )
    return ET.fromstring(result.stdout).find("model")


def link_pose(model, thruster):
    return [float(v) for v in model.findtext(f"link[@name='thruster{thruster}']/pose").split()]


def force_and_torque(model, thruster):
    """Force and torque on the vehicle for a thrust of 1 N along the joint's x axis."""
    # Roll turns the link around its x axis, so it does not change the direction of the thrust.
    x, y, z, _, pitch, yaw = link_pose(model, thruster)
    fx = math.cos(pitch) * math.cos(yaw)
    fy = math.cos(pitch) * math.sin(yaw)
    fz = -math.sin(pitch)
    return [fx, fy, fz, y * fz - z * fy, z * fx - x * fz, x * fy - y * fx]


@pytest.mark.parametrize("thruster", THRUSTERS)
def test_mounting_pose_is_applied_once(parsed_rexrov, thruster):
    # A joint pose is relative to the child link, which already has the mounting pose.
    joint = parsed_rexrov.find(f"joint[@name='thruster{thruster}_joint']")
    pose = joint.findtext("pose", default="0 0 0 0 0 0")
    assert [float(v) for v in pose.split()] == [0] * 6
    assert [float(v) for v in joint.findtext("axis/xyz").split()] == [1, 0, 0]


def test_propeller_diameter_gives_the_original_rotor_constant(parsed_rexrov):
    plugins = parsed_rexrov.findall("plugin[@name='gz::sim::systems::Thruster']")
    assert len(plugins) == len(THRUSTERS)
    for plugin in plugins:
        # Gazebo: thrust = density * coefficient * diameter^4 * speed^2
        density = float(plugin.findtext("fluid_density"))
        coefficient = float(plugin.findtext("thrust_coefficient"))
        diameter = float(plugin.findtext("propeller_diameter"))
        assert density * coefficient * diameter**4 == pytest.approx(ROTOR_CONSTANT, rel=1e-2)


def test_equal_vertical_thrust_only_lifts(parsed_rexrov):
    columns = [force_and_torque(parsed_rexrov, thruster) for thruster in range(1, 5)]
    fx, fy, fz, *torque = (sum(column) for column in zip(*columns))
    assert fz == pytest.approx(3.855, abs=1e-3)
    assert [fx, fy, *torque] == pytest.approx([0] * 5, abs=1e-3)
