import json
import re

from PIL import Image

from dynamics.lander_model import LanderConfig
from dynamics.mission_profiles import make_mission_profile
from simulation.simulation_runner import SimulationRunner
from visualisation.dashboard import save_dashboard
from visualisation.video_demo import save_demo_gif


def test_dashboard_embeds_full_run_and_plotly_replay(tmp_path):
    config = LanderConfig()
    result = SimulationRunner(config=config, duration=0.1).run()
    comparison = [
        {
            "controller": "pid",
            "safe": True,
            "landing_error_m": 0.2,
            "touchdown_vertical_speed_mps": 1.0,
            "touchdown_horizontal_speed_mps": 0.5,
            "fuel_used_kg": 50.0,
        }
    ]
    destination = save_dashboard(
        result, config, "pid", tmp_path / "flight.html", comparison
    )
    html = destination.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="flight-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    data = json.loads(match.group(1))
    assert data["controller"] == "pid"
    assert data["plant_model"] == "apollo-polar"
    assert data["vehicle_profile"] == "SELENE"
    assert data["landing_site"] is None
    assert len(data["time"]) == len(result.time)
    assert len(data["estimates"]) == len(result.estimated_states)
    assert len(data["estimator_time"]) == len(result.estimator_time)
    assert len(data["estimator_nis"]) == len(result.estimator_nis)
    assert len(data["estimator_nees"]) == len(result.estimator_nees)
    assert len(data["thrust_command"]) == len(result.thrust_command)
    assert data["comparison"] == comparison
    assert "plotly.js-dist-min@4.4.0" in html
    assert "altitude-chart" in html
    assert 'id="altitude-truth"' in html
    assert "estimates.map" in html
    assert "--bg: #000" in html
    assert "--text: #fff" in html
    assert "SF Pro Display" in html and "BlinkMacSystemFont" in html
    assert 'id="thrust-chart"' in html and 'id="torque-chart"' in html
    assert "NOMINAL CONTROLLER COMPARISON" in html
    assert "flight.plant_model.toUpperCase()" in html
    assert "flight.vehicle_profile" in html
    assert "EKF consistency mean" in html
    assert "renderComparison" in html
    assert "#51c7d1" in html and "#e9b66b" in html
    assert "#42d6d0" not in html


def test_demo_gif_contains_multiple_flight_frames(tmp_path):
    config = LanderConfig()
    result = SimulationRunner(config=config, duration=0.1).run()
    destination = save_demo_gif(
        result, config, "pid", tmp_path / "pid-demo.gif", frames=4
    )
    with Image.open(destination) as animation:
        assert animation.format == "GIF"
        assert animation.n_frames == 4
        assert animation.size == (960, 540)


def test_dashboard_includes_chandrayaan3_mission_metadata(tmp_path):
    config = make_mission_profile("chandrayaan3")
    result = SimulationRunner(config=config, duration=0.1).run()

    destination = save_dashboard(result, config, "pid", tmp_path / "chandrayaan.html")
    html = destination.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="flight-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )

    assert match is not None
    data = json.loads(match.group(1))
    assert data["vehicle_profile"] == "Chandrayaan-3"
    assert data["landing_site"] == {
        "latitude_deg": -69.367621,
        "longitude_deg": 32.348126,
    }
    assert data["touchdown_limits"] == {
        "vertical_speed_mps": 2.0,
        "horizontal_speed_mps": 0.5,
    }
