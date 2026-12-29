import json
import re

from dynamics.lander_model import LanderConfig
from simulation.simulation_runner import SimulationRunner
from visualisation.dashboard import save_dashboard


def test_dashboard_embeds_full_run_and_plotly_replay(tmp_path):
    config = LanderConfig()
    result = SimulationRunner(config=config, duration=0.1).run()
    destination = save_dashboard(result, config, "pid", tmp_path / "flight.html")
    html = destination.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="flight-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None
    data = json.loads(match.group(1))
    assert data["controller"] == "pid"
    assert len(data["time"]) == len(result.time)
    assert len(data["estimates"]) == len(result.estimated_states)
    assert len(data["thrust_command"]) == len(result.thrust_command)
    assert "plotly.js-dist-min@4.4.0" in html
    assert "altitude-chart" in html
    assert 'id="altitude-truth"' in html
    assert "estimates.map" in html
    assert "--bg: #000" in html
    assert "--text: #fff" in html
    assert "SF Pro Display" in html and "BlinkMacSystemFont" in html
    assert 'id="thrust-chart"' in html and 'id="torque-chart"' in html
    assert "#42d6d0" not in html
