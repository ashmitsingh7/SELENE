from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dynamics.lander_model import LanderConfig
from simulation.simulation_runner import SimulationResult


BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRID = (55, 55, 55)
TEAL = (81, 199, 209)
AMBER = (233, 182, 107)
GRAY = (150, 150, 150)


def save_demo_gif(
    result: SimulationResult,
    config: LanderConfig,
    controller: str,
    output_path: str | Path,
    frames: int = 72,
    plant_model: str = "apollo-polar",
) -> Path:
    """Render a compact animated flight replay for README and presentations."""
    if frames < 2:
        raise ValueError("A demo GIF needs at least two frames.")
    indices = np.unique(
        np.linspace(0, len(result.time) - 1, min(frames, len(result.time)), dtype=int)
    )
    font = ImageFont.load_default()
    images = [
        _draw_frame(
            result, config, controller, plant_model, int(index), font
        )
        for index in indices
    ]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        destination,
        save_all=True,
        append_images=images[1:],
        duration=90,
        loop=0,
        optimize=True,
    )
    return destination


def _draw_frame(
    result: SimulationResult,
    config: LanderConfig,
    controller: str,
    plant_model: str,
    index: int,
    font: ImageFont.ImageFont,
) -> Image.Image:
    image = Image.new("RGB", (960, 540), BLACK)
    draw = ImageDraw.Draw(image)
    states = result.states
    time = result.time
    draw.text((24, 18), f"SELENE / {controller.upper()} DESCENT", fill=WHITE, font=font)
    draw.text(
        (24, 42),
        f"T+{time[index]:.1f}s  |  ALT {states[index, 1]:.1f}m  |  "
        f"VZ {states[index, 3]:.2f}m/s",
        fill=TEAL,
        font=font,
    )
    draw.text(
        (680, 18),
        f"{config.profile_name.upper()} / {plant_model.upper()}",
        fill=GRAY,
        font=font,
    )

    scene = (24, 82, 472, 506)
    _draw_axes(draw, scene, font, "FLIGHT PATH", "x (m)", "h (m)")
    x_values = states[:, 0]
    altitude_values = states[:, 1]
    x_min = min(config.target_x, float(x_values.min())) - 20.0
    x_max = max(config.target_x, float(x_values.max())) + 20.0
    altitude_max = max(1.0, float(altitude_values.max()))

    def scene_point(x: float, h: float) -> tuple[float, float]:
        left, top, right, bottom = scene
        px = left + 42 + (x - x_min) / max(x_max - x_min, 1.0) * (right - left - 58)
        py = bottom - 30 - h / altitude_max * (bottom - top - 62)
        return px, py

    _draw_grid(draw, scene, 5, font)
    ground_left = scene_point(x_min, 0.0)
    ground_right = scene_point(x_max, 0.0)
    draw.line((ground_left, ground_right), fill=GRAY, width=2)
    target = scene_point(config.target_x, 0.0)
    draw.line((target[0], target[1] - 10, target[0], target[1] + 3), fill=AMBER, width=2)
    path = [scene_point(states[i, 0], states[i, 1]) for i in range(index + 1)]
    if len(path) > 1:
        draw.line(path, fill=TEAL, width=2)
    lander = path[-1]
    _draw_lander(draw, lander, float(states[index, 4]))

    chart_left = (510, 82, 936, 214)
    chart_middle = (510, 230, 936, 362)
    chart_bottom = (510, 378, 936, 510)
    _draw_chart(
        draw,
        chart_left,
        font,
        "ALTITUDE",
        time,
        [("h (m)", states[:, 1], TEAL)],
        index,
    )
    _draw_chart(
        draw,
        chart_middle,
        font,
        "VELOCITY",
        time,
        [
            ("vertical", states[:, 3], TEAL),
            ("horizontal", states[:, 2], AMBER),
        ],
        index,
    )
    _draw_chart(
        draw,
        chart_bottom,
        font,
        "THRUST",
        time,
        [
            ("command", result.thrust_command, AMBER),
            ("applied", result.thrust, WHITE),
        ],
        index,
    )
    if result.landed and index == len(result.time) - 1:
        draw.text((760, 516), "SURFACE CONTACT", fill=AMBER, font=font)
    return image


def _draw_axes(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    font: ImageFont.ImageFont,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    left, top, right, bottom = bounds
    draw.rectangle(bounds, outline=GRID)
    draw.text((left + 10, top + 8), title, fill=WHITE, font=font)
    draw.text((left + 10, bottom - 18), x_label, fill=GRAY, font=font)
    draw.text((left + 8, top + 27), y_label, fill=GRAY, font=font)


def _draw_grid(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    divisions: int,
    font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = bounds
    for tick in range(1, divisions):
        y = top + (bottom - top) * tick / divisions
        draw.line((left + 40, y, right - 12, y), fill=GRID, width=1)
    draw.text((left + 8, bottom - 30), "TARGET", fill=AMBER, font=font)


def _draw_lander(
    draw: ImageDraw.ImageDraw, center: tuple[float, float], attitude: float
) -> None:
    x, y = center
    vertices = []
    for dx, dy in ((0, -12), (8, 9), (-8, 9)):
        rx = dx * np.cos(attitude) - dy * np.sin(attitude)
        ry = dx * np.sin(attitude) + dy * np.cos(attitude)
        vertices.append((x + rx, y + ry))
    draw.polygon(vertices, fill=WHITE)
    draw.line((x - 6, y + 7, x - 13, y + 15), fill=AMBER, width=2)
    draw.line((x + 6, y + 7, x + 13, y + 15), fill=AMBER, width=2)


def _draw_chart(
    draw: ImageDraw.ImageDraw,
    bounds: tuple[int, int, int, int],
    font: ImageFont.ImageFont,
    title: str,
    times: np.ndarray,
    series: list[tuple[str, np.ndarray, tuple[int, int, int]]],
    index: int,
) -> None:
    left, top, right, bottom = bounds
    draw.rectangle(bounds, outline=GRID)
    draw.text((left + 10, top + 7), title, fill=WHITE, font=font)
    plot = (left + 48, top + 24, right - 12, bottom - 22)
    _draw_grid(draw, plot, 3, font)
    values = np.concatenate([data for _, data, _ in series])
    value_min = min(float(values.min()), 0.0)
    value_max = max(float(values.max()), 1e-6)
    if value_min == value_max:
        value_max = value_min + 1.0
    time_max = max(float(times[-1]), 1e-6)
    for series_index, (label, data, color) in enumerate(series):
        points = []
        for sample in range(index + 1):
            x = plot[0] + times[sample] / time_max * (plot[2] - plot[0])
            y = plot[3] - (data[sample] - value_min) / (value_max - value_min) * (
                plot[3] - plot[1]
            )
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        draw.text(
            (plot[0] + 5, top + 7 + 12 * (series_index + 1)),
            label,
            fill=color,
            font=font,
        )
