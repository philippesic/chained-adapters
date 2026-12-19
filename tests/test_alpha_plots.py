from __future__ import annotations

from pathlib import Path

from tools.make_alpha_plots import build_full_comparison_svg, build_phase1_screen_svg


def _fake_screen() -> dict[str, object]:
    names = [
        "base",
        "prompted",
        "prose_1e4",
        "prose_3e4",
        "prose_8e4",
        "prose_15e4",
        "prose_1e4__as_always",
        "prose_3e4__as_always",
        "prose_8e4__as_always",
        "prose_15e4__as_always",
        "answer_1e4",
        "answer_3e4",
        "answer_8e4",
        "always_1e4",
        "always_3e4",
        "always_8e4",
        "plain_1e4",
        "plain_3e4",
        "plain_8e4",
    ]
    return {
        n: {
            "mixed_code_32": {"prose_adherence": 0.5, "joint_pass": 0.75},
            "math500_32": {"pass": 0.72},
            "persona_32": {"prose_adherence": 0.4},
        }
        for n in names
    }


def test_alpha_plots_render_valid_svg(tmp_path: Path) -> None:
    screen_svg = tmp_path / "screen.svg"
    build_phase1_screen_svg(_fake_screen(), screen_svg)
    text = screen_svg.read_text(encoding="utf-8")
    assert text.startswith("<svg") and "</svg>" in text

    full_svg = tmp_path / "full.svg"
    entry = {
        "mixed_code_160": {"joint_pass": 0.8, "prose_adherence": 0.9},
        "humanevalplus": {"pass": 0.85},
        "math500_125": {"pass": 0.78},
        "ifeval_32": {"pass": 0.75},
    }
    build_full_comparison_svg(
        {"base": entry, "prose_8e4": entry},
        {"think_3e4": entry, "compose__think_3e4": entry},
        full_svg,
    )
    full_text = full_svg.read_text(encoding="utf-8")
    assert full_text.startswith("<svg") and "Compose (T+W)" in full_text
