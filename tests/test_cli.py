import json
import sys

from ml_quant.cli import main


def write_config(tmp_path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(
        """data_kind: synthetic
periods: 100
assets: 4
horizon: 3
top_n: 2
models: [ridge]
costs:
  commission_bps: 3
  stamp_duty_bps: 5
  slippage_bps: 5
""",
        encoding="utf-8",
    )
    return str(path)


def test_validate_and_run_commands(monkeypatch, tmp_path, capsys) -> None:
    config = write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ml-quant", "validate", "--config", config])
    main()
    assert json.loads(capsys.readouterr().out)["rows"] == 400

    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        ["ml-quant", "run", "--config", config, "--output", str(output)],
    )
    main()
    assert json.loads(capsys.readouterr().out)["selected_model"] == "ridge"


def test_sensitivity_command(monkeypatch, tmp_path, capsys) -> None:
    config = write_config(tmp_path)
    output = tmp_path / "sensitivity"
    monkeypatch.setattr(
        sys,
        "argv",
        ["ml-quant", "sensitivity", "--config", config, "--output", str(output)],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert len(result) == 9
    assert (output / "sensitivity.csv").exists()
