"""Command-line tests: each command must use the inputs it accepts."""

import pandas as pd
import pytest
import torch
from click.testing import CliRunner

from tabula_rasa.cli import main


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"price": [10.0, 20.0, 30.0, 40.0], "size": [1, 2, 3, 4]}).to_csv(
        path, index=False
    )
    return path


def run(*args):
    return CliRunner().invoke(main.cli, [str(a) for a in args])


class TestQuery:
    def test_answers_an_aggregate(self, csv_path):
        result = run("query", csv_path, "--column", "price", "--aggregation", "mean")

        assert result.exit_code == 0, result.output
        assert result.output.strip() == "25.0"

    def test_counts_rows_matching_a_filter(self, csv_path):
        result = run("query", csv_path, "--type", "filter", "--condition", "price > 15")

        assert result.exit_code == 0, result.output
        assert result.output.strip() == "3"

    def test_answers_a_conditional_aggregate(self, csv_path):
        result = run(
            "query",
            csv_path,
            "--type",
            "conditional",
            "--column",
            "price",
            "--aggregation",
            "mean",
            "--condition",
            "size >= 3",
        )

        assert result.exit_code == 0, result.output
        assert result.output.strip() == "35.0"

    def test_missing_fields_are_a_usage_error(self, csv_path):
        result = run("query", csv_path, "--column", "price")

        assert result.exit_code == 2
        assert "--aggregation" in result.output


class TestInference:
    def test_uses_the_sketch_of_the_given_csv(self, csv_path, tmp_path, monkeypatch):
        seen = {}

        class FakeModel:
            def __init__(self, **kwargs):
                pass

            def load_state_dict(self, state):
                pass

            def eval(self):
                pass

            def __call__(self, question, sketch):
                seen["sketch"] = sketch
                return {"answer": torch.tensor(1.5), "confidence": torch.tensor(0.5)}

        checkpoint = {
            "model_state_dict": {},
            "sketch": {"n_rows": 999, "columns": {}},
            "config": {"model_name": "t5-small"},
        }
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"")
        monkeypatch.setattr(main.torch, "load", lambda *a, **k: checkpoint)
        monkeypatch.setattr(main, "ProductionTableQA", FakeModel)

        result = run("inference", model_path, csv_path, "What is the mean price?")

        assert result.exit_code == 0, result.output
        assert seen["sketch"]["n_rows"] == 4
        assert set(seen["sketch"]["columns"]) == {"price", "size"}
        assert "Answer: 1.50" in result.output
