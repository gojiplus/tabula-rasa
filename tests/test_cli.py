"""Command-line tests: each command must use the inputs it accepts."""

import math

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

    @pytest.mark.parametrize(
        ("args", "unused"),
        [
            (
                ["--column", "price", "--aggregation", "mean", "--condition", "size >= 3"],
                "--condition",
            ),
            (["--type", "filter", "--condition", "size >= 3", "--column", "price"], "--column"),
            (["--column", "price", "--aggregation", "mean", "--group-by", "size"], "--group-by"),
            (["--column", "price", "--aggregation", "mean", "--percentile", "0.5"], "--percentile"),
        ],
    )
    def test_an_option_the_query_does_not_use_is_an_error(self, csv_path, args, unused):
        # It used to be accepted and ignored: the first case printed the
        # unconditional mean, 25.0, instead of the conditional 35.0.
        result = run("query", csv_path, *args)

        assert result.exit_code == 2
        assert unused in result.output

    def test_a_filter_with_an_aggregation_names_the_unused_option(self, csv_path):
        # It used to ask for --percentile, then reject --aggregation.
        result = run(
            "query",
            csv_path,
            "--type",
            "filter",
            "--condition",
            "price > 1",
            "--aggregation",
            "percentile",
        )

        assert result.exit_code == 2
        assert "does not use --aggregation" in result.output

    @pytest.mark.parametrize(
        ("aggregation", "expected"),
        [("sum", "70.0"), ("min", "30.0"), ("max", "40.0"), ("count", "2.0")],
    )
    def test_conditional_supports_every_aggregation(self, csv_path, aggregation, expected):
        result = run(
            "query",
            csv_path,
            "--type",
            "conditional",
            "--column",
            "price",
            "--aggregation",
            aggregation,
            "--condition",
            "size >= 3",
        )

        assert result.exit_code == 0, result.output
        assert result.output.strip() == expected

    def test_group_by_supports_every_aggregation(self, csv_path):
        result = run(
            "query",
            csv_path,
            "--type",
            "group_by",
            "--column",
            "price",
            "--aggregation",
            "max",
            "--group-by",
            "size",
        )

        assert result.exit_code == 0, result.output
        assert result.output.strip() == "{1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}"

    def test_a_count_with_no_matches_is_zero(self, csv_path):
        result = run(
            "query",
            csv_path,
            "--type",
            "conditional",
            "--column",
            "price",
            "--aggregation",
            "count",
            "--condition",
            "price > 100",
        )

        assert result.exit_code == 0, result.output
        assert result.output.strip() == "0.0"

    @pytest.mark.parametrize(
        ("condition", "expected"),
        [("price > 1e2", "0"), ("price > -5", "4"), ("price >= 2.5e1", "2")],
    )
    def test_conditions_read_the_whole_number(self, csv_path, condition, expected):
        # "price > 1e2" used to be read as "price > 1".
        result = run("query", csv_path, "--type", "filter", "--condition", condition)

        assert result.exit_code == 0, result.output
        assert result.output.strip() == expected

    @pytest.mark.parametrize("condition", ["price > 10 and size < 2", "price > 1.2.3", "cost > 1"])
    def test_a_condition_it_cannot_fully_read_is_an_error(self, csv_path, condition):
        result = run("query", csv_path, "--type", "filter", "--condition", condition)

        assert result.exit_code == 2
        assert "condition" in result.output.lower()

    def test_an_unknown_column_is_an_error(self, csv_path):
        result = run("query", csv_path, "--column", "cost", "--aggregation", "mean")

        assert result.exit_code == 2
        assert "cost" in result.output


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


def test_a_trained_model_answers_about_another_csv(tmp_path):
    # No mocks: train saves a real checkpoint and inference loads it. A
    # categorical column used to put NumPy scalars in the checkpoint, which
    # torch.load refuses by default. The question's table has three rows, too
    # few for a kurtosis, which used to make every answer NaN.
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(
        {"price": [10.0, 20.0, 30.0, 40.0], "size": [1, 2, 3, 4], "kind": list("abab")}
    ).to_csv(train_csv, index=False)
    small_csv = tmp_path / "small.csv"
    pd.DataFrame({"price": [5.0, 6.0, 9.0], "size": [1, 2, 3]}).to_csv(small_csv, index=False)
    model_path = tmp_path / "model.pt"

    trained = run(
        "train",
        train_csv,
        "--epochs",
        "1",
        "--train-samples",
        "4",
        "--val-samples",
        "2",
        "--batch-size",
        "2",
        "--output",
        model_path,
    )
    assert trained.exit_code == 0, trained.output

    result = run("inference", model_path, small_csv, "What is the mean price?")

    assert result.exit_code == 0, result.output
    answer = float(result.output.split("Answer: ")[1].split()[0])
    assert math.isfinite(answer)


def test_conditional_mean_on_a_text_column(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("revenue,region\n10,West\n30,West\n500,East\n,West\n")
    result = run(
        "query",
        path,
        "--type",
        "conditional",
        "--column",
        "revenue",
        "--aggregation",
        "mean",
        "--condition",
        "region == 'West'",
    )

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "20.0"
