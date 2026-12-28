"""Tests for query executor."""

import numpy as np
import pandas as pd
import pytest

from tabula_rasa import AdvancedQueryExecutor, Query


class TestAdvancedQueryExecutor:
    """Test suite for AdvancedQueryExecutor."""

    def test_aggregate_mean(self, sample_dataframe):
        """Test mean aggregation."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="aggregate", target_column="price", aggregation="mean")

        result = executor.execute(query)
        expected = sample_dataframe["price"].mean()

        assert abs(result - expected) < 1e-6

    def test_aggregate_sum(self, sample_dataframe):
        """Test sum aggregation."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="aggregate", target_column="revenue", aggregation="sum")

        result = executor.execute(query)
        expected = sample_dataframe["revenue"].sum()

        assert abs(result - expected) < 1e-6

    def test_aggregate_count(self, sample_dataframe):
        """Test count aggregation."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="aggregate", target_column="price", aggregation="count")

        result = executor.execute(query)
        expected = len(sample_dataframe)

        assert result == expected

    def test_aggregate_min_max(self, sample_dataframe):
        """Test min/max aggregations."""
        executor = AdvancedQueryExecutor(sample_dataframe)

        query_min = Query(query_type="aggregate", target_column="price", aggregation="min")
        result_min = executor.execute(query_min)
        assert abs(result_min - sample_dataframe["price"].min()) < 1e-6

        query_max = Query(query_type="aggregate", target_column="price", aggregation="max")
        result_max = executor.execute(query_max)
        assert abs(result_max - sample_dataframe["price"].max()) < 1e-6

    def test_conditional_query(self, sample_dataframe):
        """Test conditional aggregation."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(
            query_type="conditional",
            target_column="revenue",
            aggregation="mean",
            condition="price > 100",
        )

        result = executor.execute(query)
        expected = sample_dataframe[sample_dataframe["price"] > 100]["revenue"].mean()

        if not np.isnan(expected):
            assert abs(result - expected) < 1e-6

    def test_filter_query(self, sample_dataframe):
        """Test filter query (count matching rows)."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="filter", condition="quantity > 25")

        result = executor.execute(query)
        expected = (sample_dataframe["quantity"] > 25).sum()

        assert result == expected

    def test_condition_parsing(self, sample_dataframe):
        """Test condition parsing with different operators."""
        executor = AdvancedQueryExecutor(sample_dataframe)

        operators = [">", "<", ">=", "<=", "==", "!="]
        for op in operators:
            query = Query(query_type="filter", condition=f"price {op} 100")
            result = executor.execute(query)
            assert isinstance(result, int)
            assert result >= 0

    def test_invalid_query_type(self, sample_dataframe):
        """Test handling of invalid query type."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="invalid_type")

        with pytest.raises(ValueError):
            executor.execute(query)

    def test_invalid_aggregation(self, sample_dataframe):
        """Test handling of invalid aggregation."""
        executor = AdvancedQueryExecutor(sample_dataframe)
        query = Query(query_type="aggregate", target_column="price", aggregation="invalid_agg")

        with pytest.raises(ValueError):
            executor.execute(query)


class TestAggregationRules:
    """One set of aggregations, with one meaning, for every query that takes one."""

    def test_a_group_by_count_counts_rows_like_the_other_types(self):
        df = pd.DataFrame({"g": ["a", "a"], "x": [1.0, None]})
        count = Query("group_by", "x", "count", group_by="g")

        assert AdvancedQueryExecutor(df).execute(count) == {"a": 2}
        assert AdvancedQueryExecutor(df).execute(Query("aggregate", "x", "count")) == 2

    @pytest.mark.parametrize(("aggregation", "blank_group"), [("count", 1), ("sum", 30.0)])
    def test_rows_with_a_blank_group_are_kept(self, aggregation, blank_group):
        df = pd.DataFrame({"g": ["a", "a", None, "b"], "x": [10.0, None, 30.0, 5.0]})
        result = AdvancedQueryExecutor(df).execute(
            Query("group_by", "x", aggregation, group_by="g")
        )

        named = {("<blank>" if pd.isna(key) else key): value for key, value in result.items()}
        assert named["<blank>"] == blank_group
        assert set(named) == {"a", "b", "<blank>"}

    def test_percentiles_of_subsets(self):
        df = pd.DataFrame({"g": ["a", "a", "a", "b"], "x": [1.0, 2.0, 9.0, 4.0]})
        executor = AdvancedQueryExecutor(df)

        grouped = executor.execute(
            Query("group_by", "x", "percentile", percentile=0.5, group_by="g")
        )
        conditional = executor.execute(
            Query("conditional", "x", "percentile", condition="x < 5", percentile=0.5)
        )

        assert grouped == {"a": 2.0, "b": 4.0}
        assert conditional == 2.0

    def test_grouped_sums_keep_integers_exact(self):
        df = pd.DataFrame({"g": ["a"], "x": [9007199254740993]})

        result = AdvancedQueryExecutor(df).execute(Query("group_by", "x", "sum", group_by="g"))

        assert result == {"a": 9007199254740993}

    def test_grouped_mean_of_a_nullable_column(self):
        # Group b has no values at all; its mean is missing, not a crash.
        df = pd.DataFrame({"g": ["a", "a", "b"], "x": pd.Series([1, pd.NA, pd.NA], dtype="Int64")})

        result = AdvancedQueryExecutor(df).execute(Query("group_by", "x", "mean", group_by="g"))

        assert result["a"] == 1.0
        assert pd.isna(result["b"])

    @pytest.mark.parametrize(
        "query",
        [
            Query("group_by", "x", "median", group_by="g"),
            Query("group_by", "x", "percentile", group_by="g"),
        ],
    )
    def test_a_bad_aggregation_is_an_error_even_with_no_groups(self, query):
        df = pd.DataFrame({"g": [None], "x": [2.0]})

        with pytest.raises(ValueError, match="ggregation|percentile"):
            AdvancedQueryExecutor(df).execute(query)

    @pytest.mark.parametrize("aggregation", ["mean", "std", "min", "max"])
    def test_no_matches_in_a_nullable_column_is_nan(self, aggregation):
        # pandas gives pd.NA, not NaN, for these on an empty Int64 subset.
        df = pd.DataFrame({"x": pd.Series([1, 2], dtype="Int64")})
        query = Query("conditional", "x", aggregation, condition="x > 3")

        assert np.isnan(AdvancedQueryExecutor(df).execute(query))


class TestTextConditions:
    def test_same_sketch_different_conditional_means(self, sketch_extractor):
        revenue = np.arange(1, 20_001)
        low = pd.DataFrame(
            {"revenue": revenue, "region": np.where(revenue <= 8000, "West", "East")}
        )
        high = pd.DataFrame(
            {"revenue": revenue, "region": np.where(revenue > 12000, "West", "East")}
        )

        # Reassigning regions leaves both column distributions unchanged.
        assert sketch_extractor.extract(low) == sketch_extractor.extract(high)
        query = Query("conditional", "revenue", "mean", "region == 'West'")
        assert AdvancedQueryExecutor(low).execute(query) == 4000.5
        assert AdvancedQueryExecutor(high).execute(query) == 16000.5

    @pytest.mark.parametrize("dtype", ["object", "string", "category"])
    def test_missing_regions_match_neither_comparison(self, dtype):
        region = pd.Series(["West", None, "New York", "West", "west"], dtype=dtype)
        executor = AdvancedQueryExecutor(pd.DataFrame({"region": region}))
        assert executor.execute(Query("filter", condition="region == 'West'")) == 2
        assert executor.execute(Query("filter", condition='region != "West"')) == 2
        assert executor.execute(Query("filter", condition='region=="New York"')) == 1

    @pytest.mark.parametrize(
        "condition",
        [
            "region == West",
            "region == 'West",
            "region == 'West' or region == 'East'",
            "region < 'West'",
            "revenue == '10'",
            "region == 10",
        ],
    )
    def test_rejects_incomplete_or_mismatched_comparisons(self, condition):
        executor = AdvancedQueryExecutor(pd.DataFrame({"revenue": [10], "region": ["West"]}))
        with pytest.raises(ValueError, match="condition"):
            executor.execute(Query("filter", condition=condition))


@pytest.mark.parametrize("dtype", ["float64", "Float64", "Int64", "category", "object"])
def test_missing_numbers_do_not_match_inequality(dtype):
    x = pd.Series([1, 2, None], dtype=dtype)
    executor = AdvancedQueryExecutor(pd.DataFrame({"x": x, "y": [10, 20, 90]}))
    assert executor.execute(Query("filter", condition="x != 1")) == 1
    assert executor.execute(Query("conditional", "y", "mean", "x != 1")) == 20


@pytest.mark.parametrize("x", [pd.to_datetime(["2020-01-01"]), ["West", 10]])
@pytest.mark.parametrize("condition", ["x > 5", "x != 5"])
def test_rejects_non_numeric_columns(x, condition):
    executor = AdvancedQueryExecutor(pd.DataFrame({"x": x}))
    with pytest.raises(ValueError, match="condition"):
        executor.execute(Query("filter", condition=condition))


def test_numeric_category_compares_labels():
    x = pd.Categorical([10, 20, None], categories=[20, 10])
    executor = AdvancedQueryExecutor(pd.DataFrame({"x": x}))
    assert executor.execute(Query("filter", condition="x > 15")) == 1
