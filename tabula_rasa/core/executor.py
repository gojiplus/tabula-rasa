"""Query execution on actual data for training and validation."""

import re
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

AGGREGATIONS = ("mean", "sum", "count", "std", "min", "max", "percentile")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_TEXT = r"""(?:'[^'\r\n]*'|"[^"\r\n]*")"""
_CONDITION = re.compile(rf"(\w+)\s*(>=|<=|==|!=|>|<)\s*({_NUMBER}|{_TEXT})")


@dataclass
class Query:
    """Structured query representation."""

    query_type: str  # 'aggregate', 'filter', 'conditional', 'join'
    target_column: str | None = None
    aggregation: str | None = None  # 'mean', 'sum', 'count', 'std', 'percentile'
    condition: str | None = None
    percentile: float | None = None
    group_by: str | None = None


class AdvancedQueryExecutor:
    """
    Execute queries on actual data.

    Supports: aggregations, filters, conditionals, group-by
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initialize query executor.

        Args:
            df: DataFrame to execute queries against
        """
        self.df = df

    def execute(self, query: Query) -> Any:
        """
        Execute structured query.

        Args:
            query: Query object specifying the operation

        Returns:
            Query result (float for aggregates, int for counts, dict for group-by)

        Raises:
            ValueError: If query type is unknown
        """
        if query.query_type != "filter":
            self._check_aggregation(query)
        if query.query_type == "aggregate":
            return self._execute_aggregate(query)
        elif query.query_type == "conditional":
            return self._execute_conditional(query)
        elif query.query_type == "filter":
            return self._execute_filter(query)
        elif query.query_type == "group_by":
            return self._execute_group_by(query)
        else:
            raise ValueError(f"Unknown query type: {query.query_type}")

    def _execute_aggregate(self, query: Query) -> float:
        """Execute aggregation query."""
        return self._aggregate(self.df[query.target_column], query)

    def _execute_conditional(self, query: Query) -> float:
        """Execute conditional aggregation (e.g., mean of X where Y > 10)."""
        mask = self._parse_condition(query.condition)
        return self._aggregate(self.df[mask][query.target_column], query)

    def _execute_filter(self, query: Query) -> int:
        """Execute filter query (count matching rows)."""
        mask = self._parse_condition(query.condition)
        return int(mask.sum())

    def _execute_group_by(self, query: Query) -> dict:
        """Execute group-by aggregation."""
        # Rows whose group is blank form their own group rather than vanishing.
        grouped = self.df.groupby(query.group_by, dropna=False)[query.target_column]
        # pandas' own grouped reductions: exact integer sums, compensated
        # float sums, and nullable columns, which a per-group Python loop lost.
        if query.aggregation == "percentile":
            return grouped.quantile(cast(float, query.percentile)).to_dict()
        if query.aggregation == "count":
            # A count is of rows, as for the other query types.
            return grouped.size().to_dict()
        return grouped.agg(query.aggregation).to_dict()

    def _check_aggregation(self, query: Query) -> None:
        """Reject an aggregation before any data is touched.

        Checking here, not where it is applied, means a group-by with no
        groups still reports a bad aggregation.

        Args:
            query: The query to check.

        Raises:
            ValueError: If the aggregation is unknown, or is a percentile
                with none given. After this, ``query.percentile`` is a float
                wherever it is used, which the casts below rely on.
        """
        if query.aggregation not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation: {query.aggregation}")
        if query.aggregation == "percentile" and query.percentile is None:
            raise ValueError("The percentile aggregation needs a percentile")

    def _aggregate(self, values: pd.Series, query: Query) -> float:
        """Apply the query's aggregation to a column, or a subset of one.

        Aggregate and conditional queries share this; group-by applies the
        same aggregations with pandas' grouped reductions. The aggregation has
        been checked by ``_check_aggregation``. An empty subset counts and sums
        to 0 and has no mean, spread or extremes (NaN).

        Args:
            values: The values to aggregate.
            query: The query naming the aggregation.

        Returns:
            The aggregate.
        """
        if query.aggregation == "count":
            return float(len(values))
        if query.aggregation == "percentile":
            result = values.quantile(cast(float, query.percentile))
        else:
            result = getattr(values, query.aggregation)()
        # A nullable column (Int64) gives pd.NA, not NaN, for an empty subset.
        return float("nan") if pd.isna(result) else float(result)

    def _parse_condition(self, condition: str) -> pd.Series:
        """
        Parse condition string into boolean mask.

        Args:
            condition: One comparison, such as ``price <= 1.5e2`` or ``region == 'West'``.
                Text comparisons allow == and != with single or double quotes.
                Missing values never match. Numeric categories compare by label.

        Returns:
            Boolean Series mask

        Raises:
            ValueError: If condition cannot be parsed, or names no column
        """
        # The whole string must match: a prefix match read "price > 1e2" as
        # "price > 1" and dropped the second clause of a compound condition.
        match = _CONDITION.fullmatch(condition.strip())

        if not match:
            raise ValueError(f"Cannot parse condition: {condition}")

        col, op, val = match.groups()
        if col not in self.df.columns:
            raise ValueError(f"Unknown column in condition: {col}")
        values = self.df[col]
        # A categorical column can have numeric or text labels.
        labels = values.cat.categories if isinstance(values.dtype, pd.CategoricalDtype) else values
        kind = pd.api.types.infer_dtype(labels, skipna=True)
        if val.startswith(("'", '"')):
            if op not in ("==", "!=") or kind not in ("string", "empty"):
                raise ValueError(f"Expected == or != on a text column in condition: {condition}")
            label = val[1:-1]
            matches = values.eq(label) if op == "==" else values.ne(label)
            return values.notna() & matches
        if kind == "string":
            raise ValueError(f"Quote the text value in condition: {condition}")

        if kind not in (
            "integer",
            "floating",
            "mixed-integer-float",
            "decimal",
            "boolean",
            "empty",
        ):
            raise ValueError(f"Expected a numeric column in condition: {condition}")
        if isinstance(values.dtype, pd.CategoricalDtype):
            # Compare numeric labels independently of the category order.
            values = values.astype(object)

        val = float(val)

        if op == ">":
            return values > val
        elif op == "<":
            return values < val
        elif op == ">=":
            return values >= val
        elif op == "<=":
            return values <= val
        elif op == "==":
            return values == val
        elif op == "!=":
            # NaN != val is true, while nullable numbers propagate NA.
            return values.notna() & (values != val)
        else:
            raise ValueError(f"Unknown operator: {op}")
