# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Structured filters and conditional queries accept quoted text for equality
  and inequality. Missing labels match neither comparison. The README shows how
  to calculate a group mean on the rows and explains the limits of estimates
  from a sketch.
- `tabula-rasa query` executes a structured query given as options, such as
  `--column price --aggregation mean`. It accepted a free-text question,
  printed it back, and computed nothing.
- Aggregate, conditional and group-by queries all support every aggregation
  (mean, sum, count, std, min, max, percentile). Conditional queries took only
  mean, count and std, and group-by only mean, count and sum. A group-by count
  now counts rows, as the other query types do, rather than non-missing values.
  Rows whose group-by value is blank form their own group; they were dropped.
  An unknown aggregation is rejected before the query runs, even when a
  group-by has no groups.
- Checkpoints no longer store the training table's sketch, which inference
  does not use, and `inference` loads them with `weights_only=True`.

### Fixed
- `tabula-rasa inference` crashed on every call with "unexpected keyword
  argument 'data_path'". A lint fix had renamed the parameter to `_data_path`,
  which click cannot match. It now answers from the sketch of the given CSV,
  not the table the model was trained on.
- `query` rejects an option its `--type` does not use. `--condition` with the
  default aggregate type used to be ignored, printing the unconditional answer.
- Numeric conditions must match `column op number` in full. `price > 1e2` was read as
  `price > 1`, a second clause was dropped, and a negative threshold was an
  error, which also dropped those questions from generated training data.
- A conditional count with no matching rows was NaN; it is 0. Other
  aggregates of no rows are NaN, for nullable columns too.
- Known limit: aggregate and conditional results are 64-bit floats, so
  integers beyond 2**53 lose precision there; group-by results keep pandas'
  types.
- `inference` failed to load any checkpoint trained on a table with a
  categorical column.
- On a table with fewer than four rows, undefined shape statistics made every
  answer NaN. The encoder reads them as 0.

## [0.1.0] - 2024-11-19

### Added
- Initial release of tabula-rasa
- Core statistical sketch extraction (`AdvancedStatSketch`)
- Query execution engine (`AdvancedQueryExecutor`)
- Production Table QA model with T5 backbone (`ProductionTableQA`)
- Training pipeline with execution grounding (`ProductionTrainer`)
- CLI interface for training, inference, and analysis
- Comprehensive test suite with pytest
- Example scripts and Jupyter notebooks
- Full documentation and README

### Features
- Statistical sketching for 50-200x table compression
- Gaussian copula-based conditional reasoning
- Execution grounding to prevent hallucination
- Multi-task learning (answer, confidence, query type)
- Support for aggregate, conditional, and filter queries
- Automatic distribution detection
- Robust correlation estimation
- Mutual information computation

### Developer Experience
- Modern Python packaging with pyproject.toml
- Pre-commit hooks for code quality
- GitHub Actions CI/CD
- Type hints throughout
- Black formatting, Ruff linting
- 80%+ test coverage

[0.1.0]: https://github.com/gojiplus/tabula-rasa/releases/tag/v0.1.0
