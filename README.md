# Production Table Knowledge LLM

[![CI](https://github.com/gojiplus/tabula-rasa/actions/workflows/ci.yml/badge.svg)](https://github.com/gojiplus/tabula-rasa/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/tabula-rasa.svg)](https://badge.fury.io/py/tabula-rasa)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

Tabula Rasa trains a language model to estimate numerical answers from a statistical summary of a table. Training examples use results calculated on the original rows. The model sees a question and a summary at prediction time, so it can miss distinctions that matter for the answer.

For example, suppose you have a 20,000-row sales table and want the average revenue in the West. Use `query` to calculate it directly from the rows, without a model.

```bash
tabula-rasa query sales.csv --type conditional --column revenue \
  --aggregation mean --condition "region == 'West'"
```

The sketch records how often each region occurs, but it omits which revenues belong to each region. A [regression test](tests/test_executor.py) holds revenues at 1 through 20,000 and assigns the lowest 8,000 to the West in one table and the highest 8,000 in another. Both tables produce the same sketch. The executor returns 4,000.5 and 16,000.5, respectively. A fixed model given the same sketch and question cannot distinguish the two tables.

## How It Works

### The Three-Stage Pipeline

**Stage 1. Compress the table**

The sketch stores column summaries, category frequencies, and selected relationships between numeric columns. The current [statistical encoder](tabula_rasa/models/encoders.py) reads 15 features per numeric column. It does not use category frequencies, column names, or the joint summaries.

**Stage 2. Generate training examples**

1. Generate questions about numeric columns, such as "What is the mean price when quantity > 100?"
2. Run each structured query on the original table to get a training label.
3. Train the T5-based model to predict the label from the question and the sketch.

**Stage 3. Estimate answers**

When you ask a question:

1. The T5 encoder understands your natural language question
2. A statistical encoder processes the table's sketch
3. A fusion layer combines both to predict the answer, along with a confidence score

The confidence score is trained to track one minus the relative error, floored at zero. A high score does not guarantee a correct answer. Check important predictions against the rows.

### Key Technical Components

**Statistical Sketches: Compression with Precision**

A statistical sketch is a compact representation that captures:

- **Univariate statistics**: For each numeric column, we store mean, standard deviation, quantiles (10th, 25th, 50th, 75th, 90th), skewness (asymmetry), kurtosis (tail heaviness), and outlier indicators
- **Distribution shape**: We automatically detect whether data is normally distributed, skewed, heavy-tailed, etc.
- **Relationships**: Correlations between every pair of numeric columns (both Pearson and Spearman for robustness)
- **Conditional patterns**: For numeric pairs, the sketch stores means at or below selected quartile thresholds when more than ten rows qualify.

**Gaussian Copulas: Modeling Dependencies**

This is the most sophisticated component. A Gaussian copula separates "what values each column takes" from "how columns depend on each other":

1. **Transform each column** to a standard scale (using rank-based normalization)
2. **Estimate the correlation structure** between transformed columns using Ledoit-Wolf shrinkage (a robust method that works even with limited data)

These summaries describe numeric dependence. The prediction code does not sample from the copula.

**Multi-Modal Neural Architecture**

The model combines two encoders:

- **T5 Text Encoder** (60M parameters): Understands natural language questions like "What's the average sales in Q4?"
- **Statistical Encoder**: Processes the numerical sketch features (768-dimensional representation of table statistics)

These are fused together and passed to three prediction heads:
- **Answer head**: Predicts the numerical answer
- **Confidence head**: Predicts a score between 0 and 1 based on relative error
- **Query type head**: Classifies what kind of query this is (aggregate, filter, conditional, etc.)

The model trains jointly on answer error, a confidence target, and query type.

## Installation

### From PyPI (recommended)

```bash
pip install tabula-rasa
```

### From source

```bash
# Clone the repository
git clone https://github.com/gojiplus/tabula-rasa.git
cd tabula-rasa

# Install in development mode
pip install -e ".[dev]"
```

### Optional dependencies

```bash
# For Jupyter notebooks and visualization
pip install tabula-rasa[notebooks]

# For building documentation
pip install tabula-rasa[docs]

# Install all optional dependencies
pip install tabula-rasa[all]
```

## Quick Start

### Interactive Demo

Run the comprehensive demo notebook to see the system in action:

```bash
jupyter notebook examples/notebooks/demo_multiple_datasets.ipynb
```

This demonstrates:
- Training on 4 real datasets (Wine Quality, Diabetes, California Housing, Breast Cancer)
- Statistical sketch extraction and visualization
- Model training with execution grounding
- Evaluation on diverse query types
- Performance comparison across datasets

### CLI Usage

Tabula Rasa provides a command-line interface for common tasks:

```bash
# Analyze a CSV file and show statistical sketch
tabula-rasa analyze data.csv

# Train a model
tabula-rasa train data.csv --epochs 10 --output model.pt

# Estimate an answer from the sketch of data.csv with a trained model
tabula-rasa inference model.pt data.csv "What is the average price?"

# Execute a structured query directly on a CSV file (without training)
tabula-rasa query data.csv --column price --aggregation mean
tabula-rasa query data.csv --type filter --condition "price > 100"
tabula-rasa query data.csv --type group_by --group-by category \
  --column price --aggregation mean
```

### Python API

```python
from tabula_rasa import (
    AdvancedStatSketch,
    ProductionTableQA,
    ProductionTrainer,
    AdvancedQueryExecutor,
    Query,
    StatisticalEncoder,
    TableQADataset,
)
import pandas as pd

# Load your data
df = pd.read_csv('your_data.csv')

# Extract statistical sketch (compress the table)
sketcher = AdvancedStatSketch()
sketch = sketcher.extract(df, table_name='my_table')

# Initialize model
model = ProductionTableQA(model_name='t5-small', stat_dim=768)

# Train with execution grounding
trainer = ProductionTrainer(model, df, sketch, lr=1e-4, batch_size=16)
best_loss, history = trainer.train(n_epochs=10, n_train_samples=1000)

# Ask questions
model.eval()
output = model("What is the average sales?", sketch)
print(f"Estimate: {output['answer'].item():.2f}")
print(f"Confidence score: {output['confidence'].item():.2f}")
```

## What Queries Can It Answer?

The examples below describe questions you can express with `Query` or the `query` command. The `inference` command accepts free text and predicts an answer. For a text condition, supply one case-sensitive comparison with a quoted value, such as `region == 'West'` or `status != "closed"`. Numeric conditions use unquoted numbers and compare numeric categories by label. Rows with a missing value in the filtered column never match, even with `!=`.

### Aggregate Queries
Calculate summary statistics over the entire table:
```python
"What is the average price?"
"What is the maximum revenue?"
"How many rows are there?"
"What is the standard deviation of age?"
"What is the 95th percentile of income?"
```

### Conditional Queries
Calculate statistics on filtered subsets:
```python
"What is the average sales when region is West?"
"What is the mean price when quantity > 100?"
"What is the sum of revenue when year equals 2023?"
```

### Filter Queries
Count rows matching conditions:
```python
"How many rows have price > 1000?"
"How many customers have age < 30?"
"How many rows have status equals active?"
```

### Percentile Queries
Find distribution quantiles:
```python
"What is the median house price?"
"What is the 90th percentile of salary?"
```

## Checking Predictions

Compare predictions with the executor on tables held out of training. Holding out questions about the same table tests a different ability. Include tables with identical column distributions and different group assignments, as in the West example above. Report error separately for each query type and check high-confidence predictions too.

## Technical Architecture

### Statistical Sketch Details

The sketch stores these summaries for numeric columns:
- Central tendency: mean, median
- Dispersion: standard deviation, IQR
- Distribution shape: skewness, kurtosis
- Quantiles: 10th, 25th, 75th, 90th percentiles
- Range: min, max
- Outliers: count, percentage
- Distribution type: normal/skewed/heavy-tailed classification

For column relationships:
- Pearson correlations (linear relationships)
- Spearman correlations (monotonic relationships)
- Gaussian copula parameters (joint distribution)

### Neural Model Architecture

**Statistical Encoder**:
- Input: 15 features per numeric column
- Multi-head attention pooling over columns
- Handles variable-length column lists
- Output: 768-dimensional table representation

**T5 Text Encoder**:
- Pretrained T5-small (60M parameters)
- Tokenizes and encodes natural language question
- Mean pooling over token embeddings
- Output: 512-dimensional question representation

**Fusion Layer**:
- Concatenate text (512-dim) + table (768-dim) = 1280-dim
- 2-layer MLP with ReLU activation
- Dropout for regularization

**Prediction Heads**:
- Answer head: Linear → scalar prediction
- Confidence head: Linear → Sigmoid → [0,1] confidence
- Query type head: Linear → Softmax → query type distribution

### Training Configuration

- **Optimizer**: AdamW with weight decay 0.01 (prevents overfitting)
- **Learning rate**: 1e-4 with ReduceLROnPlateau scheduler (adapts during training)
- **Batch size**: 8-16 (depending on GPU memory)
- **Epochs**: 8-10 (early stopping prevents overtraining)
- **Loss function**: Multi-task weighted sum
  - Answer MSE: Minimize prediction error
  - Confidence MSE: Predict the relative-error score
  - Query type Cross-Entropy: Improve query classification
- **Gradient clipping**: 1.0 (stabilizes training)
- **Training data**: 500-1000 auto-generated queries per dataset
- **Validation data**: 100-200 queries for early stopping

## Limitations and Future Work

### Current Limitations

- The training generator uses numeric columns. The executor can filter or group by text, but cannot compute the most common category.
- **Single table**: No support for joins across multiple tables
- The executor supports aggregations, filters, conditional aggregations, and grouping by one column.
- **Training data**: Requires generating sufficient training samples per dataset
- **Column name matching**: Questions must reference actual column names (no fuzzy matching yet)

### Planned Enhancements

- **Categorical support**: Add mode, count_distinct, and other categorical aggregations
- **Multi-table joins**: Extend sketches to capture cross-table relationships
- **Complex queries**: Nested queries, window functions, group-by with multiple keys
- **Larger models**: Experiment with T5-base, T5-large for better understanding
- **Production deployment**: REST API, model serving infrastructure, monitoring
- **Incremental updates**: Support streaming data with online sketch updates
- **Fuzzy column matching**: Handle questions that don't use exact column names

## Datasets

The demo includes 4 real-world datasets from scikit-learn:

| Dataset | Domain | Rows | Columns | Description |
|---------|--------|------|---------|-------------|
| Wine Quality | Chemistry | 178 | 14 | Chemical analysis of wines |
| Diabetes | Healthcare | 442 | 11 | Diabetes progression measurements |
| California Housing | Real Estate | 20,640 | 9 | Housing prices and demographics |
| Breast Cancer | Medical | 569 | 31 | Tumor characteristics |

All datasets are publicly available and demonstrate generalization across domains.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{tabula_rasa_2024,
  title={Production Table Knowledge LLM},
  author={Tabula Rasa Contributors},
  year={2024},
  url={https://github.com/gojiplus/tabula-rasa}
}
```

## License

MIT License - see LICENSE file for details

## Package Structure

```
tabula-rasa/
├── tabula_rasa/            # Main package
│   ├── core/               # Core components (sketch, executor)
│   ├── models/             # Neural models
│   ├── training/           # Training pipeline
│   ├── utils/              # Utilities
│   └── cli/                # Command-line interface
├── tests/                  # Comprehensive test suite
├── examples/               # Usage examples
│   ├── basic_usage.py
│   ├── custom_dataset.py
│   └── notebooks/          # Jupyter notebooks
└── docs/                   # Documentation
```

## Contributing

Contributions welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

Quick start:
1. Fork the repository
2. Create a feature branch
3. Install development dependencies: `pip install -e ".[dev]"`
4. Install pre-commit hooks: `pre-commit install`
5. Add tests for new functionality
6. Run tests: `pytest tests/`
7. Submit a pull request

## Contact

For questions or feedback:
- Open an issue on [GitHub](https://github.com/gojiplus/tabula-rasa/issues)

---

**Production Considerations**: This is a research prototype demonstrating core concepts. For production deployment, consider:
- Security review for query parsing (prevent SQL injection-like attacks)
- Input validation and sanitization
- Rate limiting and resource management
- Model serving infrastructure (e.g., TorchServe, TensorFlow Serving)
- Monitoring, logging, and alerting
- A/B testing and gradual rollout
