# Tabula Rasa Documentation

**Production Table Knowledge LLM: Teaching LLMs to accurately answer questions about tabular data**

Use structured queries to calculate results on a table's rows. A trained model can also estimate answers from a compact sketch. The sketch omits the association between category labels and individual numeric values, so use the rows for questions such as average revenue by region.

## Quick Start

### Installation

```bash
pip install tabula-rasa
```

For development installation:

```bash
git clone https://github.com/gojiplus/tabula-rasa.git
cd tabula-rasa
pip install -e ".[dev]"
```

### Basic Usage

```python
import pandas as pd
from tabula_rasa import AdvancedQueryExecutor, Query

sales = pd.DataFrame({"region": ["West", "East", "West"], "revenue": [10, 500, 30]})
query = Query("conditional", "revenue", "mean", "region == 'West'")
print(AdvancedQueryExecutor(sales).execute(query))  # 20.0
```

## Contents

```{toctree}
:maxdepth: 2
:caption: User Guide

guides/installation
guides/quickstart
guides/training
guides/evaluation
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/modules
```

```{toctree}
:maxdepth: 1
:caption: Development

GitHub Repository <https://github.com/gojiplus/tabula-rasa>
Contributing <https://github.com/gojiplus/tabula-rasa/blob/main/CONTRIBUTING.md>
Changelog <https://github.com/gojiplus/tabula-rasa/blob/main/CHANGELOG.md>
```

## Project Links

- **GitHub**: [github.com/gojiplus/tabula-rasa](https://github.com/gojiplus/tabula-rasa)
- **Issues**: [Issue Tracker](https://github.com/gojiplus/tabula-rasa/issues)
- **License**: MIT

## Indices and Tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
