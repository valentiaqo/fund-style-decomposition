# Fund Style Decomposition

Returns-based style analysis (Sharpe, 1992) of actively managed Swiss equity funds. The program takes daily fund prices and finds the mix of SPI Large, Middle and Small that tracks each fund best. Whatever the mix does not explain is specific to the fund.

Engineering thesis project.

## Example

```
$ rbsa --config local/config.yaml
Fund A: large 76.66%, mid 18.23%, small 5.11%, selection return -5.93e-05 per day, R² 0.9852
Fund B: large 68.92%, mid 27.50%, small 3.58%, selection return -1.33e-05 per day, R² 0.9717
Results saved to results/2026-12-19_170537
```

Fund A behaves like 77% large caps, 18% mid caps and 5% small caps. That mix explains 98.5% of the variance of its daily returns. Selection return is the average daily return on top of the mix, after fund costs. Here it is negative for both funds.

The results folder has the weights, metrics and data quality issues as CSV, charts of how the weights change over time, a copy of the config and the Git commit of the run.

## Running it

Python 3.13 is required.

```bash
git clone https://github.com/valentiaqo/fund-style-decomposition.git
cd fund-style-decomposition
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Price data is not included. Copy `config/example.yaml`, point it to CSV or Excel files with fund and index prices, describe their columns and run this from the project root:

```bash
rbsa --config your_config.yaml
```

## How it works

Prices are loaded, checked, matched by date and turned into daily returns. The model then runs once on the full history and once for every rolling window. `src/rbsa/pipeline.py` shows the whole flow in one place.

The data checks only report problems, they never fix anything. A fund with broken prices is skipped, broken index prices stop the run.

The optimizer (SLSQP from SciPy) minimises the share of unexplained variance, not the variance itself. Daily variances are so small that SciPy stopped too early and still reported success. On some one-year windows the weights were off by up to 5.5 percentage points.

## Using it for other funds and markets

Nothing in the code is tied to Switzerland or to three indices. Funds, indices, file formats and window lengths all come from the config, so these need no code changes:

- another fund or share class,
- another equity market, for example US large, mid and small caps,
- other segments, such as sectors or regions,
- bond or mixed funds, with bond indices added to the mix.

Chart colours repeat after five indices. A file type other than CSV or Excel, or a different model, means writing code.

## Limitations

- Indices must not overlap. If one company is in two of them, their weights cannot be told apart.
- Indices should cover everything the fund invests in, including cash if it holds a lot. What is missing ends up in the wrong weight or in the unexplained part.
- Similar indices make the weights less stable. Mid and small caps often move together, so the split between them is the least certain.
- Weights are non-negative and sum to one, so funds with short positions or leverage do not fit the model.
- Prices must be in one currency, with dividends reinvested: total return indices and accumulating share classes. The program does not check this.
- The weights describe how a fund behaves, not what it holds, and they come without confidence intervals.
- A change of style shows up with a delay, because weights are constant within a window. Shorter windows react faster but are noisier.

So far the program has only been used on Swiss equity funds.

## Tests

```bash
pytest
```

The code is also checked with `ruff check` and `mypy src`.

## Reference

Sharpe, W. F. (1992). Asset allocation: Management style and performance measurement. *Journal of Portfolio Management*, 18(2), 7–19.
