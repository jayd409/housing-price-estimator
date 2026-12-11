# Housing Price Estimator

What makes one house worth more than another? This project builds regression models that estimate home prices from location, size and income, and shows which factors carry the most weight.

**Live case study:** https://jayd409.github.io/projects/housing-price-estimator/

## Business question
What drives home prices, and how accurately can a simple model estimate them?

## Approach
- Simulates home sales in 15 US neighbourhoods grouped into four market tiers. Household income is generated independently, and price is built from location, income, size, age and amenities plus noise.
- Fits ordinary least squares and ridge regression (closed form, NumPy) with one-hot market-tier features.
- Evaluates on a held-out 20% and with cross-validation.

## Key results
- 5,000 simulated sales.
- Test R² 0.8964 (OLS) and 0.8965 (ridge), with a cross-validated R² of 0.8895.
- Test RMSE of about $105,572, against a median price of $750,600.

## Data
Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/housing-price-estimator.git
cd housing-price-estimator
pip install -r requirements.txt
python main.py
```

Then open `outputs/dashboard.html` in a browser.

## Outputs
- `outputs/dashboard.html`
- `outputs/price_predictions.csv`

## Project structure
```
.gitignore
main.py
requirements.txt
src/data_loader.py
src/ml_utils.py
src/model.py
src/utils.py
src/visualizer.py
```

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
