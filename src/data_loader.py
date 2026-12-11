import pandas as pd
import numpy as np
import os

def load_data():
    """Return the simulated housing dataset (fixed seed, so runs are repeatable)."""
    os.makedirs('data', exist_ok=True)
    df = _generate_synthetic(5000)
    return df

# Neighborhood -> (market tier, approximate latitude, longitude)
NEIGHBORHOODS = {
    'Beverly Hills':      ('Luxury',     34.07, -118.40),
    'Palo Alto':          ('Luxury',     37.44, -122.14),
    'Boston Back Bay':    ('Luxury',     42.35,  -71.08),
    'Seattle Eastside':   ('High-End',   47.61, -122.20),
    'San Diego Coastal':  ('High-End',   32.75, -117.25),
    'Miami Beach':        ('High-End',   25.79,  -80.13),
    'Dallas Park Cities': ('High-End',   32.84,  -96.80),
    'Austin Downtown':    ('Mid-Range',  30.27,  -97.74),
    'Denver Park':        ('Mid-Range',  39.74, -104.99),
    'Portland Pearl':     ('Mid-Range',  45.53, -122.68),
    'Chicago North':      ('Mid-Range',  41.95,  -87.65),
    'Nashville Hills':    ('Affordable', 36.16,  -86.78),
    'Atlanta Central':    ('Affordable', 33.75,  -84.39),
    'Phoenix Valley':     ('Affordable', 33.45, -112.07),
    'Austin Heights':     ('Affordable', 30.35,  -97.70),
}
REGION = {'Beverly Hills': 'California', 'Palo Alto': 'California', 'San Diego Coastal': 'California',
          'Boston Back Bay': 'Massachusetts', 'Seattle Eastside': 'Washington', 'Miami Beach': 'Florida',
          'Dallas Park Cities': 'Texas', 'Austin Downtown': 'Texas', 'Austin Heights': 'Texas',
          'Denver Park': 'Colorado', 'Portland Pearl': 'Oregon', 'Chicago North': 'Illinois',
          'Nashville Hills': 'Tennessee', 'Atlanta Central': 'Georgia', 'Phoenix Valley': 'Arizona'}
# Tier -> (median household income in $10k units, location premium in $)
TIER = {'Luxury': (14.0, 650_000), 'High-End': (10.0, 300_000),
        'Mid-Range': (7.5, 120_000), 'Affordable': (5.5, 0)}


def _generate_synthetic(n=5000):
    """Simulated home sales. Income is generated independently of price, and
    price is then built from location, income, size, age and amenities plus noise."""
    rng = np.random.default_rng(42)
    names = list(NEIGHBORHOODS)
    nbr = rng.choice(names, n)
    tier = np.array([NEIGHBORHOODS[x][0] for x in nbr])
    lat = np.array([NEIGHBORHOODS[x][1] for x in nbr]) + rng.normal(0, 0.02, n)
    lon = np.array([NEIGHBORHOODS[x][2] for x in nbr]) + rng.normal(0, 0.02, n)

    income = np.array([TIER[t][0] for t in tier]) * rng.lognormal(0, 0.25, n)
    premium = np.array([TIER[t][1] for t in tier])

    bedrooms = rng.choice([1, 2, 3, 4, 5, 6], n, p=[0.05, 0.15, 0.35, 0.30, 0.12, 0.03])
    bathrooms = rng.choice([1, 1.5, 2, 2.5, 3, 4], n, p=[0.08, 0.12, 0.35, 0.20, 0.20, 0.05])
    sq_ft = (600 + bedrooms * 450 + rng.normal(0, 300, n)).clip(500, 6000).round(0)
    house_age = rng.integers(1, 81, n)
    has_garage = rng.choice([0, 1], n, p=[0.15, 0.85])
    has_pool = rng.choice([0, 1], n, p=[0.75, 0.25])

    price = (premium + income * 25_000 + sq_ft * 180 + bathrooms * 15_000
             + has_garage * 20_000 + has_pool * 35_000)
    price = price * (1 - np.minimum(house_age, 60) * 0.003)          # ~0.3% per year of age
    price = price * rng.lognormal(0, 0.12, n)                        # unexplained variation
    price = np.clip(price, 80_000, 4_000_000).round(0)

    df = pd.DataFrame({
        'neighborhood': nbr,
        'tier': tier,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sq_ft': sq_ft.astype(int),
        'house_age': house_age,
        'has_garage': has_garage,
        'has_pool': has_pool,
        'median_income': income.round(2),
        'latitude': lat.round(4),
        'longitude': lon.round(4),
        'price': price.astype(int),
    })
    df['region'] = df['neighborhood'].map(REGION)
    df.to_csv('data/housing_data.csv', index=False)
    print(f"  Generated {n:,} simulated home sales")
    return df
