import pandas as pd
import numpy as np
import re
import os

# ── Load ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/raw/merged_electronics_dataset.csv', encoding='utf-8')
print(f"Raw rows: {len(df)}")

# ── Rename columns ────────────────────────────────────────────────────
df.rename(columns={
    'name': 'product_name',
    'no_of_ratings': 'review_count',
    'discount_price': 'discounted_price',
    'actual_price': 'price',
    'review_rating': 'rating'
}, inplace=True)

# ── Drop columns we don't need ────────────────────────────────────────
df.drop(columns=['main_category', 'sub_category', 'image', 'link', 'review_text'],
        inplace=True, errors='ignore')

# ── Clean ® ™ corruption from product names ───────────────────────────
df['product_name'] = (df['product_name']
                      .astype(str)
                      .str.encode('ascii', errors='ignore')
                      .str.decode('ascii')
                      .str.replace(r'[®™°]', '', regex=True)
                      .str.replace(r'\s+', ' ', regex=True)
                      .str.strip())

# ── Multi-word brand definitions ──────────────────────────────────────
# ONLY brands that are genuinely multi-word go here
# Everything else defaults to first word only
MULTI_WORD_BRANDS = [
    'CP PLUS',
    'American Tourister',
    'PC SQUARE',
    'Brand Conquer',
    'Fur Jaden',
    'Half Moon',
    'Ant Esports',
    'LS LAPSTER',
    'WOW IMAGINE',
    'Tough Lee',
    'Red Lemon',
    'LINC Pentonic',
    'SKY HUB',
]

# Build lookup: first word → full brand name
# e.g. 'CP' → 'CP PLUS', 'American' → 'American Tourister'
FIRST_WORD_TO_BRAND = {}
for brand in MULTI_WORD_BRANDS:
    first = brand.split()[0]
    FIRST_WORD_TO_BRAND[first] = brand

# Single word casing corrections
SINGLE_WORD_CORRECTIONS = {
    'Oneplus':   'OnePlus',
    'ONEPLUS':   'OnePlus',
    'Realme':    'realme',
    'REALME':    'realme',
    'Boat':      'boAt',
    'BOAT':      'boAt',
    'Digitek':   'DIGITEK',
    'DIGITEK':   'DIGITEK',
    'Opentech':  'OpenTech',
    'OPENTECH':  'OpenTech',
    'Humble':    'HUMBLE',
    'HUMBLE':    'HUMBLE',
    'Homemate':  'HomeMate',
    'HOMEMATE':  'HomeMate',
    'Lava':      'Lava',
    'LAVA':      'Lava',
}

# ── Extract brand ─────────────────────────────────────────────────────
def extract_brand(name):
    if not isinstance(name, str) or pd.isna(name):
        return 'Unknown'

    # Remove everything after ( or [
    name = re.sub(r'[\(\[].*', '', name).strip()
    # Remove ® ™ symbols
    name = re.sub(r'[®™°]', '', name).strip()
    # Collapse spaces
    name = re.sub(r'\s+', ' ', name).strip()

    if not name:
        return 'Unknown'

    # Get first word
    first_word = name.split()[0].strip()

    # Check if first word belongs to a known multi-word brand
    if first_word in FIRST_WORD_TO_BRAND:
        return FIRST_WORD_TO_BRAND[first_word]

    # Apply single word corrections
    if first_word in SINGLE_WORD_CORRECTIONS:
        return SINGLE_WORD_CORRECTIONS[first_word]

    # Default — return first word as-is
    return first_word

df['brand'] = df['product_name'].apply(extract_brand)

# ── Clean price columns ───────────────────────────────────────────────
def clean_price(series):
    cleaned = (series.astype(str)
                     .str.encode('ascii', errors='ignore')
                     .str.decode('ascii')
                     .str.replace('[^0-9.]', '', regex=True))
    return pd.to_numeric(cleaned, errors='coerce')

df['price'] = clean_price(df['price'])
df['discounted_price'] = clean_price(df['discounted_price'])

# ── Clean review_count ────────────────────────────────────────────────
df['review_count'] = (df['review_count']
                      .astype(str)
                      .str.replace(',', '', regex=False))
df['review_count'] = pd.to_numeric(
    df['review_count'], errors='coerce').fillna(0).astype(int)

# ── Clean rating ──────────────────────────────────────────────────────
df['rating'] = (df['rating']
                .astype(str)
                .str.extract(r'(\d+\.?\d*)')[0]
                .astype(float))
df['rating'] = df['rating'].clip(1.0, 5.0).fillna(3.5)

# ── Drop rows with missing or zero price ─────────────────────────────
before = len(df)
df = df[df['price'].notna() & (df['price'] > 0)]
print(f"Dropped {before - len(df)} rows with bad price")

# ── Remove duplicates ─────────────────────────────────────────────────
before = len(df)
df.drop_duplicates(subset=['product_name'], inplace=True)
print(f"Dropped {before - len(df)} duplicate rows")

# ── Infer category from product name ─────────────────────────────────
def infer_category(name):
    if not isinstance(name, str):
        return 'Accessories'
    name = name.lower()
    if any(x in name for x in ['phone', 'mobile', 'redmi', 'oneplus',
                                 'samsung galaxy', 'realme', 'poco',
                                 'vivo', 'oppo', 'iqoo', 'nothing phone',
                                 'narzo', 'nord', 'iphone', 'lava yuva',
                                 '5g', '4g ram']):
        return 'Mobiles'
    elif any(x in name for x in ['laptop', 'notebook', 'macbook',
                                   'chromebook', 'vivobook', 'ideapad',
                                   'thinkpad', 'zenbook']):
        return 'Laptops'
    elif any(x in name for x in ['earphone', 'earbuds', 'headphone',
                                   'airdopes', 'airpods', 'buds',
                                   'neckband', 'in ear', 'over ear',
                                   'on ear', 'bullets', 'rockerz']):
        return 'Headphones'
    elif any(x in name for x in ['watch', 'smartwatch', 'smart watch',
                                   'fitness band', 'fitness tracker',
                                   'fire-boltt', 'noise colorfit',
                                   'amazfit', 'fastrack reflex']):
        return 'Smartwatches'
    elif any(x in name for x in ['tablet', 'ipad', 'tab ']):
        return 'Tablets'
    else:
        return 'Accessories'

df['category'] = df['product_name'].apply(infer_category)
print("\nCategory distribution:")
print(df['category'].value_counts())

# ── Calculate discount percentage ────────────────────────────────────
df['discount_pct'] = np.where(
    df['price'] > 0,
    ((df['price'] - df['discounted_price']) / df['price'] * 100).round(1),
    0
).clip(0, 90)

# Use discounted price as final selling price
df['price'] = df['discounted_price'].fillna(df['price'])
df.drop(columns=['discounted_price'], inplace=True)

# ── Drop rows where final price is still null or zero ─────────────────
before = len(df)
df = df[df['price'].notna() & (df['price'] > 0)]
print(f"Dropped {before - len(df)} more rows after price fix")

# ── Generate synthetic columns ────────────────────────────────────────
np.random.seed(42)
df['cost_price'] = (
    df['price'] * np.random.uniform(0.45, 0.65, len(df))
).round(2)

df['stock_quantity'] = np.random.randint(10, 500, len(df))

low_stock_idx = df.sample(frac=0.08, random_state=42).index
df.loc[low_stock_idx, 'stock_quantity'] = np.random.randint(
    0, 10, len(low_stock_idx))

df['is_active'] = np.random.choice(
    [True, False], len(df), p=[0.95, 0.05])

# ── Add product_id ────────────────────────────────────────────────────
df.reset_index(drop=True, inplace=True)
df.insert(0, 'product_id', df.index + 1)

# ── Final column order ────────────────────────────────────────────────
df = df[['product_id', 'product_name', 'brand', 'category',
         'price', 'cost_price', 'discount_pct',
         'rating', 'review_count', 'stock_quantity', 'is_active']]

# ── Save ──────────────────────────────────────────────────────────────
os.makedirs('data/processed', exist_ok=True)
df.to_csv('data/processed/products_clean.csv', index=False)

print(f"\nFinal clean rows: {len(df)}")
print(f"Unique brands: {df['brand'].nunique()}")
print(f"\nTop 30 brands:")
print(df['brand'].value_counts().head(30).to_string())
print(f"\nSample rows:")
print(df[['product_id', 'product_name', 'brand', 'category',
          'price', 'rating']].head(10).to_string())