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

# ── Stop words ────────────────────────────────────────────────────────
STOP_WORDS = {
    'pro', 'plus', 'lite', 'max', 'mini', 'air', 'neo', 'se', 'ce', 'gt',
    'note', '5g', '4g', 'usb', 'type', 'wifi', 'wi-fi', 'smart', 'ultra',
    'bluetooth', 'wireless', 'tempered', 'glass', 'screen', 'protector',
    'laptop', 'phone', 'mobile', 'watch', 'earbuds', 'earphone', 'headphone',
    'charger', 'adapter', 'cable', 'case', 'cover', 'stand', 'bag', 'backpack',
    'camera', 'ring', 'light', 'tripod', 'speaker', 'keyboard', 'mouse',
    'monitor', 'tablet', 'pad', 'hub', 'reader', 'card', 'power', 'bank',
    'led', 'rgb', 'hd', 'full', 'true', 'noise', 'dual', 'anc', 'tws',
    '1tb', '2tb', '512gb', '256gb', '128gb', '64gb', '32gb', '16gb',
    '8gb', '4gb', '2gb', 'gb', 'mb', 'mp', 'mah', 'watt', '20w', '45w', '65w',
    'spiral', 'portable', 'professional', 'compatible', 'original', 'shock',
    'proof', 'clear', 'back', 'hard', 'hybrid', 'armour', 'polyester'
}

# ── Extract brand (as-is, no case change) ────────────────────────────
def extract_brand(name):
    name = re.sub(r'[\(\[].*', '', name).strip()
    name = re.sub(r'[®™°]', '', name).strip()
    words = name.split()
    brand_words = []
    for word in words:
        if word.lower() in STOP_WORDS:
            break
        if re.match(r'^[A-Z0-9]*\d+[A-Z0-9]*$', word) and len(word) > 2:
            break
        if word.replace('.', '').isnumeric():
            break
        brand_words.append(word)
        if len(brand_words) == 3:
            break
    result = ' '.join(brand_words).strip()
    return result if result else 'Unknown'

df['brand'] = df['product_name'].apply(extract_brand)

# ── Known brand corrections ───────────────────────────────────────────
KNOWN_BRANDS = {
    'Oneplus':          'OnePlus',
    'Oneplus Nord':     'OnePlus',
    'Oneplus Bullets':  'OnePlus',
    'Realme':           'realme',
    'Realme Narzo':     'realme',
    'Boat':             'boAt',
    'Boat Airdopes':    'boAt',
    'Boat Rockerz':     'boAt',
    'DIGITEK':          'DIGITEK',
    'OpenTech':         'OpenTech',
    'HUMBLE':           'HUMBLE',
    'CP':               'CP PLUS',
    'Lava':             'Lava',
    'American':         'American Tourister',
    'PC':               'PC SQUARE',
    'Brand':            'Brand Conquer',
    'Fur':              'Fur Jaden',
    'Half':             'Half Moon',
    'Ant':              'Ant Esports',
    'LS':               'LS LAPSTER',
    'WOW':              'WOW IMAGINE',
    'Tough':            'Tough Lee',
    'Red':              'Red Lemon',
    'LINC':             'LINC Pentonic',
    'HomeMate':         'HomeMate',
    'SKY':              'SKY HUB',
}

df['brand'] = df['brand'].replace(KNOWN_BRANDS)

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
df['review_count'] = pd.to_numeric(df['review_count'], errors='coerce').fillna(0).astype(int)

# ── Clean rating ──────────────────────────────────────────────────────
df['rating'] = df['rating'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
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
    name = name.lower()
    if any(x in name for x in ['phone', 'mobile', 'redmi', 'oneplus', 'samsung galaxy',
                                 'realme', 'poco', 'vivo', 'oppo', 'iqoo', 'nothing phone',
                                 'narzo', 'nord', 'iphone']):
        return 'Mobiles'
    elif any(x in name for x in ['laptop', 'notebook', 'macbook', 'chromebook',
                                   'vivobook', 'ideapad', 'thinkpad', 'zenbook']):
        return 'Laptops'
    elif any(x in name for x in ['earphone', 'earbuds', 'headphone', 'airdopes',
                                   'airpods', 'buds', 'neckband', 'in ear', 'over ear',
                                   'on ear', 'bullets', 'rockerz']):
        return 'Headphones'
    elif any(x in name for x in ['watch', 'smartwatch', 'smart watch', 'fitness band',
                                   'fitness tracker', 'fire-boltt', 'noise colorfit',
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

# ── Generate synthetic columns ────────────────────────────────────────
np.random.seed(42)
df['cost_price'] = (df['price'] * np.random.uniform(0.45, 0.65, len(df))).round(2)
df['stock_quantity'] = np.random.randint(10, 500, len(df))

low_stock_idx = df.sample(frac=0.08, random_state=42).index
df.loc[low_stock_idx, 'stock_quantity'] = np.random.randint(0, 10, len(low_stock_idx))

df['is_active'] = np.random.choice([True, False], len(df), p=[0.95, 0.05])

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
print(df.head(5).to_string())