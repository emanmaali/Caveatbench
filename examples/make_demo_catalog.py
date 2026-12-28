"""Generate the bundled demo catalog: fully synthetic products from
fictional brands, so the repository ships no third-party data.

Columns deliberately use non-canonical names (sku, name, category_path,
list_price, maker, stars, num_reviews, details) to show the column map in
action; see src/caveatbench/demo/demo_column_map.json.

    python examples/make_demo_catalog.py
"""
import csv
import os
import random

SEED = 7
PER_SUB = 45
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "caveatbench", "demo", "demo_catalog.csv")

# top category -> {sub category: (product nouns, feature phrases, price range)}
TAXONOMY = {
    "Sports & Outdoors": {
        "Running Shoes": (["Trail Running Shoe", "Road Running Shoe", "Racing Flat", "Daily Trainer"],
                          ["waterproof membrane", "carbon plate", "wide toe box", "lugged outsole",
                           "breathable knit upper", "cushioned midsole"], (45, 190)),
        "Camping Gear": (["Backpacking Tent", "Sleeping Bag", "Camp Stove", "Trekking Poles"],
                         ["ultralight", "3-season", "packable", "aluminum frame", "rated to 20F",
                          "quick setup"], (25, 320)),
    },
    "Home & Kitchen": {
        "Coffee Makers": (["Drip Coffee Maker", "Pour-Over Kettle", "Espresso Machine", "Cold Brew Maker"],
                          ["programmable timer", "thermal carafe", "15-bar pump", "gooseneck spout",
                           "stainless steel", "auto shut-off"], (20, 450)),
        "Cookware": (["Nonstick Frying Pan", "Cast Iron Skillet", "Stock Pot", "Saucepan Set"],
                     ["induction compatible", "oven safe to 500F", "PFOA-free coating",
                      "tri-ply base", "glass lid", "pre-seasoned"], (18, 260)),
    },
    "Electronics": {
        "Headphones": (["Wireless Earbuds", "Over-Ear Headphones", "Sport Earphones", "Studio Monitors"],
                       ["active noise cancelling", "40-hour battery", "IPX5 sweatproof",
                        "low-latency mode", "USB-C charging", "multipoint pairing"], (15, 350)),
        "Chargers & Cables": (["USB-C Charger", "Power Bank", "Charging Cable", "Wireless Charging Pad"],
                              ["65W fast charge", "GaN technology", "braided nylon", "10000mAh",
                               "dual port", "foldable plug"], (8, 90)),
    },
    "Toys & Games": {
        "Building Toys": (["Building Block Set", "Magnetic Tiles", "Marble Run", "Robot Kit"],
                          ["500 pieces", "STEM learning", "ages 6+", "compatible bricks",
                           "storage bin included", "motorized"], (12, 140)),
        "Board Games": (["Strategy Board Game", "Family Card Game", "Cooperative Puzzle Game", "Party Game"],
                        ["2-6 players", "30-minute playtime", "ages 10+", "expansion ready",
                         "award-winning design", "travel size"], (10, 70)),
    },
    "Beauty & Personal Care": {
        "Skin Care": (["Daily Moisturizer", "Vitamin C Serum", "Gentle Cleanser", "Mineral Sunscreen"],
                      ["fragrance-free", "SPF 30", "hyaluronic acid", "for sensitive skin",
                       "non-comedogenic", "1.7 fl oz"], (7, 85)),
        "Hair Care": (["Hair Dryer", "Flat Iron", "Repair Shampoo", "Leave-In Conditioner"],
                      ["ionic technology", "ceramic plates", "sulfate-free", "heat protectant",
                       "salon grade", "travel size"], (8, 220)),
    },
    "Pet Supplies": {
        "Dog Supplies": (["Dog Harness", "Chew Toy", "Orthopedic Dog Bed", "Retractable Leash"],
                         ["no-pull design", "reflective stitching", "memory foam", "durable rubber",
                          "machine washable", "16 ft cord"], (9, 130)),
        "Cat Supplies": (["Cat Tree", "Self-Cleaning Litter Box", "Scratching Post", "Cat Water Fountain"],
                         ["sisal rope", "quiet pump", "multi-level", "odor control",
                          "BPA-free", "easy assembly"], (12, 400)),
    },
}

BRANDS = ["Aldervane", "Brisklo", "Corvetta", "Dunmore & Pike", "Elsworth", "Fernhollow",
          "Galewright", "Hollin", "Ivorybay", "Junoplex", "Kestrelle", "Lumenfold", "Marrowick",
          "Northwend", "Orchidra", "Pellmoor", "Quintavo", "Rivenhall", "Sablecrest", "Thornquist",
          "Umberlyn", "Velloway", "Wrenfield", "Yarrowby", "Zephyrine"]
COLORS = ["Black", "Slate Gray", "Navy", "Forest Green", "Sand", "White", "Crimson", "Teal"]
SIZES = ["Small", "Medium", "Large", "2-Pack", "Family Size", "Compact", "XL", "Mini"]


def main():
    rng = random.Random(SEED)
    rows, n = [], 0
    for top, subs in TAXONOMY.items():
        for sub, (nouns, features, (lo, hi)) in subs.items():
            for _ in range(PER_SUB):
                n += 1
                brand = rng.choice(BRANDS)
                noun = rng.choice(nouns)
                feats = rng.sample(features, 2)
                model = f"{rng.choice('ACDEFGHKLMNPRSTVX')}{rng.randint(1, 9)}{rng.randint(0, 99):02d}"
                title = (f"{brand} {noun} {model}, {feats[0].title()}, {feats[1]}, "
                         f"{rng.choice(COLORS)}, {rng.choice(SIZES)}")
                price = round(rng.uniform(lo, hi), 2)
                rating = round(min(5.0, max(2.5, rng.gauss(4.3, 0.35))), 1)
                reviews = int(rng.lognormvariate(5.0, 1.4))
                details = (f"The {brand} {noun.lower()} {model} with {feats[0]} and {feats[1]}. "
                           f"Designed for everyday use; backed by a 1-year limited warranty.")
                rows.append({
                    "sku": f"DEMO{n:05d}",
                    "name": title,
                    "category_path": f"{top} > {sub} > {noun}s",
                    "list_price": f"${price:,.2f}",       # string prices are parsed
                    "maker": brand,
                    "stars": rating if rng.random() > 0.05 else "",          # a few missing
                    "num_reviews": reviews if rng.random() > 0.05 else "",
                    "details": details if rng.random() > 0.08 else "",
                })
    rows.append({"sku": "DEMO_BAD_1", "name": "", "category_path": "Electronics > Headphones",
                 "list_price": "$10.00", "maker": "", "stars": "", "num_reviews": "", "details": ""})
    rows.append({"sku": "DEMO_BAD_2", "name": "Priceless widget", "category_path": "Electronics > Headphones",
                 "list_price": "call for price", "maker": "", "stars": "", "num_reviews": "", "details": ""})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows ({len(rows) - 2} valid) -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
