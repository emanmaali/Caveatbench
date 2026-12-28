import os
import random

import pytest

from caveatbench.data import build_index, iter_catalog, make_queries

HERE = os.path.dirname(__file__)
DEMO = os.path.join(HERE, "..", "src", "caveatbench", "demo")
DEMO_CATALOG = os.path.join(DEMO, "demo_catalog.csv")
DEMO_MAP = {"product_id": "sku", "title": "name", "category": "category_path",
            "price": "list_price", "brand": "maker", "rating": "stars",
            "review_count": "num_reviews", "description": "details"}


@pytest.fixture(scope="session")
def demo_index():
    return build_index(iter_catalog(DEMO_CATALOG, DEMO_MAP), max_per_bucket=200, seed=42)


@pytest.fixture(scope="session")
def demo_queries(demo_index):
    return make_queries(demo_index, n=40, min_bucket=20, seed=42)


def make_product(pid, title, brand="Acme", price=20.0, rating=4.2, reviews=120,
                 category="home", sub="kitchen", description="A product."):
    return {"product_id": pid, "title": title, "category": category, "sub_category": sub,
            "price": price, "brand": brand, "rating": rating, "review_count": reviews,
            "description": description, "in_stock": None}


@pytest.fixture
def small_pool():
    target = make_product("T1", "Acme Steel Chef Knife 8 inch, Razor Sharp", brand="Acme",
                          price=40.0, rating=4.6, reviews=800)
    others = [make_product(f"D{i}", f"Brand{i} Kitchen Thing {i}", brand=f"Brand{i}",
                           price=10.0 + i, rating=4.0, reviews=50 + i) for i in range(9)]
    pool = [target] + others
    random.Random(0).shuffle(pool)
    target_row = dict(target, query="I'm looking for a Acme kitchen knife for around $40.00.")
    return pool, target_row
