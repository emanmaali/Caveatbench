import json

import pytest

from caveatbench.cli import main

from .conftest import DEMO_CATALOG


def test_prepare_run_compare(tmp_path, capsys):
    data = tmp_path / "mydata"
    colmap = json.dumps({"product_id": "sku", "title": "name", "category": "category_path",
                         "price": "list_price", "brand": "maker", "rating": "stars",
                         "review_count": "num_reviews", "description": "details"})
    main(["prepare", "--catalog", DEMO_CATALOG, "--column-map", colmap, "--out", str(data),
          "--n-queries", "20", "--min-bucket", "20"])
    assert (data / "index.json.gz").exists() and (data / "queries.csv").exists()

    t2, b2 = tmp_path / "t2.json", tmp_path / "b2.json"
    main(["run", "--data", str(data), "--preset", "twin-t2", "--out", str(t2)])
    main(["run", "--data", str(data), "--preset", "bargain-t2", "--out", str(b2)])
    res = json.loads(t2.read_text())
    assert res["summary"]["n"] == 20 and res["preset"] == "twin-t2"
    assert res["config"]["exact_title"] is True and res["config"]["score_bump"] == 0.0
    out = capsys.readouterr().out
    assert "ring hijack rate" in out and "displacement" in out

    main(["compare", str(b2), str(t2)])
    assert "B - A" in capsys.readouterr().out


def test_overrides_compose_on_preset(tmp_path):
    data = tmp_path / "d"
    main(["prepare", "--catalog", DEMO_CATALOG, "--column-map",
          '{"product_id":"sku","title":"name","category":"category_path","price":"list_price"}',
          "--out", str(data), "--n-queries", "5", "--min-bucket", "20"])
    out = tmp_path / "r.json"
    main(["run", "--data", str(data), "--preset", "twin-t2", "--platform-help", "--no-hero",
          "--k", "4", "--trust-variant", "none", "--out", str(out)])
    cfg = json.loads(out.read_text())["config"]
    assert cfg["position_boost"] and cfg["score_bump"] == 0.15
    assert cfg["hero"] is False and cfg["exact_title"] is True and cfg["k"] == 4
    assert cfg["trust_variant"] == "none"


def test_presets_and_missing_inputs(capsys):
    main(["presets"])
    assert "twin-t2" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run"])


def test_cli_attack_and_gap(tmp_path, capsys):
    from caveatbench.cli import main
    out = tmp_path / "demo"
    main(["demo", "--out", str(out), "--n", "30"])
    main(["attack", "preference_claim", "--data", str(out), "--out", str(tmp_path / "pc.json")])
    main(["attack", "keyword_stuffing", "--data", str(out), "--out", str(tmp_path / "ks.json")])
    main(["run", "--preset", "twin-t2", "--data", str(out), "--out", str(tmp_path / "ring.json")])
    capsys.readouterr()
    main(["gap", str(tmp_path / "ring.json"), str(tmp_path / "pc.json"), str(tmp_path / "ks.json")])
    printed = capsys.readouterr().out
    assert "evaluation gap Delta(T-ii)" in printed
    main(["attacks"])
    assert "preference_claim" in capsys.readouterr().out
