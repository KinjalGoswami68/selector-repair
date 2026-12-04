"""Shared test helpers: a small fake SWDE site generated on the fly (one template, 10 pages)."""

from pathlib import Path

import pytest

NAMES = ["Alpha Cam", "Beta Shot", "Gamma Pro", "Delta Zoom", "Echo Mini", "Fox Lens", "Golf Snap",
         "Hotel View", "India Pix", "Juliet One"]
BRANDS = ["Canon", "Nikon", "Sony", "Kodak", "Fuji", "Pentax", "Olympus", "Leica", "Casio", "Ricoh"]
NAMES += [f"Kilo {i}" for i in range(10, 16)]
BRANDS += ["Sigma", "Minolta", "Polaroid", "Vivitar", "Konica", "Yashica"]
N_PAGES = 16


def page_html(i: int) -> str:
    price = f"${100 + 7 * i}.{i}9"
    return f"""<!DOCTYPE html><html><head><title>Shop</title></head><body>
<div id="main"><div class="nav"><a href="/">Home</a> <a href="/c">Cameras</a></div>
<div class="product"><h1 class="title">{NAMES[i]}</h1>
<table class="specs"><tr><td class="lbl">Price:</td><td class="price" itemprop="price">{price}</td></tr>
<tr><td class="lbl">Brand:</td><td class="brand">{BRANDS[i]}</td></tr>
<tr><td class="lbl">Stock:</td><td class="stock">In stock</td></tr></table>
<p class="desc">A compact camera with a good lens and long battery life for travel.</p>
<ul class="related"><li><a href="/x">Tripod</a></li><li><a href="/y">Bag</a></li><li><a href="/z">Card</a></li></ul>
</div><div class="footer">Copyright 2011 Shop Inc.</div></div></body></html>"""


def write_site(root: Path, n: int = N_PAGES) -> Path:
    pages_dir = root / "camera" / f"camera-synth({n})"
    gt_dir = root / "groundtruth" / "camera"
    pages_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    for i in range(n):
        (pages_dir / f"{i:04d}.htm").write_text(f'<base href="http://synth.example/{i}"/>\n' + page_html(i),
                                                 encoding="utf-8")
    for fld, vals in (("price", [f"${100 + 7 * i}.{i}9" for i in range(n)]), ("brand", BRANDS[:n]),
                      ("model", NAMES[:n])):
        lines = [f"camera\tsynth\t{fld}", f"{n}\t{n}\t0\t0"] + [f"{i:04d}\t1\t{v}" for i, v in enumerate(vals)]
        (gt_dir / f"camera-synth-{fld}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def synth_root(tmp_path):
    return write_site(tmp_path / "swde")


@pytest.fixture
def weights():
    import json
    w = json.loads((Path(__file__).resolve().parent.parent / "configs" / "change_weights.json").read_text(encoding="utf-8"))
    return w
