from pathlib import Path

import pytest

from drift.swde import (
    clean_value, decode, find_sites, iter_pages, read_groundtruth, read_page, site_stats, split_header, text_match_counts,
)

FIX = Path(__file__).parent / "fixtures" / "swde"
REAL_SAMPLE = Path(__file__).resolve().parent.parent / "data" / "raw" / "swde_meta" / "sample" / "0000.htm"


def test_find_sites_discovers_pages_and_groundtruth():
    sites = find_sites(FIX)
    assert set(sites) == {("camera", "shopa"), ("book", "readr")}
    assert sites[("camera", "shopa")]["pages_dir"].name == "camera-shopa(3)"
    assert set(sites[("camera", "shopa")]["groundtruth"]) == {"model", "price"}


def test_iter_pages_yields_five_tuples_with_values():
    pages = list(iter_pages(FIX))
    assert len(pages) == 5
    vertical, site, page_id, html, fields = pages[2]          # sorted: book first, then camera
    assert (vertical, site, page_id) == ("camera", "shopa", "0000")
    assert fields == {"model": ["Canon A1"], "price": ["$179.00"]}
    assert html.startswith("<!DOCTYPE html>")                # <base> header and BOM removed
    assert "﻿" not in html and "<base" not in html


def test_null_and_multiple_values():
    pages = {(p.site, p.page_id): p for p in iter_pages(FIX)}
    assert pages[("shopa", "0002")].fields["price"] == []                   # <NULL>
    assert pages[("readr", "0000")].fields["author"] == ["Ann Lee", "Bo Chan"]


def test_hindi_survives_loading():
    page = next(p for p in iter_pages(FIX, sites={"readr"}) if p.page_id == "0000")
    assert page.fields["title"] == ["गोदान"]
    assert "गोदान" in page.html


def test_cp1252_page_without_header_is_decoded():
    url, html, enc = read_page(FIX / "camera" / "camera-shopa(3)" / "0002.htm")
    assert (url, enc) == (None, "cp1252")
    assert "Café Cam" in html


def test_decode_and_split_header_directly():
    assert decode(b"\xef\xbb\xbfhi") == ("hi", "utf-8")
    assert decode(b"caf\xe9") == ("café", "cp1252")
    assert split_header('<base href="http://x.example/a"/>\n\n<html></html>') == ("http://x.example/a", "<html></html>")
    assert split_header("<html></html>") == (None, "<html></html>")


def test_filters_and_max_pages():
    assert {p.vertical for p in iter_pages(FIX, verticals={"book"})} == {"book"}
    assert len(list(iter_pages(FIX, max_pages_per_site=1))) == 2


def test_groundtruth_header_mismatch_raises(tmp_path):
    bad = tmp_path / "camera-shopa-price.txt"
    bad.write_text("camera\tOTHER\tprice\n1\t1\t1\t1\n0000\t1\t$1\n", encoding="utf-8")
    assert read_groundtruth(bad)[1] == "OTHER"
    info = {"pages_dir": FIX / "camera" / "camera-shopa(3)", "groundtruth": {"price": bad}}
    from drift.swde import iter_site
    with pytest.raises(ValueError):
        list(iter_site("camera", "shopa", info))


def test_text_match_counts_literal_vs_innermost():
    html = "<div><span>$5</span></div><p>$5</p><p>x $5</p>"
    assert text_match_counts(html, ["$5", "missing"]) == {"$5": (3, 2), "missing": (0, 0)}


def test_site_stats_numbers_on_fixture():
    sites = find_sites(FIX)
    cam = site_stats("camera", "shopa", sites[("camera", "shopa")])
    assert cam["pages"] == 3
    assert cam["encodings"] == {"utf-8": 2, "cp1252": 1}
    assert cam["pages_without_header"] == 1
    assert cam["fields"]["model"] == {
        "pages_with_value": 3, "multi_value_skipped": 0, "pages_used": 3, "present": 3,
        "unique_innermost": 3, "unique_literal": 2, "values_total": 3, "values_decoded": 0,
        "yield_innermost": 1.0, "yield_literal": 0.6667}
    assert cam["fields"]["price"] == {
        "pages_with_value": 2, "multi_value_skipped": 0, "pages_used": 2, "present": 2,
        "unique_innermost": 1, "unique_literal": 0, "values_total": 2, "values_decoded": 0,
        "yield_innermost": 0.5, "yield_literal": 0.0}


def test_multi_value_pages_are_skipped_and_counted():
    book = site_stats("book", "readr", find_sites(FIX)[("book", "readr")])
    author = book["fields"]["author"]
    # page 0000 has two authors -> skipped; page 0001's single author is not on the page
    assert (author["pages_with_value"], author["multi_value_skipped"], author["pages_used"]) == (2, 1, 1)
    assert (author["present"], author["unique_innermost"], author["yield_innermost"]) == (0, 0, 0.0)


def test_html_codes_in_groundtruth_are_decoded_and_counted():
    assert clean_value("Tom &amp; Jerry") == "Tom & Jerry"
    assert clean_value(" A&nbsp;B ") == "A B"
    page = next(p for p in iter_pages(FIX, sites={"readr"}) if p.page_id == "0001")
    assert page.fields["title"] == ["Tom & Jerry"]
    title = site_stats("book", "readr", find_sites(FIX)[("book", "readr")])["fields"]["title"]
    assert (title["values_total"], title["values_decoded"]) == (2, 1)
    assert title["yield_innermost"] == 1.0     # without decoding, "Tom &amp; Jerry" would never match


@pytest.mark.skipif(not REAL_SAMPLE.exists(), reason="real SWDE sample page not downloaded")
def test_real_swde_sample_page():
    url, html, enc = read_page(REAL_SAMPLE)
    assert url.startswith("http://www.buy.com/prod/canon-powershot-sx130")
    assert enc == "utf-8"
    assert text_match_counts(html, ["$179.00"]) == {"$179.00": (7, 5)}
