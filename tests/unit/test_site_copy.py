"""Static copy guards for the GEPA graduation labels on the marketing site."""
from __future__ import annotations

from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "demo" / "site"


def _read(name: str) -> str:
    return (SITE / name).read_text(encoding="utf-8")


def test_site_has_no_experimental_gepa_labels():
    for path in sorted(SITE.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        assert "Experimental:" not in text, path.name
        assert ">Experimental<" not in text, path.name


def test_trials_page_uses_opt_in_contract():
    text = _read("trials.html")
    assert "Opt-in: traces feeding prompt optimization." in text
    assert "never auto-applied" in text.lower()


def test_compare_page_uses_supported_opt_in_copy():
    text = _read("compare.html")
    assert '<span class="c-yes">Yes</span> (opt-in, human-reviewed CPE-GEPA suggestions)' in text


def test_every_page_links_to_trials():
    for path in sorted(SITE.glob("*.html")):
        assert "trials.html" in path.read_text(encoding="utf-8"), path.name


def test_site_readme_constraint_uses_opt_in_copy():
    text = _read("README.md")
    assert "opt-in and human-reviewed" in text
    assert "**experimental**" not in text.lower()
