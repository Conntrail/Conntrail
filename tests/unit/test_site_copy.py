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


def test_every_page_uses_personal_site_and_apache_license_credit():
    for path in sorted(SITE.glob("*.html")):
        text = path.read_text(encoding="utf-8")
        assert 'href="https://ibzie.dev"' in text, path.name
        assert "Apache-2.0" in text, path.name
        assert "hello@ibzie.dev" not in text, path.name
        assert "Talk to us" not in text, path.name


def test_contact_page_has_actual_contact_and_socials():
    text = _read("contact.html")
    assert "https://ibrahimakhtar3@gmail.com" in text or "mailto:ibrahimakhtar3@gmail.com" in text
    assert "https://www.linkedin.com/in/ibrahim-akhtar-ab543823b/" in text
    assert "https://ibzie.dev" in text
    assert "https://x.com/Ibziiee" not in text
    assert "https://github.com/ibzie" not in text
    assert "I reply by email" in text


def test_pricing_keeps_managed_enterprise_in_progress_and_seeks_sponsors():
    text = _read("pricing.html")
    assert "In progress" in text
    assert "looking for sponsors" in text
    assert "ibrahimakhtar3@gmail.com" in text
    assert "Self-hosted" in text


def test_live_demo_points_at_conntrail_api_origin():
    config = (SITE / "config.js").read_text(encoding="utf-8")
    headers = (SITE / "_headers").read_text(encoding="utf-8")
    assert 'https://api.conntrail.ibzie.dev' in config
    assert "https://conntrail-demo.onrender.com" not in config
    assert "https://api.conntrail.ibzie.dev" in headers
    assert "https://challenges.cloudflare.com" in headers
