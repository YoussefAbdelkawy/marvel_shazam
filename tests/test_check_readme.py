from tools.check_readme import problems


def test_flags_mojibake_missing_links_and_drifted_numbers(tmp_path):
    (tmp_path / "facts.json").write_text('{"top5": "99.3 %"}', encoding="utf-8")
    r = tmp_path / "README.md"
    r.write_text("5â€“15 s ![x](nope.png) top-5 99.1 %\n", encoding="utf-8")
    p = problems(r, tmp_path / "facts.json")
    assert any("mojibake" in x for x in p) and any("nope.png" in x for x in p) and any("top5" in x for x in p)


def test_clean_readme_passes(tmp_path):
    (tmp_path / "facts.json").write_text('{"top5": "99.3 %"}', encoding="utf-8")
    (tmp_path / "a.png").write_bytes(b"")
    r = tmp_path / "README.md"
    r.write_text("5–15 s − 0.5 × ![x](a.png) [web](https://x.y) top-5 99.3 %\n", encoding="utf-8")
    assert problems(r, tmp_path / "facts.json") == []
