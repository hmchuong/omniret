from pathlib import Path


def test_src_does_not_reference_old_mmretrieval_tree():
    src = Path(__file__).resolve().parents[1] / "omniret"
    assert src.exists()
    bad = []
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "mmretrieval" in text or "from llava" in text or "import llava" in text:
            bad.append(path.relative_to(src).as_posix())
    assert bad == []
