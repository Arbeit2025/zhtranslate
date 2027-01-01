import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "index.html"


def test_bilingual_export_button_is_wired():
    html = TEMPLATE.read_text(encoding="utf-8")
    assert 'id="bilingual" disabled' in html
    assert "二言語HTMLを保存" in html
    assert "$('bilingual').disabled = false" in html
    assert "$('bilingual').disabled = true" in html
    assert "buildBilingualHtml(lastResult)" in html
    assert "zhtranslate-bilingual-" in html


def test_bilingual_export_is_single_offline_html_and_escapes_text():
    node = shutil.which("node")
    if node is None:
        raise AssertionError("node is required to exercise the export builder")

    html = TEMPLATE.read_text(encoding="utf-8")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = """
const elements = {};
global.document = {
  getElementById(id) {
    if (!elements[id]) elements[id] = {disabled: false, value: '', textContent: '', innerHTML: '', className: ''};
    return elements[id];
  },
  createElement() { return {}; }
};
global.navigator = {clipboard: {writeText: async () => {}}};
""" + script + """
const exported = buildBilingualHtml({
  status: 'REVIEW',
  source_language: {label: '日本語'},
  target_language: {label: '简体中文'},
  document_checks: [{code: 'X<Y', message: '確認 & 注意'}],
  sentences: [{
    source: '<script>alert(1)</script> 原文',
    translation: '译文 <b>太字ではない</b>',
    backtranslation: '逆翻訳',
    roundtrip_similarity: 91,
    status: 'REVIEW',
    checks: [{code: 'CHECK', message: 'a & b'}]
  }]
});
process.stdout.write(exported);
"""
    result = subprocess.run(
        [node, "-e", harness],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    exported = result.stdout
    assert exported.startswith("<!doctype html>")
    assert "二言語" in exported
    assert "訳文のみ" in exported
    assert "原文のみ" in exported
    # Display switching must work without JavaScript (e.g. iOS QuickLook
    # previews do not run scripts): radio inputs + labels + CSS only.
    assert "<script" not in exported
    assert "addEventListener" not in exported
    for mode in ("bilingual", "translation", "source"):
        assert f'id="mode-{mode}"' in exported
        assert f'<label for="mode-{mode}">' in exported
    assert 'id="mode-bilingual" checked' in exported
    assert "#mode-translation:checked~main .source" in exported
    assert "#mode-source:checked~main .translation" in exported
    # Radios must precede <main> for the sibling selectors to apply.
    assert exported.index('id="mode-source"') < exported.index("<main>")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in exported
    assert "译文 &lt;b&gt;太字ではない&lt;/b&gt;" in exported
    assert "確認 &amp; 注意" in exported
    # A saved page must remain readable without network access.
    assert "http://" not in exported
    assert "https://" not in exported
    assert "<link" not in exported
    assert "<img" not in exported
