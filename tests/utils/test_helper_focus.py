import pytest
import tempfile
import os
from src.utils.helper import input_sanitize, allowed_file, load_document

def test_input_sanitize_basic():
    s = "  Hello!! @@## -- there...  "
    out = input_sanitize(s)
    assert '  ' not in out
    assert '@' not in out

def test_allowed_file():
    assert allowed_file('a.pdf')
    assert allowed_file('b.docx')
    assert not allowed_file('c.exe')

def test_load_document_unsupported(tmp_path):
    f = tmp_path / "file.unknown"
    f.write_text('data')
    res = load_document(str(f))
    assert res == []
