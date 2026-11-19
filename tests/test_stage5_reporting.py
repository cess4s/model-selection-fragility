"""Standalone Stage 5 reporting smoke and DOCX-safety tests (no raw dataset required)."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from stage5 import update_progress_docx, tr_float, tr_int  # noqa: E402

SOURCE = ROOT / 'reports/Proje_Ilerleme_Belgesi_Ilk_Dort_Asama.docx'


def control_table(doc):
    h = [p for p in doc.paragraphs if p.text.strip() == 'Aşama 5 Kontrolü']
    assert len(h) == 1
    return next(t for t in doc.tables if t._tbl is h[0]._p.getnext())


def other_stages(doc):
    """Keep every table outside Stage 5 unchanged, including Stage 7."""
    stage5 = [p for p in doc.paragraphs if p.text.startswith('Aşama 5 -')]
    stage6 = [p for p in doc.paragraphs if p.text.startswith('Aşama 6 -')]
    assert len(stage5) == len(stage6) == 1
    body = list(doc.element.body)
    start = body.index(stage5[0]._p)
    end = body.index(stage6[0]._p)
    return [
        table._tbl.xml for table in doc.tables
        if not start < body.index(table._tbl) < end
    ]


class WordReportingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'test.docx'
        shutil.copy2(SOURCE, self.path)

    def test_basic_content_and_other_stages_unchanged(self):
        before_doc = Document(self.path)
        before = other_stages(before_doc)
        update_progress_docx(self.path)
        after_doc = Document(self.path)
        self.assertEqual(before, other_stages(after_doc))
        ctrl = control_table(after_doc)
        rows = {r.cells[0].text.strip(): r.cells[1].text for r in ctrl.rows[1:]}
        self.assertIn('420.768', rows['En önemli kanıt'])
        self.assertIn('16.831', rows['Açık kalan karar'])
        profile = next(
            t for t in after_doc.tables if len(t.columns) == 2
            and t.cell(0, 0).text.strip() == 'Özellik'
        )
        self.assertIn('17.152', '\n'.join(c.text for r in profile.rows for c in r.cells))

    def test_inserted_table(self):
        d = Document(self.path)
        t = d.add_table(rows=1, cols=2)
        t.cell(0, 0).text = 'EK TABLO'
        d.tables[0]._tbl.addprevious(t._tbl)
        d.save(self.path)
        update_progress_docx(self.path)
        self.assertEqual(Document(self.path).tables[0].cell(0, 0).text, 'EK TABLO')

    def test_missing_label_is_non_destructive(self):
        d = Document(self.path)
        profile = next(t for t in d.tables if len(t.columns) == 2 and t.cell(0, 0).text.strip() == 'Özellik')
        cell = next(r.cells[0] for r in profile.rows if r.cells[0].text.strip() == 'Örnek sayısı')
        cell.text = 'BOZUK ETİKET'
        d.save(self.path)
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            update_progress_docx(self.path)
        self.assertEqual(before, hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_duplicate_table_is_non_destructive(self):
        d = Document(self.path)
        profile = next(t for t in d.tables if len(t.columns) == 2 and t.cell(0, 0).text.strip() == 'Özellik')
        profile._tbl.addnext(deepcopy(profile._tbl))
        d.save(self.path)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            update_progress_docx(self.path)
        self.assertEqual(before, self.path.read_bytes())

    def test_missing_control_field_is_non_destructive(self):
        d = Document(self.path)
        ctrl = control_table(d)
        row = next(r for r in ctrl.rows if r.cells[0].text.strip() == 'Açık kalan karar')
        row.cells[0].text = 'HATALI ALAN'
        d.save(self.path)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            update_progress_docx(self.path)
        self.assertEqual(before, self.path.read_bytes())

    def test_missing_target_raises(self):
        with self.assertRaises(FileNotFoundError):
            update_progress_docx(Path(self.tmp.name) / 'missing.docx')

    def test_localized_format(self):
        self.assertEqual(tr_int(16831), '16.831')
        self.assertEqual(tr_float(0.9511, 3), '0,951')


if __name__ == '__main__':
    unittest.main(verbosity=2)
