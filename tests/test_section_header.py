import unittest

from table_excel import is_section_header


class SectionHeaderTests(unittest.TestCase):
    def test_requires_complete_heading(self):
        self.assertTrue(is_section_header("柱 状\n剖 面\n1:50"))
        for text in ("", "工作时间", "剖面", "柱状", "岩心长度"):
            self.assertFalse(is_section_header(text))
