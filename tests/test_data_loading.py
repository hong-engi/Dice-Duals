"""데이터 파일 로딩 스모크 테스트.

실행: python -m unittest discover -s tests
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cards import EnhancementEngine, load_cards  # noqa: E402


class DataLoadingFromOtherDirTest(unittest.TestCase):
    """다른 폴더에서 실행해도 저장소의 JSON을 읽어야 한다."""

    def setUp(self):
        self._old_cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._old_cwd)
        self._tmp.cleanup()

    def test_engine_loads_card_definitions(self):
        engine = EnhancementEngine.load("card_definitions.json")
        self.assertIsNotNone(engine)

    def test_load_cards_reads_repo_file_without_writing_cwd(self):
        cards = load_cards("cards.json")
        self.assertTrue(cards)
        self.assertEqual({c.type for c in cards} & {"attack", "defense"}, {c.type for c in cards})
        self.assertFalse(Path("cards.json").exists(), "현재 폴더에 기본 cards.json을 새로 만들면 안 됨")


if __name__ == "__main__":
    unittest.main()
