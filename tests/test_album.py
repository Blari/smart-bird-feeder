import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visit_album import album_rows, period_label, visit_photo


class VisitAlbum(unittest.TestCase):
    def test_intervals_and_order(self):
        day = pd.DataFrame({
            "start_hour": [11., 10.5, 10.75, 10.25],
            "visit_id": [12, 10, 11, 9],
            "start_time": ["11:00:00", "10:30:00", "10:45:00", "10:15:00"],
        })
        self.assertEqual(period_label(21), "10:30–11:00")
        self.assertEqual(album_rows(day, 21).visit_id.tolist(), [10, 11])
        self.assertEqual(album_rows(day, -1).visit_id.tolist(), [9, 10, 11, 12])
        self.assertTrue(album_rows(day, 23).empty)
        self.assertTrue(album_rows(day.iloc[:0], -1).empty)

    def test_only_archived_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive = root / "visits"
            archive.mkdir()
            photo = archive / "bird.jpg"
            photo.touch()
            (root / "other.jpg").touch()
            (archive / "log.txt").touch()
            with patch("visit_album.ROOT_DIR", root), patch("visit_album.VISITS_DIR", archive):
                self.assertEqual(visit_photo("visits/bird.jpg"), photo)
                for path in ["", None, "visits/gone.jpg", "visits/../other.jpg", "visits/log.txt"]:
                    self.assertIsNone(visit_photo(path))
