import sys
import tempfile
import unittest
from datetime import datetime, date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import db
from analytics import build_daily_summary
from config import DEFAULT_CONFIG
from archive_station import backup
from research import calendar, report, associations, with_review_fields
from tracking import associate, confirmed


def box(x, name):
    return SimpleNamespace(x1=x, x2=x+50, y1=10, y2=60, custom_name=name, custom_conf=.85)


class Station(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.data.mkdir()
        self.path = self.data / "birdfeeder.db"
        self.now = datetime(2026,12,10,12)
        self.row = dict(visit_id=1,date="2026-12-10", start_time="10:00:00", end_time="10:00:15",
                        duration_sec=15,max_conf=.93,max_birds=2,brightness=90,species="Синица",
                        image_path="data/visits/bird/photos/test.jpg")
        db.insert_visit("bird", self.row, self.path)

    def test_track_pair_and_gap(self):
        tracks = []
        associate(tracks, self.now,[box(0,"A"),box(300,"B")])
        associate(tracks, self.now+timedelta(seconds=1),[box(299,"B"),box(10,"A")])
        associate(tracks, self.now+timedelta(seconds=5),[box(11,"A")])
        self.assertEqual(len(tracks),3)
        self.assertEqual([r[4] for r in confirmed(tracks)],["A","B"])
        db.insert_visit("bird",dict(self.row,tracks=confirmed(tracks)),self.path)
        self.assertEqual(len(db.research_data(db_path=self.path)[2]),2)
        self.assertEqual(db.count_visits("bird","2026-12-10",self.path),1)

    def test_edits_separate_and_reversible(self):
        db.review_visit("bird",1,"Лазоревка",self.path)
        v = db.fetch_visits_df("bird",self.path).iloc[0]
        self.assertEqual((v.species,v.model_species,v.reviewed),("Лазоревка","Синица",1))
        db.review_visit("bird",1,"",self.path)
        self.assertEqual(db.fetch_visits_df("bird",self.path).iloc[0].species,"")
        db.review_visit("bird",1,None,self.path)
        self.assertEqual(db.fetch_visits_df("bird",self.path).iloc[0].species,"Синица")
        db.clear_visits("bird",self.path)
        self.assertTrue(db.fetch_visits_df("bird",self.path).empty)

    def test_coverage_zero_visits_and_report(self):
        db.mark_minute("bird",self.now,self.path)
        db.mark_minute("bird",self.now,self.path)
        with db.db_session(self.path) as c:
            c.executemany("insert into coverage values ('bird', '2026-12-11',?)",[(n,) for n in range(1440)])
        db.add_experiment("2026-12-10 12:00","Смена","Овёс",10,"<script>alert(1)</script>",self.path)
        cov,events,_=db.research_data(db_path=self.path)
        v = db.fetch_visits_df("bird",self.path)
        self.assertEqual(len(cov),1441)
        cal=calendar(v,db.fetch_food_df(self.path),cov,DEFAULT_CONFIG,date(2026,12,12))
        self.assertEqual(cal.used.tolist(),[False,True,False])
        empty=v.iloc[:0]
        d=build_daily_summary(empty, DEFAULT_CONFIG, db.fetch_weather_df(self.path), ["2026-12-11"])
        self.assertEqual(d.visits_count.tolist(),[0])
        self.assertTrue(associations(d)["r Пирсона"].isna().all())
        html=report(d,empty,cal,events,"Минск")
        self.assertNotIn("<script>",html)
        self.assertIn("Овёс",html)

    def test_legacy_visits_in_report_and_journal(self):
        old = db.fetch_visits_df("bird", self.path).drop(columns=["reviewed","model_species","suggestion"])
        daily = build_daily_summary(old, DEFAULT_CONFIG, db.fetch_weather_df(self.path))
        cov, events, _ = db.research_data(db_path=self.path)
        cal = calendar(old, db.fetch_food_df(self.path), cov, DEFAULT_CONFIG, date(2026,12,11))
        html = report(daily, old, cal, events, "Минск")
        self.assertIn("вручную проверили для 0 эпизодов", html)
        self.assertNotIn("reviewed", old)
        normalized = with_review_fields(old)
        self.assertEqual(normalized.model_species.tolist(), ["Синица"])
        self.assertEqual(normalized.suggestion.tolist(), [""])
        self.assertFalse(normalized.reviewed.any())
        empty = with_review_fields(old.iloc[:0])
        self.assertTrue({"suggestion","reviewed","model_species"}.issubset(empty.columns))

    def test_partial_review_fields_preserve_manual_edits(self):
        db.review_visit("bird", 1, "Воробей", self.path)
        visits = db.fetch_visits_df("bird", self.path).drop(columns="suggestion")
        row = with_review_fields(visits).iloc[0]
        self.assertEqual((row.species, row.model_species, row.reviewed), ("Воробей", "Синица", 1))

    def test_archive(self):
        path = self.data.parent/self.row["image_path"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test")
        dest=backup(self.data)
        self.assertEqual(backup(self.data),dest)
        self.assertTrue((dest/"manifest.json").exists())
        self.assertEqual((self.data/"backups/photos/bird/photos/test.jpg").read_bytes(),b"test")
        self.assertEqual(db.count_visits("bird","2026-12-10",dest/"birdfeeder.db"),1)

    def test_suggestion_only_after_review(self):
        db.insert_visit("bird",dict(self.row,species="",suggestion="Лазоревка"),self.path)
        before=db.fetch_visits_df("bird",self.path).iloc[0]
        self.assertEqual((before.species,before.suggestion),("","Лазоревка"))
        db.review_visit("bird",1,"Лазоревка",self.path)
        self.assertEqual(db.fetch_visits_df("bird",self.path).iloc[0].species,"Лазоревка")
        self.assertEqual(db.fetch_visits_after("bird",0,db_path=self.path)[0]["species"],"")

    def test_hawfinch_is_only_a_suggestion(self):
        import monitor as m
        import numpy as np
        from species_guide import species_to_slug

        self.assertIn("Дубонос", DEFAULT_CONFIG["custom_classes"]["bird"])
        self.assertEqual(species_to_slug("Дубонос"), "hawfinch")
        det = m.Detection(0, 0, 48, 48, .9, 0, "bird", True)
        model = MagicMock()
        model.predict.return_value = [SimpleNamespace(probs=SimpleNamespace(top1=1, top1conf=np.float32(.99)))]
        m.classify_target_detections(model, {"1": "Дубонос"}, np.zeros((48,48,3), dtype=np.uint8), [det])
        self.assertEqual(det.custom_name, "Дубонос?")
        species, suggestion = m.split_species_vote(det.custom_name)
        self.assertEqual((species, suggestion), ("", "Дубонос"))
        self.assertEqual(m.split_species_vote("Лазоревка?"), ("", "Лазоревка"))
        self.assertEqual(m.split_species_vote("Воробей"), ("Воробей", ""))
        db.insert_visit("bird", dict(self.row, species=species, suggestion=suggestion), self.path)
        self.assertEqual(db.fetch_visits_df("bird", self.path).iloc[0].species, "")
        db.review_visit("bird", 1, "Дубонос", self.path)
        self.assertEqual(db.fetch_visits_df("bird", self.path).iloc[0].species, "Дубонос")

    def test_usb_retry(self):
        import monitor as m
        class Finish(Exception):
            pass
        bad, good = MagicMock(), MagicMock()
        bad.read.return_value=(False,None)
        good.read.side_effect=Finish
        status = self.data / "status.json"
        with patch.object(m,"LIVE_STATUS_PATH",status), patch.object(m,"load_config",return_value=DEFAULT_CONFIG), \
             patch.object(m,"load_detector",return_value=(None,"cpu","test")), patch.object(m,"daily_backup"), \
             patch.object(m,"load_custom_classifier",return_value=(None,{})), patch.object(m,"ensure_dirs"), \
             patch.object(m,"AsyncYoloWorker"), patch.object(m,"start_mjpeg_server"), patch.object(m,"atomic_write_json") as send, \
             patch.object(m,"next_visit_id",return_value=1), patch.object(m,"count_visits",return_value=8), \
             patch.object(m.cv2,"VideoCapture",side_effect=[bad,good]), patch.object(m.time,"sleep"), \
             patch.object(sys,"argv",["test","--ignore-schedule"]):
            with self.assertRaises(Finish):
                m.main()
        bad.release.assert_called_once()
        good.read.assert_called_once()
        self.assertEqual(send.call_args_list[0].args[1]["state"],"reconnecting")
        self.assertEqual(send.call_args_list[0].args[1]["today_visits"],8)

    def test_schedule_and_validation_split(self):
        from monitor import within_schedule
        from trainer import split_samples
        self.assertFalse(within_schedule(self.now,"08:00","12:00"))
        self.assertTrue(within_schedule(self.now,"07:30","18:00"))
        self.assertTrue(within_schedule(self.now,"20:00","13:00"))
        samples = [Path(f"crop_20261212_{s}_0.jpg") for s in ["080000","080002","150000","150002"]]
        a,b = split_samples(samples)
        self.assertEqual(len(b),2)
        self.assertFalse(set(a)&set(b))
        self.assertEqual(a[0].name[:15], a[1].name[:15])


if __name__ == "__main__":
    unittest.main()
