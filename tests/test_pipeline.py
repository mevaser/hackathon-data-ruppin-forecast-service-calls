import unittest
from io import StringIO
import pandas as pd
from forecast.data import read, synthetic, daily
from forecast.evaluate import evaluate, CUT


class PipelineTests(unittest.TestCase):
    def test_schema(self):
        header = "תאריך פתיחה,שעת פתיחה,נושא,נושא משנה,תאריך סגירה,extra\n"
        d = read(StringIO(header + "01/02/2024,10:00,A,B,,private"))
        self.assertEqual(list(d), ["start", "end", "topic", "sub"])
        with self.assertRaises(ValueError):
            read(StringIO(header + "01/02/2024,10:00,A,B,01/02/2024 09:30,x"))

    def test_unseen_topic(self):
        d = synthetic()
        with self.assertRaises(ValueError):
            daily(d, ["roads"], pd.date_range("2024-01-01", "2025-02-28"))

    def test_test_outcomes_cannot_change_selection(self):
        d = synthetic()
        a = evaluate(d, 4)
        d.loc[d.start >= CUT, "end"] = pd.NaT
        b = evaluate(d, 4)
        self.assertEqual(a["validation"], b["validation"])
        self.assertEqual(a["selected"], b["selected"])
        self.assertNotEqual(a["closure"]["raw"], b["closure"]["raw"])
