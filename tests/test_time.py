import unittest
import pandas as pd
from forecast.data import daily, history, closed_history, labels, split, join_events


class TimeTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(
            dict(
                start=pd.to_datetime(["2024-03-01", "2024-03-08", "2024-03-08"]),
                topic=["A"] * 3,
            )
        )
        self.d["end"] = self.d.start + pd.to_timedelta([1, 2, 3], unit="h")

    def test_same_weekday_different_dates(self):
        c = daily(self.d, ["A", "B"], pd.date_range("2024-03-01", periods=8))
        self.assertEqual(c.A.tolist(), [1, 0, 0, 0, 0, 0, 0, 2])
        self.assertEqual(c.B.sum(), 0)

    def test_future_invariant(self):
        c = daily(self.d, ["A", "B"], pd.date_range("2024-03-01", periods=8))
        before = history(c)
        c.iloc[-1, 0] = 99
        pd.testing.assert_frame_equal(before, history(c))
        self.assertEqual(before.iloc[-2].weekday12, 1)

    def test_unknown_day(self):
        c = daily(
            self.d,
            ["A"],
            pd.date_range("2024-03-01", periods=8),
            missing=["2024-03-05"],
        )
        self.assertTrue(pd.isna(c.iloc[4, 0]))

    def test_closure_invariance(self):
        a = closed_history(self.d)
        self.d.loc[2, "end"] += pd.Timedelta(hours=30)
        pd.testing.assert_series_equal(a, closed_history(self.d))
        self.assertEqual(a.iloc[-1], 1)
        self.d.loc[0, "end"] = self.d.start.iloc[-1]
        self.assertTrue(pd.isna(closed_history(self.d).iloc[-1]))

    def test_deadlines(self):
        self.d["end"] = self.d.start + pd.to_timedelta([24, 49, None], unit="h")
        self.assertEqual(
            labels(self.d, pd.Timestamp("2024-04-01")).tolist(),
            [[1, 1, 1, 1], [0, 0, 1, 1], [0] * 4],
        )
        with self.assertRaises(ValueError):
            labels(self.d, pd.Timestamp("2024-03-14"))

    def test_embargo(self):
        a, b = split(self.d, pd.Timestamp("2024-03-08"), pd.Timestamp("2024-04-01"))
        self.assertEqual((len(a), len(b)), (0, 2))

    def test_duplicate_event(self):
        with self.assertRaises(ValueError):
            join_events(self.d, pd.DataFrame({"day": self.d.start}))
