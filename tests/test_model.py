import unittest
import numpy as np
import pandas as pd
from forecast.data import synthetic, features
from forecast.model import train, predict
from forecast.explain import alternatives
from forecast.calibration import fit, apply
from forecast.evaluate import evaluate


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = synthetic()
        cls.models = train(cls.d, pd.Timestamp("2025-01-01"), 5)

    def test_contract(self):
        x = features(self.d.head())
        with self.assertRaises(ValueError):
            predict(self.models, x[x.columns[::-1]])
        with self.assertRaises(ValueError):
            predict(self.models, x.assign(end=0))
        self.assertEqual(len(x.columns), 4)

    def test_real_dates(self):
        row = self.d.iloc[0]
        z = alternatives(self.models, row, [0, 1, 7])
        self.assertEqual(z.start.dt.day.tolist(), [1, 2, 8])
        self.assertTrue((z.topic == row.topic).all())
        self.assertTrue((z.delta24.iloc[[0, 2]] == 0).all())
        self.assertNotIn("end", z.columns)
        with self.assertRaises(ValueError):
            alternatives(self.models, row, [0, 0.5])

    def test_calibration(self):
        rng = np.random.default_rng(1)
        p = np.sort(rng.random((100, 4)), axis=1)
        y = (p > rng.random((100, 1))).astype(int)
        for k in ["raw", "platt", "iso24", "isotonic", "offset", "beta"]:
            out = apply(k, fit(k, y, p), p)
            self.assertTrue(
                ((out >= 0) & (out <= 1)).all() and (np.diff(out) >= 0).all()
            )

    def test_report(self):
        r = evaluate(self.d, 5)
        self.assertEqual(r["volume"]["days"], 59)
        self.assertGreater(r["closure"]["missing"], 0)
        self.assertIn(r["selected"], r["validation"])
        self.assertEqual(len(r["closure"]["raw"]), 4)
