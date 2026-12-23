import unittest
from unittest.mock import patch
from rap.hockey import window, estimates
from rap.measure import latency, footprint, accounting
from rap.trajectory import evaluate


class Hockey(unittest.TestCase):
    def test_periods(self):
        self.assertEqual(window("1","20:00"),0)
        self.assertEqual(window("2","19:55"),241)
        self.assertEqual(window("3","00:00"),719)
        self.assertIsNone(window("OT","01:00"))
        self.assertIsNone(window("1",""))

    def test_gaps(self):
        self.assertEqual(estimates([(1,None)]),{})
        self.assertNotIn("crossing",estimates([(1,24),(3,27)]))
        self.assertEqual(estimates(list(enumerate([-23,-25,-26,-27,-28])))["sustained"][0],1)
        self.assertEqual(estimates(list(enumerate([23,25,26,None,28])))["sustained"][0],0)

    def test_reporting(self):
        self.assertEqual(latency([1000000,2000000])["latency_p95_ms"],2)
        self.assertEqual(footprint(3600000,42,"fixture")["estimated_gco2e"],42)
        self.assertIsNone(footprint(None,42,"fixture")["estimated_gco2e"])
        self.assertIsNone(footprint(1000)["estimated_gco2e"])
        with patch("subprocess.check_output",return_value="9|COMPLETED|43|0\n9.0|COMPLETED|43|40\n"):
            self.assertIsNone(accounting("9")[0])

    def test_trajectory(self):
        rows = [dict(shot="a",frame=i,puck=[i,0,0],velocity=[60,0,0]) for i in range(2)]
        with patch("rap.trajectory.fraction",side_effect=[.9,.1]):
            self.assertEqual(evaluate(rows,50,"velocity",42)["rmse_m"],0)
        self.assertIsNone(evaluate(rows,100,"hold",42)["rmse_m"])
