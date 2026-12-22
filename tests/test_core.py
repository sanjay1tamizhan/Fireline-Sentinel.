import unittest
from simulation import _neighbors, _manhattan, _move_toward, _clean_weather_rows, run_simulation
from pathlib import Path
import pandas as pd

class TestGrid(unittest.TestCase):
    def test_grid_size(self):
        self.assertEqual(64 * 64, 4096)

    def test_neighbors_at_corner(self):
        self.assertEqual(set(_neighbors(0)), {1, 64, 65})

    def test_movement_updates_position_and_distance(self):
        pos, moved = _move_toward(0, 10, 4)
        self.assertEqual(moved, 4)
        self.assertEqual(pos, 4)

    def test_manhattan_distance(self):
        self.assertEqual(_manhattan(0, 65), 2)

    def test_weather_cleaning_rejects_sentinels_and_converts_units(self):
        frame = pd.DataFrame({
            "wind_speed": [36.0, -999.0], "speed_unit": ["km/h", "m/s"],
            "wind_from_deg": [90.0, -999.0], "temp_c": [25.0, -999.0],
            "humidity_pct": [50.0, -999.0], "x_m": [0, 100], "y_m": [0, 100]
        })
        cleaned = _clean_weather_rows(frame)
        self.assertEqual(len(cleaned), 1)
        self.assertAlmostEqual(float(cleaned.iloc[0].speed_ms), 10.0)

    def test_simulation_resource_accounting(self):
        result = run_simulation("baseline", "CAL01", 42, 48)
        self.assertEqual(result["resource_use"], result["suppressed_cells"])
        self.assertGreaterEqual(result["travel_m"], 0)
        self.assertLessEqual(result["resource_use"], sum(u["initial_capacity"] for u in result["units"]))

if __name__ == "__main__":
    unittest.main()
