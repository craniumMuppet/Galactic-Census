"""Lightweight implementation checks for publication utilities.

The synthetic arrays below test image rendering, not scientific accuracy.
"""

import tempfile
from pathlib import Path
import unittest
import zipfile

import numpy as np

import galactic_census_gallery
import install_kimura_data


class GitHubOutputTests(unittest.TestCase):
    def test_upstream_blob_hashing(self):
        data = b"research-binary-test"
        self.assertEqual(len(install_kimura_data._git_blob_id(data)), 40)
        with self.assertRaises((ValueError, zipfile.BadZipFile)):
            install_kimura_data.validate_archive(b"invalid")

    def test_gallery_produces_each_supported_chart(self):
        rng = np.random.default_rng(42)
        n = 6
        exp = {
            "label": "test/weighted_galaxy/configured",
            "physics_version": "test-only",
            "n_intel": np.array([100, 110, 97, 104, 100, 112], dtype=float),
            "n_ever": np.array([145, 166, 143, 159, 144, 164], dtype=float),
            "n_alive": np.array([2, 3, 5, 3, 2, 4], dtype=float),
            "n_alive_trend": np.array([3, 3, 4, 3, 2, 4], dtype=float),
            "n_alive_adaptive": np.array([4, 5, 3, 5, 4, 5], dtype=float),
            "n_alive_convolution": np.array([1, 0, 7, 0, 8, 0], dtype=float),
            "trend_effective_cells": np.array([45, 50, 40, 35, 40, 42], dtype=float),
            "trend_recent_support": np.array([7, 3, 5, 4, 8, 6], dtype=float),
            "birth_hist_runs": [np.array([3, 1, 0, 1, 1, 0, 2], dtype=float) for _ in range(n)],
            "birth_hist_bin_gyr": 0.1,
            "hab_present": {key: [v]*n for key, v in zip(
                ["-1", "0", "0.5", "1", "2", "4"], [10, 200, 15, 8, 4, 1])},
            "r_intel": rng.uniform(2, 19, 800),
            "nearest_alive_civ_ly": np.array([1200, 1500, 2200, 1300, 1400, 2000], dtype=float),
            "probability_any_alive_civ": np.array([.78, .81, .9, .88, .8, .83]),
            "icp_dx": np.array([2., 4., 7., 8., 10.]),
            "icp_ds2": np.array([1., -1., 1., -1., 1.]),
        }
        with tempfile.TemporaryDirectory() as folder:
            manifest = galactic_census_gallery.render_gallery([exp], folder, svg=False)
            self.assertEqual(len(manifest["generated"]), 7)
            self.assertEqual(len(manifest["skipped"]), 0)
            for record in manifest["generated"]:
                self.assertTrue((Path(folder) / record["files"][0]).exists())

    def test_empty_population_is_not_visualized_as_a_positive_estimate(self):
        exp = {"label": "unresolved", "physics_version": "test-only",
               "n_intel": [0, 0], "n_ever": [0, 0], "n_alive": [np.nan, np.nan],
               "hab_present": {}, "birth_hist_runs": []}
        with tempfile.TemporaryDirectory() as folder:
            report = galactic_census_gallery.render_gallery([exp], folder, svg=False)
            names = [entry["figure"] for entry in report["generated"]]
            self.assertIn("01_population_outcomes", names)
            self.assertNotIn("03_birth_history", names)
            self.assertNotIn("05_galactic_radius", names)


if __name__ == "__main__":
    unittest.main()
