import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np

from evaluate_rh98 import write_study_area_comparison


class StudyAreaComparisonTests(unittest.TestCase):
    def test_uses_full_mosaic_and_requires_a_finite_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions"
            (predictions / "can_gio").mkdir(parents=True)
            np.save(predictions / "can_gio" / "map.npy",
                    [[.2, .9, 1, .5, .8], [np.nan, .3, .4, .6, .2]])
            references = [
                [[5, np.nan], [3, 6]],
                [[30, np.nan], [np.nan, np.nan]],
                [[np.nan, 99], [np.nan, 99]],
            ]
            paths = [root / f"{i}.npy" for i in range(len(references))]
            for path, reference in zip(paths, references):
                np.save(path, reference)
            dataset = SimpleNamespace(
                regions=["can_gio"], sample_regions=["can_gio"] * 3, max_height=30,
                file_idx=[0, 1, 2], sample_ids=["0", "1", "2"], gedi_paths=paths,
            )
            layouts = {"can_gio": dict(rows=1, columns=3, stride=2, height=2, width=5)}
            output = root / "comparison"
            with patch("evaluate_rh98.save_figures"):
                write_study_area_comparison(output, dataset, layouts, predictions)

            report = json.loads((output / "evaluation_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual([row["region"] for row in report["statistics"]], ["can_gio", "Overall"])
            for row in report["statistics"]:
                self.assertEqual(row["source_patches"], 3)
                self.assertEqual(row["patches"], 2)
                self.assertEqual(row["valid_pixels"], 3)
                self.assertEqual(row["gedi_above_30_m"], 0)
                self.assertAlmostEqual(row["mae_m"], 4 / 3)
            self.assertNotIn("split", report["method"])


if __name__ == "__main__":
    unittest.main()
