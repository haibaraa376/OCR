import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from align import run_alignment, save_alignment
from main import matches_template


class TemplateAlignmentTests(unittest.TestCase):
    def test_auto_selection_requires_every_page_to_match(self):
        good = {"status": "success", "line_overlap": .8}
        weak = {"status": "success", "line_overlap": .3}
        failed = {"status": "failed"}
        self.assertTrue(matches_template({"pages": [good, good]}))
        for pages in ([], [good, failed], [good, weak]):
            self.assertFalse(matches_template({"pages": pages}))

    def test_probe_does_not_create_output_and_commit_removes_pixel_arrays(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        aligned = {"aligned": image, "score": .8, "matrix": np.eye(3).tolist(),
                   "matches": 20, "inliers": 20, "method": "test",
                   "local_x_knots_target_to_base": [], "local_correction": "test"}
        template = {"pages": [{"type": side, "pdf_page": n, "reference_page": n,
                               "image": f"{side}.png"} for n,side in enumerate(("left","right"),1)]}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "分类后才创建"
            with patch("align.read_image", return_value=image), \
                 patch("align.split_pages", return_value=([(image, (0,0,100,100))]*2, 50)), \
                 patch("align.align_one", return_value=(aligned, None)):
                result = run_alignment("photo.jpg", template, folder, output, persist=False)
                self.assertFalse(output.exists())
                save_alignment(result, folder, output)
            self.assertTrue((output / "images/page_01.png").is_file())
            self.assertTrue((output / "images/page_02.png").is_file())
            json.dumps(result)
