import os
import subprocess
import sys

import pytest

from generate_charts import main

EXPECTED = {
    "radius_area_group.png", "concavity_group.png", "texture_group.png",
    "perimeter_group.png", "smoothness_group.png", "symmetry_group.png",
    "compactness_group.png", "boxplot_comparison.png", "feature_importance.png",
    "roc_curve.png", "confusion_matrix.png", "calibration.png",
    "shap_summary.png", "permutation_importance.png",
}


def check_dir(path):
    assert set(os.listdir(path)) == EXPECTED
    for name in EXPECTED:
        assert os.path.getsize(os.path.join(path, name)) > 5000, name


def test_committed_charts_exist():
    check_dir("charts")


@pytest.mark.slow
def test_generate_into_tmp_dir(tmp_path):
    main(str(tmp_path))
    check_dir(str(tmp_path))


@pytest.mark.slow
def test_cli_out_flag(tmp_path):
    r = subprocess.run([sys.executable, "generate_charts.py", "--out",
                        str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    check_dir(str(tmp_path))
