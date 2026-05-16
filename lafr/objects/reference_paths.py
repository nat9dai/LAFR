"""Filesystem paths of the bundled reference-trajectory CSV files.

Single source of truth: previously duplicated across
``reference_traj_obj.py`` and ``reference_poly_obj.py``. Both modules now
import these names from here.
"""
from __future__ import annotations

from lafr import LAFR_PATH

MANUAL_LINE_CSV = LAFR_PATH + "/objects/reference_traj_files/manual/line.csv"
MANUAL_CIRCLE_CSV = LAFR_PATH + "/objects/reference_traj_files/manual/circle.csv"
MANUAL_SPIRAL_CSV = LAFR_PATH + "/objects/reference_traj_files/manual/spiral.csv"

CIRCLE_SMALL_CSV = LAFR_PATH + "/objects/reference_traj_files/circle_small.csv"
SPHERE_CSV = LAFR_PATH + "/objects/reference_traj_files/sphere.csv"
SPIRAL_CSV = LAFR_PATH + "/objects/reference_traj_files/spiral.csv"
LINE_CSV = LAFR_PATH + "/objects/reference_traj_files/line.csv"
FIG8_GERONO_CSV = LAFR_PATH + "/objects/reference_traj_files/fig8_gerono.csv"
FIG8_BERNOULLI_CSV = LAFR_PATH + "/objects/reference_traj_files/fig8_bernoulli.csv"
VERT_FIG8_GERONO_CSV = LAFR_PATH + "/objects/reference_traj_files/vert_fig8_gerono.csv"
LISSAJOUS_CSV = LAFR_PATH + "/objects/reference_traj_files/lissajous.csv"

# Smoother / shorter variants of the above.
CIRCLE_CSV = LAFR_PATH + "/objects/reference_traj_files/circle.csv"
FIG8_CSV = LAFR_PATH + "/objects/reference_traj_files/fig8.csv"
VERT_FIG8_CSV = LAFR_PATH + "/objects/reference_traj_files/vert_fig8.csv"
