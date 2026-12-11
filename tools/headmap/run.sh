#!/bin/bash
# Projects the photos in ref/ onto a map of the head and bakes the white cap streaks into index.html (capMap). The body tone comes from tools/score/colorfit.py.
# photos.json holds, per photo, the pixel positions of the landmarks (eye, beak tip, culmen and chin at the feathers, gape, crown top) and a polygon around the black cap.
# Needs python with playwright, numpy, scipy and pillow. Run again after changing the head or beak shape, or photos.json.
set -e
cd "$(dirname "$0")"
python3 landmarks.py
python3 export.py
python3 mapper.py
python3 bake.py
