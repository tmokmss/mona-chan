#!/bin/bash
# Projects the photos in ref/ onto maps of the head and the body and bakes them into index.html: the white cap streaks (capMap) and the body tone (bodyMap).
# bodyphotos.json holds, per photo, landmarks, points on the body outline, and a black (cap) and a white (cheek) sample point for brightness.
# photos.json holds, per photo, the pixel positions of the landmarks (eye, beak tip, culmen and chin at the feathers, gape, crown top) and a polygon around the black cap.
# Needs python with playwright, numpy, scipy and pillow. Run again after changing the head or beak shape, or photos.json.
set -e
cd "$(dirname "$0")"
python3 landmarks.py
python3 export.py
python3 mapper.py
python3 bake.py
python3 bodyexport.py
python3 bodymapper.py
python3 bodybake.py
