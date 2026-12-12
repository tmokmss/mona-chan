# Work log (branch `fable`)

Goal: beak, legs/feet and eyes that look like the real bird, keeping the six-view likeness, the feather simulation and the UI.

## Baseline (commit 10b983c, new score.py that no longer rewards blur)

- pixels 79.9 (front 72.6, left 80.2, back 76.4, right 77.1, top 87.1, bottom 86.1)
- What looked wrong, measured against the reference in score.py's alignment (`tools/refmap.py`, `tools/look.py`):
  - Beak: a smooth cone. The reference beak is a deep wedge: culmen curving down from the forehead, straight lower edge, a gape line, a paler lower mandible that is wider at its base. Base height 0.26-0.27, width 0.22-0.24, visible length 0.24 (page units).
  - Eyes: a glossy ball (radius 0.049) standing proud of the head with a hair-thin ring. Reference: dark part radius 0.038 inside a fleshy ring 0.02 wide, flush with the head. Owner: "the eyes bulge out far too much and it looks creepy".
  - Feet: toes 1.75x too thick (radius 0.033 against 0.0185 in the reference), wrapped round a thin perch like fingers; the reference stands flat. Tarsus a plain cylinder.
  - The head's face is a round dome that reaches z = 1.02, 0.05-0.09 ahead of where the reference's beak base and chin are.

## Tools added

- `tools/look.py`: close-ups of head, feet, whole bird and the UI states in the page's own lighting.
- `tools/refmap.py`: renders the six score views at 2x and draws the reference's beak and leg outlines over them in the same alignment score.py uses.
- `tools/cmpcrop.py`: enlarged head / feet crops from score.py's comparison images.

## v7: new beak, eyes, feet and a wedge-shaped face

What changed:

- Head mesh (`tools/blender/build_bird.py`): the skull rings take a fifth value, how much the face narrows in front of the ears, so the head is a wedge the bill continues instead of a dome; forehead and chin pulled back to where the reference has them.
- Beak (`index.html`): two mandibles lofted from profile curves measured on the reference (convex culmen, straight lower edge rising to the tip, gape line, lower mandible paler and wider at its base); the hidden rear shrinks into the head so the feathers meet it in a clean line.
- Eyes: a larger eyeball sunk into a socket so only a small dark cap shows, with a flat fleshy ring lying on the socket floor (measured per eye, because the two sides of the mesh differ slightly). No bulge. Owner feedback: "the eyes bulge out far too much and it looks creepy".
- Legs and feet: oval tarsus, thin flat toes with joints, scale lines and hooked claws, standing flat on a plank instead of gripping a thin perch; the feet are staggered front/back as in the reference's side views. `finish.py` puts the foot joint lower (74% down the leg's visible length).
- Judges from origin/main (GPU rendering). `evaluate.py` needs an absolute `--out` (vlm_score.py runs Codex with cwd = out).

Scores (new score.py):

| version | pixels | VLM | appeal | combined | gross |
|---|---|---|---|---|---|
| baseline 10b983c | 79.9 | | | | |
| v7 | 78.8 | 69.7 | 76 | 75.2 | false |

The pixel score fell by 1.1, all of it in the front view (72.6 -> 63.9): the old thick toes hanging below the perch added silhouette area low down, which happened to line the body up with the reference (score.py scales by area and centres by centroid). Leaning the body 4 degrees back or forward moves front and side views in opposite directions (78.3 / 76.8 total), so the posture stays.

What the judges still list: beak outline round from the front and pink to the tip (the reference tip is pale); breast too far forward and lower belly too deep; tail drops more steeply than the back line; eyes read as flat discs from the front; toes pale and thin.

## v8-v11: beak colours, eyes anchored to the bill, breast pulled back

Baseline rerun with the current judges (two runs): combined 72.5 and 76.6 (pixels 79.9, VLM 66.0 / 70.7, appeal 69 / 78). One run cannot tell versions 3-4 points apart.

Measured (scratch scripts over `tools/refmap.py`'s mapping, page units, old body):

- Side views, both: the breast reaches 0.07-0.08 further forward than the reference's at chin to mid-breast height; the tail droops 36 degrees against 30 and ends 0.06-0.09 further back.
- The two side references disagree with each other by 0.05 in height (head 0.02 high in one, 0.035 low in the other), and the front reference shows the belly ending 0.15 higher and the feet 0.08 higher than the side views allow (a more upright body, the head pitched down). One static pose cannot match all of them.

Tried on the body (pixels total; v8 = 78.7):

| change | total | front | left | back | right | top | bottom |
|---|---|---|---|---|---|---|---|
| breast back, belly and back raised, tail up 6 degrees and 10% shorter | 77.1 | 60.9 | 80.9 | 70.7 | 79.6 | 86.9 | 83.6 |
| breast back only (kept) | 78.5 | 63.4 | 80.0 | 74.2 | 79.7 | 88.4 | 85.4 |
| breast back + tail up 6 degrees | 78.2 | 62.1 | 80.5 | 72.3 | 80.1 | 89.1 | 85.2 |
| breast back + tail up and shorter | 77.9 | 61.9 | 81.3 | 71.1 | 79.7 | 87.2 | 86.4 |

The front and back references show the tail hanging to foot level, so raising it loses more there than it gains in the side views. Kept: the breast pulled back (looks less pigeon-chested; pixel-neutral).

Other changes:

- `finish.py` places each eye relative to the bill's base in its side view. Before, the eye came from the view's own alignment, so reshaping the breast moved the eyes 0.03 back and the two eyes sat 0.06 apart in height.
- Beak: ridge toward the tip, upper mandible coral and lower one clearly paler with a darker gape line (the judge read the uniform pink as "a ball" and then, with a dark lower edge, as "lips"); less gloss.
- Eyes: smaller eyeball radius (0.056) so the visible cap is a low dome rather than a flat disc seen from the front; thinner, duller ring; feathers come up to 0.072 from the eye's centre.
- Feet: thicker toes and tarsus, rounded roots instead of a ball at the joint, the last joint off the wood.
- Opening camera 18% closer.

## v14-v23: the face rebuilt against the owner's photos

Owner feedback on v13: "The feet got much better. The face is bad: the beak looks wrong and ugly. Compare it with the photos taken from the side." Later, with `tools/score/face.py` (head close-ups next to crops of the owner's photos, graded by Codex): the main complaints are the beak and eyes that look creepy when they bulge.

Measured on the owner's profile photo (looked at only; the photos stay out of the repo). D = the eye ring's outer diameter, u = position along the bill from where the culmen leaves the forehead (0) to the tip (1):

- Culmen starts 1.31 D ahead of the eye's centre and 0.68 D above it; corner of the mouth 0.79 D ahead and 0.73 D below; heel of the lower mandible 1.44 D below; tip 3.64 D ahead and 0.83 D below. So the bill is 2.12 D deep and 2.33 D long from the culmen's start: length / depth 1.10 there, 1.27-1.39 for the whole visible bill, against 1.07-1.09 in the generated reference.
- Culmen: convex. Its height above the tip is 0.88, 0.64, 0.39, 0.15 of the base's at u = 0.33, 0.55, 0.76, 0.95.
- Mouth line: from the corner it rises by 0.10 of the bill's depth to a level stretch 55% of the depth below the culmen's start, then falls by 0.09 to the tip. Along the level stretch the lower mandible takes 45% of the depth.
- Keel of the lower mandible: 0.88, 0.67, 0.42, 0.23 of its depth at the base at u = 0.33, 0.55, 0.76, 0.87.
- Crown above the eye's centre: 0.9 D in the photo (sleek, alert), 1.7 D in the reference, 1.85 D in the v16 model.
- Colours, white-balanced on the cheek: upper mandible #db5e72 at the base and ridge, #d996a1 toward the cutting edge at mid-length, #f0d5e0 at the tip; lower mandible #c19aa4 at its top to #a05a5e in the shade under the keel; eye ring #a88594 to #c0a8b9.
- `finish.py`'s `beak.base` is the mid-height of the bill's base, not the corner of the mouth.

What changed in `index.html`:

- `BILL`: the side profile is three explicit curves (`culmen`, `gape`, `keel`). The bill ends at a rim slanting from the corner of the mouth (close in front of the eye) forward and up to the culmen, and the rim turns in a little so no gap shows from behind. Before, the bill ran into the head and the feathers decided where it seemed to end.
- `BILL.seat` moves the head's surface to just under the bill's base (inward where the face is wider than the bill, outward where the bill stood proud of it) and runs the forehead down to the culmen; feather roots get the same treatment, and no feather shows within 0.05 behind the rim (cards planted there stood on the slope as dark shards). Seated skin keeps the colour and shading it had on the head's surface.
- The skin is drawn with a polygon offset. Grey flecks along the bill's base were the darker skin z-fighting with the lowest down layer where the down is pressed flat (found by hiding the skin, the shells and the feathers in turn).
- v17: the bill is 10% shallower than the reference's (2.3 D, toward the photo), the culmen starts steeper and runs straighter, the keel is straighter and the mouth line dips less at the corner and the tip. With the convex curves fitted to the photo inside the reference's full depth (v16), every view of the face judge called the base too deep and both mandibles bulging.
- v17: `inflate` lowers the crown by `CROWN` (12% of its height above the head's centre, fading to nothing at eye level and at the nape); the normals now use the general inverse-transpose form with a numerical gradient. Pixels unchanged (78.7).
- v17: eye ring 0.012 wide (was 0.016) in a greyer pink, and the dark bare margin round it is narrower and lighter, so the eye reads less as a part stuck on.
- v18: the three white streaks on the right of the forehead (the judges called them claw marks) became white flecks from thresholded noise; the lower mandible is lighter (the appeal judge read its dark underside as lips); the bill 0.015 shorter; the down stands up to 0.005 from the rim.
- v19: the bill another 10% smaller in depth, length and width (its depth is now 0.80 of the reference's `beak.height`, `W0` 0.100), and the lower mandible back to v17's pink. v18's paler lower mandible fell under the pixel face judge's red-pink threshold (Lab a* > 18), so that judge counted only the upper mandible as bill.
- v20: `CROWN` (now 0.15) lowers only the front of the crown and fades out over the top toward the nape, so the forehead rises from the culmen at a lower angle and the back of the head keeps its height.
- v21: the lower mandible closer in colour to the upper (`#f0969f` to `#ee8e98`) with half the shade under the keel, and the upper mandible's pink more saturated (`#ee7c88`). The appeal judge kept reading a darker lower mandible as lips in the front close-up.
- v22: the lower mandible's rear edge slants forward toward the keel (`rimL`), so the chin's feathers cover its heel as in the photos. Before, the heel hung below the cheek as a round lobe.
- v23: the mouth line lies 60% of the depth below the culmen's start (was 55%), so the lower mandible takes 40%. The Codex face judge and the appeal judge both kept calling the lower mandible thick.
- Bill colours: coral red at the base and ridge, pink toward the cutting edge and the tip, a pale cutting edge and tip; the lower mandible in a lighter pink, deeper toward the keel.

`tools/score/face.py` squeezed the model: the stage is 552x396 at its 600x600 viewport and the sheet resized it to a square, so every bill looked 28% shorter and every head narrower than it is. The sheet now keeps the render's proportions. Scores from before and after this fix are not comparable.

Tried and dropped:

- Head pitched by +0.10 / +0.18 / -0.08 rad: pixels 78.1 / 77.6 / 78.7 (front 61.6 / 59.3 / 64.9). The front reference has the head pitched down more than the side references; one pose cannot serve both.
- v15: a near-straight culmen raised to the forehead's height, with the mouth line low and the lower mandible much paler than the upper. The likeness judge fell 3 points and the appeal judge read the two-tone bill as plastic with a ruled line.
- White flecks in the lores at the scale of the skin's vertices (0.011): blocky at 0.014, invisible at 0.028.

Scores (combined = 0.4 pixels + 0.3 likeness + 0.3 appeal; gross false unless marked):

| version | pixels | likeness | appeal | combined |
|---|---|---|---|---|
| baseline 28b699b (two runs) | 79.9 | 66.0 / 70.7 | 69 / 78 | 72.5 / 76.6 |
| v14 | 78.8 | 69.8 / 67.5 / 67.5 | 70 / 68 / 66 | 73.5 / 72.2 / 71.6 |
| v15 | 78.8 | 65.2 / 64.0 / 65.8 | 69 / 70 / 68 | 71.8 / 71.7 / 71.7 |
| v16 | 78.8 | 70.2 / 60.8 / 67.0 | 67 / 57 / 67 | 72.7 / 66.9 / 71.7 |
| v17 | 78.7 | 69.0 / 68.5 / 68.7 | 74 / 65 / 64 | 74.4 / 71.5 / 71.3 |
| v18 | 78.8 | 68.7 / 68.7 / 68.0 | 72 / 66 / 66 | 73.7 / 71.9 / 71.7 |
| v19 | 78.6 | 66.2 / 67.5 / 67.5 | 66 / 49 (gross) / 62 | 71.1 / 66.4 / 70.3 |
| v20 | 78.7 | 68.0 / 68.2 / 68.0 | 65 / 68 / 68 | 71.4 / 72.3 / 72.3 |
| v21 | 78.7 | 68.7 / 67.0 / 67.5 | 66 / 73 / 72 | 71.9 / 73.5 / 73.3 |
| v22 | 78.7 | 71.0 / 66.5 | 49 (gross) / 68 | 67.5 / 71.8 |
| v23 (final) | 78.7 | 67.5 / 67.3 / 66.8 | 64 / 74 / 69 | 70.9 / 73.9 / 72.2 |

The appeal judge alone, four more runs each: v21 68 / 63 / 56 (gross) / 51 (gross); v23 68 / 64 / 69 / 64. Over all runs v21 averages 64.1 with 2 of 7 gross and v23 67.4 with 0 of 7. Every gross run is about the front close-up: the eyes seen edge-on as narrow black slits in a pink rim, the lower mandible as thick lips, the face as a mask. v14-v18 had none in 15 runs; v19-v22 had 4 in 15. Scores of one page range over 20 points (51 to 73 for v21), so three runs do not show whether a version is clear of the flag.

Face judge graded by Codex against the photo crops (the first `face.py`; mean of four views, with the proportions fixed; the photo tiles are the same in every run; gross false in every run):

| version | runs |
|---|---|
| v16 | 69.0 / 67.5 (62.0 with the squeezed sheet) |
| v17 | 71.0 / 68.2 / 69.5 / 69.2 |
| v18 | 67.2 / 66.5 / 70.0 / 66.8 |
| v21 | 68.0 / 68.2 |
| v22 | 69.2 / 69.2 |
| v23 (final) | 68.8 / 67.2 |

Pixel face judge (`face.py` as of main df8830d, against `target/face-*.png`; repeats agree within 0.2):

| version | total | front | left | right |
|---|---|---|---|---|
| main df8830d | 71.0 | 77.3 | 69.9 | 65.7 |
| v16 | 64.6 | 74.7 | 54.8 | 64.4 |
| v17 | 65.8 | 75.7 | 51.5 | 70.2 |
| v18 | 51.4 | 76.2 | 41.1 | 37.0 |
| v19 | 71.3 | 79.3 | 66.9 | 67.6 |
| v20 | 71.9 | 78.6 | 66.5 | 70.7 |
| v21 | 72.9 | 78.8 | 67.6 | 72.2 |
| v22 | 72.3 | 78.8 | 65.6 | 72.5 |
| v23 (final) | 72.2 | 79.3 | 64.6 | 72.8 |

With the current `face.py` (main 36efe09, which lets the fit rotate the head by at most 7 degrees): main 71.0 (77.4 / 69.9 / 65.7), v17 68.4, v21 73.6, v23 73.5 (79.3 / 68.0 / 73.1).

What the pixel face judge does with this model:

- It lines the two heads up on the silhouette without the bill, and with the df8830d judge a small change of the head flipped that fit in the left view: with the same bill, `CROWN` 0.05 / 0.08 gave a left beak IoU of 0.44 / 0.18.
- The left and right references disagree on the bill (1.86 D long on the left, 2.55 D on the right, D = the eye ring's outer diameter). One symmetric bill covers 1.3 times the left reference's area and 0.86 of the right's.
- In the left reference the head is pitched down; after the fit the model's bill lies above the reference's, which keeps the left beak IoU at 0.33 to 0.46.

The six-view judges cannot tell these versions apart, and neither can the Codex face judge (all between 67 and 71). The pixel face judge separates them, mostly through the bill's size, and puts v19-v23 level with main or a little above it (main 71.0, v23 73.5 with the current judge).

What still differs from the photos: the Codex face judge still calls the upper mandible's base bulging, while its front view now asks for a wider, thicker base (the six-view reference has a deeper bill than the model); from the front the upper mandible is a rounder dome; the crown is still higher than in the photos and the eye sits lower in the black cap; the white flecks on the forehead come out as zigzag bands at the skin's vertex spacing; a small nick shows at the corner of the mouth from below; the cheek patch is larger and its lower end more pointed; the lores are solid black where the bird's are mottled. The appeal judge still lists the mottled breast (it follows the reference's front view) and the lower mandible's lobes from the front, and the eyes seen edge-on in the front close-up.

The main checkout was deleted and re-cloned during this round (12:47), which removed this worktree's git metadata; the three earlier commits of this branch are gone and v14-v23 were never committed. The files in the worktree are the final state.
