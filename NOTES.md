# Mona body experiments

Scores are pixels / vision / appeal → combined, from tools/score/evaluate.py. Each row covers one unchanged candidate or a preview. Previews are renders for visual inspection or pixel scoring. Output folders are under tools/score/out/.

- Reference (70d95f9) · historical 72.4 / 62 / 77 → 70.7, gross false, reported baseline mean ~69.
- control · four isolated runs of the original 70d95f9. 72.4, 72.4, 72.4, 72.3 / 62.8, 62.2, 58.8, 61.2 / 72, 69, 72, 68 → 69.4, 68.3, 68.2, 67.7 (mean 68.40), all gross false. Use for comparison.
- base1 · fresh baseline 72.4 / 60.3 / 63 → 66.0, gross false. Excluded base2 (rebake overlapped its run).
- shape · first five subdivision cages, voxel union and mirrored side charts, pink ring landmarks, 2% head growth. Preview 71.4 pixels. Rework before judging (projected wing patch doubled, stray tail and crown cards, eyes too prominent).
- mantle · lower shoulders, fuller cheeks, new face and flash, fit tail cards to steeper fan. 69.0 / 60.8, 62.2 / 72, 68 → 67.4, 66.7 (mean 67.05), both gross false. Rejected for weak wing forms and speckle from long neck cards.
- slate · deeper breast and mantle, narrower flash. Preview 72.4 pixels. Use as a colour study only, still has the neck speckle.
- ridge · modelled two raised feather groups, baked shading along the edges, reduced neck card length. 71.5 / 63.8, 64 / 69, 67 → 68.4, 67.9 (mean 68.15), both gross false. Rejected (heavy ridges, grain at full puff). All UI controls responded without page errors.
- arc · curved covert edges and rounder bill seating, lower shell noise. 66.4 / 59.0, 60.8 / 62, 61 → 62.9, 63.1 (mean 63), both gross false. Rejected (tail pigment extended onto sides, round bill).
- fly · limited tail pigment and reduced bill width. 73.8 / 63.3, 67.7 / 70, 73 → 69.5, 71.7 (mean 70.6), both gross false. Supersede because of a detached crown card and dark wing specks.
- quill · surface-voxel SDF, curved cheeks, sculpted vanes. 73.8 / 64.7, 68.8 / 75, 68 → 71.4, 70.6 (mean 71), both gross false. Rebuild wing undersides due to hidden self-intersections.
- plume · filled wing undersides, limited sculpt to outward faces, toned down vanes. 73.9 / 68.2, 67.7, 68.2, 67.0 / 65, 72, 77, 65 → 69.5, 71.5, 73.1, 69.2 (mean 70.83), all gross false. Kept as first clean mesh, all controls passed. Improve eye seating and tail next.
- glide · longer lobed tail, averaged hip and ankle projections. 73.8 / 64.5, 67.5 / 68, 64 → 69.3, 69.0 (mean 69.15), both gross false. Keep studying notch and leg angle, reject length and brow.
- satin · stretch down texture along new UV charts, narrower bill attachment. 73.7 / 67.5, 66.7 / 72, 71 → 71.3, 70.8 (mean 71.05), both gross false. Carry over the feather direction with less contrast.
- dove · fuller tilted dome, intermediate tail length, lower cheek, finer down. 73.8 / 67.3, 67 / 76, 71 → 72.5, 70.9 (mean 71.7), both gross false. Lower eye rim clips through skin. Keep the proportions for lark.
- lark · seat eye rings tangentially on the new dome, balance down contrast. 73.8 / 68.3, 70.5, 66.8, 67.3 / 77, 70, 76, 72 → 73.1, 71.7, 72.4, 71.3 (mean 72.13), all gross false. Kept for the close-up face and cleaner tail.
- wren · shallower tail, blend nape, deepen flank palette. 74.9 / 67.3, 69.5 / 72, 72 → 71.8, 72.4 (mean 72.1), both gross false. Carry over the flank colour, keep working on the wing overlap.
- cross · sweep the right primaries across the back and scallop vane ends. 74.1 / 67.7, 68.5, 68.7, 69.8 / 68, 77, 71, 64 → 70.3, 73.3, 71.5, 69.8 (mean 71.23), all gross false. Carry over the asymmetric overlap only. The scallops are too sharp in clay.
- reed · soften ridges and back shading, round cheeks, narrow brow, refine bill seating. 75.1 / 73.5, 67.5, 66.2, 69.8 / 71, 70, 72, 68 → 73.4, 71.3, 71.5, 71.4 (mean 71.9), all gross false. Continue from this silhouette, fix normal discontinuities at UVs.
- silk · preserve Blender normals in the bake and through neck inflation, clean up tail planting. 75.2 / 71.3, 70.3, 67.8, 69.3 / 67, 73, 69, 72 → 71.6, 73.1, 71.1, 72.5 (mean 72.08), all gross false. Keep the seam fix. All controls passed, 592 seam pairs match.
- finch · fit toe length and ankle splay to body size, ease bill seam and eye depth. 73.2 / 68.7, 70.7 / 71, 75 → 71.2, 73.0 (mean 72.1), both gross false. Use foot proportions as a guide.
- swift · broaden wing tips, add second rim, lower nape, lift undertail. 73.1 / 70.7, 69.2 / 73, 74 → 72.3, 72.2 (mean 72.25), both gross false. Carry over the sweep and feather rims, refine the low nape and oversized flash.
- oriole · refit breast and belly to measured profiles, raise nape and soften breast curve. 73.9 / 67.5, 66.3 / 73, 72 → 71.7, 71.0 (mean 71.35), both gross false. Continue the mesh, fix bill partly buried at its base.
- kite · place the bill hinge on the actual skull, layer the wing tips over the tail, shade the nape and mantle. 74.8 / 67.2, 68.7, 69.3, 70.2 / 76, 74, 74, 66 → 72.9, 72.7, 72.9, 70.8 (mean 72.33), all gross false. Kept for wing overlap, fit to outlines and continuous normals. UI passed. Improve the face and the feather transition at full puff.
- down · band-limited projected feather detail, curved cheek edges. 75.5 / 66.8, 68.8 / 72, 72 → 71.8, 72.4 (mean 72.1), both gross false. Try a lighter touch on the breast.
- hazel · front and side portrait preview of a broader mandible and inset eyes. Reject heavy lower bill before judging.
- elm · tuck the eyes in and shorten the lower bill. 75.6 / 67.3, 72.2, 68, 67.7 / 74, 68, 72, 69 → 72.6, 72.3, 72.2, 71.2 (mean 72.08), all gross false. Reject the bill profile.
- willow · soften the inner edge of the crossing feathers and raise the rump through the central cleft. 75.6 / 66.8, 70, 68.5, 69.2 / 73, 72, 74, 76 → 72.2, 72.8, 73.0, 73.8 (mean 72.95), all gross false. Carry into moult with more definition on the flanks.
- moult · sweep the two planes around the wing, widen tail and round the brow. 75.4 / 68.7, 72.8, 69.2, 71.5 / 76, 73, 72, 74 → 73.6, 73.9, 72.5, 73.8 (mean 73.45), all gross false. Kept for the more distinct wing and improved average likeness.
- puff studies · browser previews of shorter cards, longer narrower cards, thicker and thinner down, and reduced shell opacity variation. Reject shortening. A thinner shell with less noise fixes speckling at the shoulder.
- mist · cleaner down at full puff, slight adjustment to the mandibles. 75.4, 75.3 / 67.5, 67 / 65, 74 → 69.9, 72.4 (mean 71.15), both gross false. Carry over the down only.
- birch · fit a shorter brow, deeper belly and raised tail against all six silhouettes. 75.4 / 69.5, 70 / 70, 74 → 72.0, 73.4 (mean 72.7), both gross false. Use intermediate proportions for pearl, the tail sits too high from behind.
- pearl · bake the final head proportions, forehead and cheeks in model space. 75.5 / 69.2, 68.5 / 72, 69 → 72.6, 71.5 (mean 72.05), both gross false. UI passed. Stress poses revealed intersections in the original neck bend when yaw and roll combine.
- flex · move pivot closer to the skull and distribute neck weights by angle. 75.5 / 64, 65.3 / 62, 75 → 68.0, 72.3 (mean 70.15), both gross false. Keep neck fix, zero intersections across 75 poses. Still needs a less conspicuous blink.
- sable · eyelid tone, smaller glints, elliptical rim. 75.5 / 65.8, 70.5 / 70, 76 → 70.9, 74.2 (mean 72.55), both gross false. Keep eyelid colour, study blending the pink rim into skin.
- cove · fuller cheeks and broader forehead in the baked model, restore moult tail. 75.5 / 65.8, 66.5 / 65, 68 → 69.4, 70.6 (mean 70), both gross false. Reject for harsh ring and flat face.
- thread · portrait preview sampling the UV texture on the down shells. Clean seam, add fine directional markings for breeze.
- breeze · sample the UV texture directly on down, add fine directional strokes. 75.3 / 70.8, 67, 66.5, 69.7 / 67, 69, 66, 66 → 71.5, 70.9, 69.9, 70.8 (mean 70.78), all gross false. Reject the crosshatch on the breast. Rig clear at 100 poses.
- iris · bake pink lids onto the orbital skin in place of the separate rim. 75.3 / 67.5, 70.3, 67.5, 69.8 / 65, 74, 72, 71 → 69.9, 73.4, 72.0, 72.4 (mean 71.93), all gross false. Reject the heavy rim below the eye.
- ash · bring the angular neck weights, subdued blink and less noisy down back to moult. 75.4 / 72.5, 65.5, 70.3, 69.8 / 72, 72, 65, 67 → 73.5, 71.4, 70.8, 71.2 (mean 71.73), all gross false. Keep these changes for animation. No intersecting faces in 100 browser mesh poses.
- alder · pack the relaxed UV islands with 12 px outer margins. 75.4 / 70, 65, 74, 66.8 / 65, 64, 66, 66 → 70.7, 68.9, 72.2, 70.0 (mean 70.45), all gross false. Carry over the padding, rework the tail joint.
- pinna · longer lower wing lips, staggered pale tips, clearer transition into the black tail. 75.6 / 69.2, 69, 72.5, 69.2 / 76, 70, 67, 76 → 73.8, 71.9, 72.1, 73.8 (mean 72.9), all gross false. Kept for the oblique and rear silhouettes, clean UVs, and zero intersections at 100 poses.
- roost · fit ankle offsets to pink centre lines in four views, extend each leg along its axis into the new belly. 75.5 / 67.2, 72.8, 67.7, 69.2 / 72, 73, 72, 72 → 72.0, 73.9, 72.1, 72.6 (mean 72.65), all gross false. Keep the more faithful forward lean for crest. Zero intersections at 100 poses.
- crest · refit the cheeks and forehead streak to the dome, move the eyes forward, slim the bill, and retain the roost leg fit. 75.5 / 66.8, 73.5, 71.2, 69.7 / 76, 77, 74, 74 → 73.0, 75.3, 73.8, 73.3 (mean 73.85), all gross false. Keep for the rounder profile, distinct cheeks and clear view of the overlapping wing tips.
- cedar · narrower brow, deeper torso and adjusted wing lip. 75.5 / 66.3, 67.7, 73.5, 69 / 74, 74, 73, 70 → 72.3, 72.7, 74.2, 71.9 (mean 72.78), all gross false. Reject in favour of crest's fuller brow.
- final · confirm crest after code cleanup and a fresh bake. 75.5 / 70.2, 68.2, 72.8, 72.7 / 68, 76, 74, 64 → 71.7, 73.5, 74.2, 71.2 (mean 72.65), all gross false. Kept. The two batches together average 73.25 over eight runs, 4.85 above control.
- sweep · lift the fan, broaden the tail and raise the mantle. 74.9 / 69.8, 69, 68.8, 71.7 / 71, 72, 61, 74 → 72.2, 72.3, 68.9, 73.7 (mean 71.78), all gross false. Reject. Both side silhouettes improved, but the tail almost disappeared from the front.
- pinion · round out the last folded primaries, curve their cream tips and tuck the tail roots further back. 74.8 / 70.2, 69.8, 66.7, 64.8 / 76, 69, 70, 68 → 73.8, 71.6, 70.9, 69.8 (mean 71.53), all gross false. Reject the dark arc at the tail root.
- quartz · narrow the overlap above the tail and lower the pale rims. 75.2 / 69.3, 68.2, 67, 69.8 / 73, 70, 77, 70 → 72.8, 71.5, 73.3, 72.0 (mean 72.40), all gross false. Reject. Closer from behind, but less faithful from above.
- Wind preview · full puff with wind blowing from tail to bill exposed a black stripe along the mantle from low rear angles. Reproduced with fixed wind and an eight-camera test.
- veil · attenuate the outward lighting on the reverse of each feather. 75.5 / 69.8, 68.5, 66.3, 71.3 / 63, 71, 72, 72 → 70.0, 72.0, 71.7, 73.2 (mean 71.73), all gross false. Stripe gone, but the raised edges are too light.
- haze · blend light through the backs of the raised feathers. 75.5 / 71, 67.2, 67.2, 68.8, 69, 72.8, 67.8, 68.2 / 69, 61, 75, 57, 68, 66, 64, 59 → 72.2, 68.7, 72.9, 67.9, 71.3, 71.8, 69.7, 68.4 (mean 70.36), all gross false. Keep the smoother wind response. Revisit the round cheek patches after one judge flagged a mask-like appearance.
- fawn · soften the cheek edges and lift them behind the eyes, narrow the bill, reduce the glints and keep the haze lighting. 75.8 / 70.2, 71, 68, 69 / 65, 73, 68, 74 → 70.9, 73.5, 71.1, 73.2 (mean 72.18), all gross false. Final pick. The earlier crest scored better in stills, but fawn clears the dark stripe in wind and the close-up reviews no longer flagged the cheek pattern as a mask.
- nutmeg · lift the cheeks higher, make the lower mandible wider and move the eye rings slightly back. 75.8 / 71.7, 67.8, 71.7, 73.5 / 66, 74, 67, 65 → 71.6, 72.9, 71.9, 71.9 (mean 72.08), all gross false. Reject. The wider bill dominates the face and one close-up review flagged the dark stripes on the brow.

## Rebuilding the sculpt

The six outlines from `tools/blender/profiles.py` guided the hand-shaped cages in `build_bird.py`. Re-running the measurements won't move their control points. To change proportions, edit `HEAD`, `TORSO`, `WING` or `TAIL` there. The sculpt and texture bake share the folded feather contours in `plumage.py`.

Run `blender -b -P tools/blender/build_bird.py` followed by `python3 tools/blender/finish.py` from the repo root. The second step reads the six targets, fits the eye rings, bill hinge, leg roots and ankle offsets, then writes all three files in `model/`. The old loft's `body.json` is unused.

## Validation

- A repeat Blender build and bake produced identical GLB, SDF and landmark files.
- One watertight body with 44,684 welded vertices and 89,364 triangles. Two UV islands with no flipped triangles, 12 px outer padding and 24.6 px between islands at 2048 px.
- The browser skin had matching normals across UV seams and no self-intersections in 100 head and shake poses.
- Puff, wind direction and strength, shake, hop, pet and head tilt ran without page errors. One slow simulated stroke registered a hit without a ruffle. Both the instrumented stroke and a repeat of the original gesture raised the feathers.
- The same mesh completed 80 shake and hop cycles before the lighting fix, 24 with the new lighting and 12 with the final face. All 116 landings returned to perch height. No page errors or invalid transforms. The final eight-angle full-puff wind check showed no dark stripe.
