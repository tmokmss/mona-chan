# Mona body experiments

Scores are pixels / vision / appeal → combined, from tools/score/evaluate.py. Each row covers one unchanged candidate or a preview. Runs marked preview are exploratory pixel renders only. Output folders are under tools/score/out/.

- Reference (70d95f9) · historical 72.4 / 62 / 77 → 70.7, gross false, reported baseline mean ~69.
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
