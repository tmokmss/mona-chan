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
