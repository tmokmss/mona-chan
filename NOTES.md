# C-blender lane notes
- base: combined 59.9 / pixels 74.9 / vlm 65.8 / appeal 34 / gross true (photo-projected texture)
- c01-flat: flat palette texture (classes black/dgrey/grey/light, smoothed over mesh, islands removed), narrower face so eyes sit inside front outline, alpha-blended soft shells, broad beak: 61.7 / px 73.9 / vlm 61.2 / appeal 46 / gross true (eyes like mask holes, white specks from alpha-to-coverage feather cards)
- c02-cap: + feathers lit with the shell shader (no A2C, smooth alpha), black forehead/lores + chin, smaller eye/ring, thicker toes: 65.2 / px 72.2 / vlm 59.0 / appeal 62 / gross false. KEPT (history C-blender-01)
- wing cards (rows of flight cards on the sides): px 70.7-71.2 (shoulder protrusions, patchy white patch cards), looked messy. NOT kept (saved work/index-wingcards.html)

# stylized lane (claude/tune-stylized): appeal-first polished pet-bird look
Judge: fresh Claude subagent with tools/score/judge_prompt.md (= vlm_score.py + appeal.py prompts) on images from tools/score/judge_prep.py. combined = 0.4 px + 0.3 vlm + 0.3 appeal.
- s00 base-blender as is: px 72.5 / vlm 58.0 / appeal 66 / gross false -> 66.2
- s01 eyes+rim: big glossy eye (ES 0.76, inset so it doesn't bulge; iris disc + pupil + 2 catchlights), thicker coral eye-ring, skin socket pushed 0.022 in round each eye (so ring sits proud), no head card may lie over the eye; shared LIGHT_GLSL (wrapped key, soft fresnel rim uRimK) for shells+cards; shells fade at grazing angles (clean silhouette, no hairy fringe); edge-on cards discarded; conical beak cross-section, glossier beak. px 74.0 / vlm 57.2 / appeal 68 / gross false -> 67.2 KEPT (history stylized-01). Port: the eye block, LIGHT_GLSL + the two shader edits, socket loop in skin setup.
