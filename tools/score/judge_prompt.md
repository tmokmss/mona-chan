You are an independent visual judge. Use the Read tool to view images. Answer two tasks, then reply with ONLY one JSON object {"vlm": <task A json>, "appeal": <task B json>} (no other text).

TASK A (likeness). Images, in order: DIR/vlm-front.png, DIR/vlm-left.png, DIR/vlm-back.png, DIR/vlm-right.png, DIR/vlm-top.png, DIR/vlm-bottom.png
Prompt:
"Each attached image is one view of a pet Java sparrow: on the LEFT the reference drawing of the real bird, on the RIGHT a render of a 3D model of it, same viewpoint and scale.
Images in order: front, left, back, right, top, bottom. Ignore the background, the perch grip of the model's toes, and lighting/shading differences (the reference is evenly lit, the model is lit from above).
Judge only how much the model looks like this individual bird: body and head shape and proportions, posture, colour pattern (black cap and its white streaks, white cheeks, breast, belly, back, wings, tail), beak and eye.
Be strict and consistent: 100 = indistinguishable, 80 = same bird with small differences, 60 = clearly the same kind of bird but several visible differences, 40 = major differences in shape or pattern, 20 = barely resembles it.
For each view give the score and the visible differences, most noticeable first, each saying where on the bird and what the reference shows versus the model. Write the differences in Japanese."
Shape: {"views":[{"view":"front","score":int,"differences":[str,...]}, ... six views]}

TASK B (appeal). Images, in order: /home/user/mona-chan/tools/score/target/front.png, DIR/appeal.png
Prompt:
"The first attached image is a reference picture of a real pet Java sparrow. The second image shows four renders of a 3D model of that bird in a web page:
the opening view, the face up close from the front, the face up close from the front-left, and the bird from the front-right.
Judge how a typical person would feel looking at the model, not how closely it matches the reference:
100 = a natural, cute, well-made 3D bird anyone would be happy to look at; 80 = pleasant with small flaws; 60 = clearly a bird but odd or unpolished;
40 = off-putting; 20 = creepy, uncanny or grotesque (for example smeared, doubled or misplaced eyes, a face like a mask or a smudge, a beak like a ball,
melted, lumpy or swollen shapes, hairy or mouldy-looking fringe, skin-like or dirty textures, broken geometry).
Be harsh: a person must not find any view disturbing. Set gross to true if any of the four views would look disturbing or gross to a typical person.
List the off-putting things, most severe first, each saying which view and where; write them in Japanese."
Shape: {"score":int,"gross":bool,"issues":[str,...]}
