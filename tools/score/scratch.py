"""Check the dev scratch against the four approved drawings. Run with python3 scratch.py.

Equal silhouette area, registered at the planted grip. No rotation, pose search
or time search. Coordinates are marked by hand on 512 px copies of the targets.
A hidden part is tested by rendering without it. Score = 45 IoU + 25 eye-to-tip
vector + 15 claw-to-jaw vector + 15 primary drop. The last three terms use
exponential falloff, in degrees and pixels (head), grip heights (claw, wing)
or visible fraction of the silhouette (tucked leg, returning wing).
"""

import argparse
import asyncio
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright
from score import GL_ARGS, HERE, still_pose

# Frame at 60 Hz, support pad, visible eye (midpoint if both), upper tip,
# underside of lower bill, leading claw, lowest primary.
KEYS = [
    (37, (256, 419), (201, 71), (196, 131), (195, 135), None, (392, 425)),
    (72, (228, 430), (252, 29), (395, 19), (314, 100), (314, 100), (432, 457)),
    (110, (222, 423), (239, 33), (383, 18), (330, 99), (330, 99), (425, 454)),
    (258, (181, 427), (142, 106), (287, 187), (193, 169), (472, 453), None),
]
SIZE = 1024
# Expose landmarks only in the judge's in-memory copy.
HOOK = """
window.captureScratch=(ticks, both)=>{
  for(let i=0;i<ticks;i++) frame();
  const render=()=>{
    renderer.render(scene,camera);
    return renderer.domElement.toDataURL().split(',')[1];
  };
  const image=render();
  const project=(p,mesh)=>p.clone().applyMatrix4(mesh.matrixWorld).project(camera).toArray().slice(0,2);
  const eye=sockets.map(s=>s.point(0,0,0).sub(NP));
  const tip=new V3().fromBufferAttribute(window.horn,window.horn.count-1);
  const jaw=new V3(.053,.317,.977).sub(NP);
  const claw=bones.Claw3L, feet=asset('Feet').geometry;
  let primary=null;
  const left=asset('FlankL'), lining=asset('LiningL');
  if(left.visible){
    const v=new V3();
    for(const i of left.userData.source){
      const xy=project(skinMesh.getVertexPosition(i,v),skinMesh);
      if(!primary || xy[1]<primary[1]) primary=xy;
    }
  }
  // The bilateral sweeps are emitted right then left, with equal topology.
  // Keep the supporting leg in the occlusion pass. When the opened wing
  // is present, compare with the underlying flank in its place.
  let hidden=image;
  if(both){
    feet.setDrawRange(0,feet.index.count/2);
    hidden=render();
    feet.setDrawRange(0,Infinity);
  } else if(left.visible){
    const attr=skinGeo.index;
    const exposed=new Set(left.userData.source);
    const kept=Array.from(attr.array).filter(i=>!exposed.has(i));
    const panels=[lining,asset('FlightsL')];
    const shown=panels.map(m=>m.visible);
    for(const m of panels) m.visible=false;
    skinGeo.setIndex(kept);
    hidden=render();
    skinGeo.setIndex(attr);
    panels.forEach((m,i)=>m.visible=shown[i]);
  }
  return {image,hidden,points:{
    grip:project(gripR,bird), eye:project(both?eye[0].lerp(eye[1],.5):eye[0],headG),
    tip:project(tip,env.jaw?upperJaw:headG), jaw:project(jaw,env.jaw?lowerJaw:headG),
    toe:project(new V3(...claw.userData.tip),claw), primary
  }};
};
window.startScratch=size=>{
  const a=8*Math.PI/180, b=Math.PI/180;
  controls.target.set(-.175,-.062,.272);
  camera.position.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))
    .multiplyScalar(8).add(controls.target);
  camera.fov=360/Math.PI*Math.atan(1.959/16);
  camera.aspect=1;camera.near=.016;camera.far=100;
  controls.maxDistance=100;camera.updateProjectionMatrix();controls.update();
  renderer.setPixelRatio(1);renderer.setSize(size,size,false);
  perch.visible=false;
  scratchButton.click();
  clock.getDelta=()=>1/240;
};
"""


def decode(s):
    return Image.open(io.BytesIO(base64.b64decode(s))).convert('RGBA')


def measure(i, frame, capture, out):
    t, grip, eye, tip, jaw, toe, primary = frame
    ref = Image.open(HERE / 'target' / f'scratch-{i}.png').convert('RGB').resize((512, 512))
    target = np.asarray(ref).min(axis=2) < 238
    model = decode(capture['image'])
    silhouette = np.asarray(model)[:, :, 3] >= 128
    scale = np.sqrt(target.sum() / silhouette.sum())
    points = {
        k: (np.array(v) * [1, -1] + 1) * (SIZE * scale / 2)
        for k, v in capture['points'].items()
        if v is not None
    }
    offset = np.array(grip) - points['grip']
    p = {k: v + offset for k, v in points.items()}
    # Include spill beyond the drawing in the union and leave room to see it.
    margin = 96
    ref = Image.fromarray(
        np.pad(np.asarray(ref), ((margin, margin), (margin, margin), (0, 0)), constant_values=255)
    )
    target = np.pad(target, margin)
    offset += margin
    fit = model.transform(
        ref.size,
        Image.Transform.AFFINE,
        (1 / scale, 0, -offset[0] / scale, 0, 1 / scale, -offset[1] / scale),
        Image.Resampling.BILINEAR,
    )
    overlap = (target & (np.asarray(fit)[:, :, 3] >= 128)).sum()
    iou = overlap / (target.sum() + silhouette.sum() * scale**2 - overlap)
    bg = Image.new('RGB', (ref.width * 2, ref.height), 'white')
    bg.paste(ref)
    bg.paste(fit, (ref.width, 0), fit)
    bg.save(out / f'scratch-{i}.png')
    # Compare both direction and projected reach (foreshortening).
    face = p['tip'] - p['eye']
    expected = np.subtract(tip, eye)

    def angle(v):
        return np.degrees(np.arctan2(-v[1], v[0]))

    pitch = angle(face) - angle(expected)
    pitch = (pitch + 180) % 360 - 180
    head = np.exp(-abs(pitch) / 45 - abs(np.linalg.norm(face) - np.linalg.norm(expected)) / 150)
    # Units for residuals are fractions of grip-to-crown height.
    h = grip[1] + margin - np.where(target)[0].min()
    foot_error = wing_error = visible = None
    if toe is None or primary is None:
        delta = np.abs(np.asarray(model, dtype=float) - np.asarray(decode(capture['hidden'])))
        visible = (delta.max(axis=2) > 20).sum() / silhouette.sum()
    if toe is not None:
        foot_error = np.linalg.norm(p['toe'] - p['jaw'] - np.subtract(toe, jaw)) / h
        foot = np.exp(-foot_error / 0.20)
    else:
        foot = np.exp(-visible / 0.01)
    if primary is not None:
        wing_error = (p['primary'][1] - primary[1]) / h if 'primary' in p else 1.0
        wing = np.exp(-abs(wing_error) / 0.20)
    else:
        wing = np.exp(-visible / 0.05)
    total = 45 * iou + 25 * head + 15 * foot + 15 * wing
    return {
        'time_s': round(23 + t / 60, 6),
        'score': round(total, 2),
        'silhouette': iou,
        'direction': head,
        'toe_jaw': foot,
        'wing_drop': wing,
        'pitch_error_deg': pitch,
        'toe_jaw_error_h': foot_error,
        'wing_drop_error_h': wing_error,
        'exposed_fraction': visible,
        'projected': {k: v.round(2).tolist() for k, v in p.items()},
    }


async def run(html, out):
    source = still_pose(html.read_text())
    for key, insert in [
        ("$('msg').style.display='none';", HOOK),
        ('poseBill=makeMouth', 'window.horn=billGeometry.attributes.position;'),
    ]:
        if source.count(key) != 1:
            raise ValueError(f'Check scratch hook at {key}')
        source = source.replace(key, insert + key)
    out.mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=GL_ARGS)
        pg = await browser.new_page()
        pg.on('pageerror', lambda e: errors.append(str(e)))
        pg.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        await pg.route(
            'http://mona.local/index.html**', lambda q: q.fulfill(body=source, content_type='text/html')
        )
        await pg.route(
            'http://mona.local/model/*',
            lambda q: q.fulfill(path=str(HERE.parents[1] / 'model' / q.request.url.split('/')[-1])),
        )
        await pg.goto('http://mona.local/index.html?dev=1')
        await pg.wait_for_function('()=>!!window.startScratch')
        await pg.evaluate('startScratch', SIZE)
        previous = 0
        for i, key in enumerate(KEYS, 1):
            shot = await pg.evaluate('([n,b])=>captureScratch(n,b)', [(key[0] - previous) * 4, i == 1])
            previous = key[0]
            result = measure(i, key, shot, out)
            results.append(result)
            print(f'{i}: {result["score"]:.2f}')
        await browser.close()
    if errors:
        raise RuntimeError(errors)
    mean = round(np.mean([v['score'] for v in results]), 2)
    print(f'Mean {mean:.2f}')
    (out / 'scratch.json').write_text(json.dumps({'mean': mean, 'poses': results}, indent=2) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--html', type=Path, default=HERE.parents[1] / 'index.html')
    ap.add_argument('--out', type=Path, default=HERE / 'out')
    args = ap.parse_args()
    asyncio.run(run(args.html, args.out))
