"""Deterministic preening evaluation. Run python3 tools/score/preen.py.

Replay the button at 60 Hz. Frame numbers select moments in the real animation,
not separate poses. The camera is fixed; fit only translation and uniform scale
as in score.py. 35 silhouette IoU, 15 bill position, 20 head direction, 15
pattern, 15 colour. Mechanics and timing are independent diagnostics, not
bonuses to the visual score. All distances in the motion log use model units.
"""
import argparse
import asyncio
import io
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright
from scipy import ndimage as ndi
from scipy.signal import find_peaks

import score

HERE = Path(__file__).resolve().parent
FPS = 60
SIZE = 480
# Annotations on the approved drawings in a 396-square coordinate system.
# Elevation, crown, bill tip, and visible eye (index, centre). For two hidden
# bills mark the contact region under the wing, with wider position tolerance.
TARGET = {
    'breast': (5, (144, 37), (207, 167), (1, (199, 88))),
    'shoulder': (5, (169, 26), (247, 119), None),
    'primaries': (10, (226, 44), (208, 126), None),
    'under-wing': (10, (132, 142), (150, 84), None),
    'ruffle': (10, (220, 50), (159, 192), (1, (245, 106))),
    'scratch': (10, (165, 38), (294, 18), (0, (191, 29))),
}

# Instrument only the isolated judge page. Replaying the original three-site
# draft uses its breast, right back, flank (twice), shake and standing frames.
HOOK = r"""
const poseFrames=typeof preenFrames==='undefined'?
  {breast:64,shoulder:201,primaries:368,'under-wing':406,ruffle:527,scratch:0}:preenFrames;
let tick=0;
const trace=[];
const tip=joint=>{
  const p=billTip.clone();
  if(env.jaw) p.applyMatrix4(joint.matrix);
  return p.applyMatrix4(headG.matrix);
};
function landmarks(){
  function screen(p){
    const v=body.localToWorld(p).project(camera);
    return [(1+v.x)*.5,(1-v.y)*.5];
  }
  return [screen(new V3(0,.287,.137).applyMatrix4(headG.matrix)),screen(tip(upperJaw)),
    ...eyesB.map(e=>screen(e.clone().sub(NP).applyMatrix4(headG.matrix)))];
}
const va=new V3(),vb=new V3(),vc=new V3(),refN=new V3(),avg=new V3();
function faceNormal(P,a,b,c){
  va.fromArray(P,a);
  return vb.fromArray(P,b).sub(va).cross(vc.fromArray(P,c).sub(va));
}
// Check winding against transported bind normals, or analytic sweep normals
// on the dynamic neck. A rigid half-turn is not a triangle inversion.
function inverted(mesh,bind){
  const p=mesh.attributes.position.array,n=mesh.attributes.normal.array;
  const I=mesh.index.array,q=headG.quaternion;
  let count=0;
  for(let i=0;i<I.length;i+=3){
    const a=3*I[i],b=3*I[i+1],c=3*I[i+2];
    if(bind){
      refN.copy(faceNormal(env.reaching?bind.pos:skin.P0,a,b,c));
      if(env.reaching){
        if(bind.skullSide[I[i]]) refN.applyQuaternion(q);
      }else{
        const w=(skin.W[I[i]]+skin.W[I[i+1]]+skin.W[I[i+2]])/3;
        if(w>0) refN.lerp(avg.copy(refN).applyQuaternion(q),w);
      }
    }else refN.fromArray(n,a).add(va.fromArray(n,b)).add(vb.fromArray(n,c));
    if(faceNormal(p,a,b,c).dot(refN)<0) count++;
  }
  return count;
}
// Test head vertices against torso cross-sections. Rasterise both sides of
// the torso along X on a .01 grid. Ignore the deliberately buried collar
// rims, the connector itself and feather shells. Depth is lateral overlap,
// not the shortest exit distance. This is a sampled test, not a proof.
// A hollow under a bow can have more than two crossings per ray. Pair
// adjacent crossings instead of filling between the two outermost hits.
const side=256, hits=Array.from({length:side*side},()=>[]);
function overlap(bind){
  const pos=skinGeo.attributes.position.array,I=bind.cut.array;
  for(const row of hits) row.length=0;
  for(let i=0;i<I.length;i+=3){
    if(bind.skullSide[I[i]]) continue;
    const a=3*I[i],b=3*I[i+1],c=3*I[i+2];
    const y=100*pos[a+1]+100,z=100*pos[a+2]+140;
    const u=100*(pos[b+1]-pos[a+1]),v=100*(pos[b+2]-pos[a+2]);
    const w=100*(pos[c+1]-pos[a+1]),t=100*(pos[c+2]-pos[a+2]);
    const det=u*t-v*w;
    if(Math.abs(det)<1e-8) continue;
    for(let j=Math.ceil(y+Math.min(0,u,w));j<=y+Math.max(0,u,w);j++){
      for(let k=Math.ceil(z+Math.min(0,v,t));k<=z+Math.max(0,v,t);k++){
        const f=((j-y)*t-(k-z)*w)/det,g=((k-z)*u-(j-y)*v)/det;
        if(f<0||g<0||f+g>1) continue;
        const x=pos[a]+(pos[b]-pos[a])*f+(pos[c]-pos[a])*g,h=j*side+k;
        hits[h].push(x);
      }
    }
  }
  let max=0;
  for(const i of skin.idx){
    if(!bind.skullSide[i] || collarLevel(va.fromArray(skin.P0,3*i))<.08) continue;
    const h=Math.round(pos[3*i+1]*100+100)*side+Math.round(pos[3*i+2]*100+140);
    // Odd counts indicate an open rim (no closed inside interval).
    const row=hits[h];
    if(!row.length || row.length%2) continue;
    row.sort((a,b)=>a-b);
    for(let l=0;l<row.length;l+=2){
      max=Math.max(max,Math.min(row[l+1]-pos[3*i],pos[3*i]-row[l]));
    }
  }
  return max;
}
function sample(){
  const site=preen?.contact?.site;
  const distance=site?Math.min(site.sample(tip(upperJaw)),site.sample(tip(lowerJaw))):null;
  const bodyFlips=inverted(skinGeo,neck.bind);
  const neckFlips=env.reaching?inverted(neck.geo):0;
  trace.push({frame:tick,site:site?.name??null,side:site?Math.sign(preen.contact.hit.x):0,
    distance,bodyFlips,neckFlips,overlap:env.reaching?overlap(neck.bind):0,
    jaw:env.jaw,rotation:headG.quaternion.toArray()});
}
function advance(n){
  if(n<tick) throw Error('Replay poses in chronological order');
  if(!tick) preenButton.click();
  while(tick<n){frame();tick++;if(window.auditMotion) sample();}
}
window.preenPose=name=>{advance(poseFrames[name]);return landmarks();};
window.preenSchedule=poseFrames;
window.finishPreen=()=>{
  while((preen||shake.t>=0)&&tick<3600) advance(tick+1);
  if(preen||shake.t>=0) throw Error('Preening did not finish');
  return trace;
};
"""

async def capture(path, out, visual_only):
    start = "$('msg').style.display='none';"
    src = path.read_text().replace(start, HOOK + start, 1)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=score.GL_ARGS)
        pg = await score.open_page(browser, score.prep(src))
        # Shader compilation failures appear as console errors, not
        # page exceptions. Do not score a partially rendered bird.
        pg.on('console', lambda m: pg.errs.append(m.text) if m.type == 'error' else None)
        frames = await pg.evaluate('window.preenSchedule')
        await pg.evaluate('flag=>window.auditMotion=flag', not visual_only)
        results = {}
        for name in sorted(TARGET, key=frames.get):
            el = math.radians(TARGET[name][0])
            score.VIEWS[name] = ((0, math.sin(el), math.cos(el)), (0, 1, 0))
            await score.set_view(pg, name)
            points = await pg.evaluate('name=>window.preenPose(name)', name)
            png = await score.shoot(pg)
            (out / f'model-preen-{name}.png').write_bytes(png)
            results[name] = compare(name, Image.open(io.BytesIO(png)), points, out)
            results[name]['frame'] = frames[name]
        trace = [] if visual_only else await pg.evaluate('window.finishPreen()')
        await browser.close()
        if pg.errs:
            raise RuntimeError(pg.errs)
    return results, trace


def agreement(p, q):
    # Cosine with a floor at right angles. Penalise collapsed vectors too.
    return max(0., float(p @ q) / max(1., np.linalg.norm(p) * np.linalg.norm(q)))


def compare(name, image, points, out):
    ref = np.asarray(Image.open(HERE / 'target' / f'preen-{name}.png').convert('RGB'), float)
    model = np.asarray(image.convert('RGBA'), float)
    rm, mm = score.ref_mask(ref), model[..., 3] > 128
    model = 255 + (model[..., :3] - 255) * model[..., 3:] / 255
    # Centre on the silhouette centroid. Pad enough for outstretched limbs.
    kr, km = score.scales(rm, mm, SIZE)
    size = SIZE * 3 // 2
    xr, xm = score.place_xf(rm, kr, size), score.place_xf(mm, km, size)
    rr, rm = score.place(ref, rm, kr, size)
    mr, mm = score.place(model, mm, km, size)
    overlap = rm & mm
    iou = float(overlap.sum() / (rm | mm).sum())
    core = ndi.binary_erosion(overlap, iterations=6)

    def smooth(rgb):
        return score.lab(ndi.gaussian_filter(rgb, (1.44, 1.44, 0)))

    _, de, pattern = score.markings(smooth(rr), smooth(mr), core, 6)
    _, crown, tip, eye = TARGET[name]
    rp = [crown, tip] + ([eye[1]] if eye else [])
    mp = points[:2] + ([points[2 + eye[0]]] if eye else [])
    r = np.array([score.to_canvas(xr, *p) for p in np.array(rp) * len(ref) / 396])
    m = np.array([score.to_canvas(xm, *p) for p in np.array(mp) * image.width])
    error = float(np.linalg.norm(r[1] - m[1]) / (.8 * SIZE))
    hidden = name in ('primaries', 'under-wing')
    position = max(0., 1 - error / (.45 if hidden else .30))
    direction = agreement(r[1] - r[0], m[1] - m[0])
    if eye:
        direction = .6 * direction + .4 * agreement(r[1] - r[2], m[1] - m[2])
    total = 35*iou + 15*position + 20*direction + 15*pattern + 15*max(0., 1 - de/30)
    sil = np.full_like(rr, 238, dtype=np.uint8)
    sil[overlap] = 180
    sil[rm & ~mm], sil[mm & ~rm] = (255, 198, 175), (164, 208, 255)
    overlay = Image.fromarray(sil)
    draw = ImageDraw.Draw(overlay)
    for landmarks, colour in [(r, '#b32a12'), (m, '#144196')]:
        draw.line(list(map(tuple, landmarks)), fill=colour, width=2)
        for (x, y), radius in zip(landmarks, (5, 3, 2)):
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=colour)
    sheet = np.hstack([rr, mr, overlay]).astype(np.uint8)
    Image.fromarray(sheet).save(out / f'preen-{name}.png')
    return dict(score=round(total, 2), iou=round(iou, 4), tip_error=round(error, 4),
                tip_occluded=hidden, direction=round(direction, 4),
                pattern=round(pattern, 4), colour_dE=round(de, 2))


def diagnose(trace):
    sites = Counter()
    runs, checks, speeds, periods, sides = [], [], [], [], []
    prev = None
    for site, frames in groupby(trace, lambda f: f['site']):
        part = list(frames)
        if not site:
            continue
        sites[site] += len(part)
        sides.append(part[0]['side'])
        runs.append(len(part) / FPS)
        peaks, _ = find_peaks([0] + [f['jaw'] for f in part] + [0], prominence=.015)
        periods.extend(np.diff(peaks) / FPS)
        if prev:
            # Include lift and approach in the interval between contacts.
            gap = trace[prev['frame']-1:part[0]['frame']]
            checks.append((len(gap)-2) / FPS)
            q = np.array([f['rotation'] for f in gap])
            steps = 2*np.degrees(np.arccos(np.clip(abs((q[:-1]*q[1:]).sum(1)), 0, 1)))
            if steps.sum() > 45:
                # Fastest contiguous 100 ms of the turn.
                speeds.append(float(np.convolve(steps, np.ones(6), 'valid').max()*10))
        prev = part[-1]

    def median(a):
        return round(float(np.median(a)), 4) if len(a) else None

    distances = [f['distance'] for f in trace if f['distance'] is not None]
    flips = [f['bodyFlips'] + f['neckFlips'] for f in trace]
    timing = dict(targets=dict(run_s=.375, check_s=.25, turn_deg_s=[750, 850],
                               nibble_hz=6.7, longest_site='under-wing'),
                  runs=len(runs), run_s=median(runs), check_s=median(checks),
                  turn_deg_s=median(speeds), nibble_hz=median(1/np.array(periods)),
                  site_s={k: round(v/FPS, 3) for k, v in sites.items()},
                  longest_site=sites.most_common(1)[0][0] if sites else None,
                  side_changes=int(np.count_nonzero(np.diff(sides))))
    timing['delta'] = {key: round(timing[key] - timing['targets'][key], 4)
                       if timing[key] is not None else None
                       for key in ('run_s', 'check_s', 'nibble_hz')}
    low, high = timing['targets']['turn_deg_s']
    timing['turn_in_range'] = bool(speeds) and low <= timing['turn_deg_s'] <= high
    timing['longest_site_matches'] = timing['longest_site'] == timing['targets']['longest_site']
    mechanics = dict(frames=len(trace), contact_frames=len(distances),
                     tip_range=[round(fn(distances), 6) for fn in (min, max)] if distances else [],
                     max_inverted=max(flips), inverted_frames=sum(v > 0 for v in flips),
                     max_head_overlap=round(max(f['overlap'] for f in trace), 6),
                     overlap_frames=sum(f['overlap'] > 0 for f in trace))
    return timing, mechanics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html', type=Path, default=HERE.parents[1] / 'index.html')
    parser.add_argument('--out', type=Path, default=HERE / 'out')
    parser.add_argument('--visual-only', action='store_true', help='Skip motion diagnostics')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    poses, trace = asyncio.run(capture(args.html, args.out, args.visual_only))
    total = round(sum(p['score'] for p in poses.values()) / len(poses), 2)
    report = dict(total=total, poses=poses)
    if trace:
        report['timing'], report['mechanics'] = diagnose(trace)
        (args.out / 'preen-motion.json').write_text(json.dumps(trace))
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / 'preen.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
