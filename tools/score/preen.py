"""Deterministic preening evaluation. Run python3 tools/score/preen.py.

Replay the button at 60 Hz. Frame numbers select moments in the real animation,
not separate poses. The camera is fixed; fit only translation and uniform scale
as in score.py. 35 silhouette IoU, 15 bill position, 20 head direction, 15
pattern, 15 colour. Mechanics and timing are independent diagnostics, not
bonuses to the visual score. All distances in the motion log use model units.
--vlm adds an independent, non-deterministic visual review in preen-vlm.json.
"""
import argparse
import asyncio
import io
import json
import math
import subprocess
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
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
  // Include the replacement flank, which shares the body vertex buffer.
  const I=bind&&env.reaching?bind.cut.array:mesh.index.array,q=headG.quaternion;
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
// A dorsal wing is part of the neutral skin. Measure the fraction of
// the marked back surface still drawn there when that side opens. Check
// original mesh indices, independently of the paint on those triangles.
function inspectWings(name){
  const seen=new Set(skinGeo.index.array);
  const inverse=body.matrixWorld.clone().invert();
  const center=skull.clone().applyMatrix4(headG.matrix);
  // A rigid hinge alone can pass while the breast is compressed away
  // from it. Look for a patch of contact on the posed skin, away from
  // the head and tail. Bin vertices by distance to avoid all pairs.
  const cells=new Map(), radius=.018;
  const cell=(x,y,z)=>x*65536+y*256+z;
  const bucket=p=>cell(Math.floor(p.x/radius),Math.floor(p.y/radius),Math.floor(p.z/radius));
  const shoulder=p=>Math.abs(p.x)>.08 && p.z>-.075 && p.z<.39 && p.y>-.045;
  for(const i of skin.idx){
    if(neck.bind.skullSide[i]) continue;
    const p=new V3().fromBufferAttribute(skinGeo.attributes.position,i);
    if(!shoulder(p)) continue;
    const key=bucket(p);
    if(!cells.has(key)) cells.set(key,[]);
    cells.get(key).push(p);
  }
  function touches(p){
    if(!shoulder(p)) return false;
    const base=bucket(p);
    for(let x=-1;x<=1;x++) for(let y=-1;y<=1;y++) for(let z=-1;z<=1;z++){
      const row=cells.get(base+cell(x,y,z));
      if(row && row.some(q=>p.distanceToSquared(q)<radius*radius)) return true;
    }
    return false;
  }
  const result=[];
  for(const sign of [-1,1]){
    const side=sign>0?'left':'right';
    const expected=({shoulder:1,primaries:1,'under-wing':-1,scratch:1})[name];
    const active=expected===sign || name==='ruffle';
    let total=0,retained=0;
    const p=new V3(),rest=new V3();
    for(let i=0;i<skin.W.length;i++){
      rest.fromArray(skin.P0,3*i);
      if(sign*rest.x<.09 || rest.z<-.44 || rest.z>.04 || rest.y<.54*rest.z-.022) continue;
      total++;
      p.fromBufferAttribute(skinGeo.attributes.position,i);
      if(seen.has(i) && p.distanceTo(rest)<.09) retained++;
    }
    const folded=retained/total;
    // Traverse real geometry rather than taking the pose label as proof
    // of a lift. Older rigs use unnamed groups for articulated wings.
    const root=body.children.find(o=>o.isGroup && o!==headG && o!==neck.group &&
      Math.sign(o.position.x)===sign);
    let highest=-Infinity,front=-Infinity,above=0,gap=Infinity,contact=0;
    const geometries=new Set();
    root?.traverseVisible(o=>{
      if(!o.isMesh || geometries.has(o.geometry)) return;
      geometries.add(o.geometry);
      const matrix=inverse.clone().multiply(o.matrixWorld);
      const geo=o.geometry;
      const indices=geo.index?new Set(geo.index.array):Array(geo.attributes.position.count).keys();
      const hinge=new V3(.29*sign,.265,.30);
      for(const i of indices){
        p.fromBufferAttribute(geo.attributes.position,i).applyMatrix4(matrix);
        if(touches(p)) contact++;
        highest=Math.max(highest,p.y);
        front=Math.max(front,p.z);
        // A back hinge sits near the high point of the folded wing.
        gap=Math.min(gap,p.distanceTo(hinge));
        if(p.y>center.y+.13 && Math.hypot(p.x-center.x,p.z-center.z)<.185) above++;
      }
    });
    const present=geometries.size>0;
    const arch=name==='under-wing' && active;
    const checks={
      attached:present && gap<.125 && front<=.49 && contact>=12,
      uncovered:folded<.25,
      ...(arch?{over_head:sign*center.x>.045 && above>0}:{}),
    };
    const round=v=>Number.isFinite(v)?+v.toFixed(4):null;
    result.push({side,expected_open:active,present,folded_fraction:round(folded),
      join_vertices:contact,forward_z:round(front),hinge_distance:round(gap),peak_y:round(highest),
      ...(arch?{vertices_over_head:above}:{}),...(active?checks:{}),
      pass:active?Object.values(checks).every(Boolean):!present && folded>.75});
  }
  return result;
}
window.inspectWings=inspectWings;

// Render head / occluder IDs through the real skinned meshes, feather
// cutouts and translucent down. The moving collar and wings occlude the
// head. Count only the skull side of the seam, its plumage and facial parts.
function headMeter(){
  const w=201,h=171,views={
    front:[0,4,2.08,0,.01,.38],quarter:[42,6,2.16,.05,.015,.345],
    side:[-90,5,2.3,0,.025,.11],back:[-164,16,2.46,0,-.074,.203]
  };
  const cameras=Object.values(views).map(([az,el,size,x,y,z])=>{
    const a=az*Math.PI/180,b=el*Math.PI/180,origin=new V3(x,y,z);
    const c=new THREE.PerspectiveCamera(2*Math.atan(size/13)*180/Math.PI,w/h,.016,100);
    c.position.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))
      .multiplyScalar(6.5).add(origin);
    c.lookAt(origin);
    return c;
  });
  const width=w*cameras.length, target=new THREE.WebGLRenderTarget(width,h);
  const pixels=new Uint8Array(4*width*h),cache=new Map();
  const label=Float32Array.from(bindCollar().skullSide);
  skinGeo.setAttribute('skullID',new THREE.BufferAttribute(label,1));
  function matte(o){
    let parent=o;
    while(parent && parent!==headG) parent=parent.parent;
    const kind=o.geometry===skinGeo?'skin':parent?'head':'occluder';
    const src=o.material,key=kind+src.uuid;
    if(cache.has(key)) return cache.get(key);
    const mat=src.clone();
    if(src.isShaderMaterial) mat.uniforms=src.uniforms;
    mat.customProgramCacheKey=()=>key;
    mat.onBeforeCompile=(shader,r)=>{
      src.onBeforeCompile(shader,r);
      if(kind==='skin'){
        shader.vertexShader='attribute float skullID; varying float vSkull;\n'+
          shader.vertexShader.replace(/void\s+main\s*\([^)]*\)\s*{/, '$& vSkull=skullID;');
        shader.fragmentShader='varying float vSkull;\n'+shader.fragmentShader;
      }
      const id=kind==='skin'?'step(.5,vSkull)':kind==='head'?'1.':'0.';
      const f=shader.fragmentShader,i=f.lastIndexOf('}');
      shader.fragmentShader=f.slice(0,i)+'\n gl_FragColor.rgb=vec3('+id+');\n'+f.slice(i);
    };
    cache.set(key,mat);
    return mat;
  }
  return ()=>{
    const old=renderer.getRenderTarget(),auto=renderer.autoClear,restore=[];
    try{
      scene.traverseVisible(o=>{
        if(!o.isMesh) return;
        // Three caches bounds on first draw for depth sorting. Avoid
        // changing which frame the separate pose captures measure.
        restore.push([o,o.material,o.geometry.boundingSphere]);
        o.material=matte(o);
      });
      renderer.autoClear=false;
      renderer.setRenderTarget(target);
      renderer.clear();
      cameras.forEach((c,i)=>{
        target.viewport.set(i*w,0,w,h);
        renderer.setRenderTarget(target);
        renderer.render(scene,c);
      });
      renderer.readRenderTargetPixels(target,0,0,width,h,pixels);
    }finally{
      for(const [o,mat,sphere] of restore){
        o.material=mat;
        o.geometry.boundingSphere=sphere;
      }
      renderer.setRenderTarget(old);
      renderer.autoClear=auto;
    }
    const counts=cameras.map(()=>0);
    for(let i=0;i<width*h;i++) if(pixels[4*i]>127) counts[Math.floor(i%width/w)]++;
    return Object.fromEntries(Object.keys(views).map((v,i)=>[v,counts[i]]));
  };
}
let measureHead,restArea;


function sample(){
  const site=preen?.contact?.site;
  const distance=site?Math.min(site.sample(tip(upperJaw)),site.sample(tip(lowerJaw))):null;
  const bodyFlips=inverted(skinGeo,neck.bind);
  const neckFlips=env.reaching?inverted(neck.geo):0;
  let wingFlips=0;
  if(env.reaching){
    const seen=new Set();
    for(const root of body.children){
      if(!root.isGroup || root===headG || root===neck.group || !root.position.x) continue;
      root.traverseVisible(o=>{
        if(!o.isMesh || seen.has(o.geometry) || !o.geometry.index) return;
        seen.add(o.geometry);
        wingFlips+=inverted(o.geometry);
      });
    }
  }
  trace.push({frame:tick,head_pixels:measureHead(),site:site?.name??null,side:site?Math.sign(preen.contact.hit.x):0,
    distance,bodyFlips,neckFlips,wingFlips,overlap:env.reaching?overlap(neck.bind):0,
    jaw:env.jaw,rotation:headG.quaternion.toArray()});
}
// The two wing studies share a separate replay. The live audit always
// clicks the real button, including when a study has the same timestamp.
window.wingStudies=typeof studyBouts==='undefined'?[]:['primaries','under-wing'];
function advance(n,study=false){
  if(n<tick) throw Error('Replay poses in chronological order');
  if(!tick){
    if(window.auditMotion){measureHead=headMeter();restArea=measureHead();}
    if(study) startPreen(studyBouts);
    else preenButton.click();
  }
  while(tick<n){frame();tick++;if(window.auditMotion) sample();}
}
window.preenPose=name=>{advance(poseFrames[name],window.wingStudies.includes(name));return landmarks();};
window.frozenHeadPixels=()=>{measureHead??=headMeter();return measureHead();};
window.preenSchedule=poseFrames;
window.finishPreen=()=>{
  while((preen||shake.t>=0)&&tick<3600) advance(tick+1);
  if(preen||shake.t>=0) throw Error('Preening did not finish');
  trace[0].rest_pixels=restArea;
  return trace;
};
"""

def ask_vlm(out, poses):
    """Optional stochastic assessment. Keep the deterministic report separate."""
    fields = ('same_activity', 'same_side', 'same_wing_state', 'single_attached_wing_per_side')
    schema = {
        'type': 'object', 'additionalProperties': False, 'required': ['poses'],
        'properties': {'poses': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['name', *fields, 'differences'],
            'properties': {'name': {'type': 'string', 'enum': list(TARGET)},
                           **{k: {'type': 'boolean'} for k in fields},
                           'differences': {'type': 'string'}}}}}}
    prompt = """Judge each pose independently. Each sheet shows a reference drawing (top left),
the corresponding render (top right), then two unmirrored diagnostic views of the same
render from the working side and rear below. The shoulder pair is a rear comparison with
anatomical left on image right. The other pairs are frontal. In the top row, are they
doing the same activity, on the same side, with the same wing state? Check all views
of the model for an extra wing, retained folded wing, detached stump or chest attachment.
For under-wing the head must actually tuck beneath its own raised wing. For primaries
look for a drooping, fanned wing and the head bent to it. For scratch check foot to cheek.
Use false for a missing or clearly different action, side or wing state. Briefly describe
visible differences in Japanese. Sheets in order: """ + ', '.join(TARGET)
    spec = out / 'preen-schema.json'
    spec.write_text(json.dumps(schema))
    response = out / 'preen-response.json'
    images = ','.join(str(out / f'activity-{name}.png') for name in TARGET)
    subprocess.run(['codex', 'exec', '-s', 'read-only', '--skip-git-repo-check',
                    '--output-schema', str(spec), '-o', str(response), '-i', images, '-'],
                   input=prompt, text=True, check=True, capture_output=True, cwd=out)
    rows = json.loads(response.read_text())['poses']
    if len(rows) != len(TARGET) or {row['name'] for row in rows} != set(TARGET):
        raise ValueError('Expected one VLM result per pose')
    for row in rows:
        result = poses[row['name']]
        row['score'] = result['score']
        row['geometry_pass'] = all(w['pass'] for w in result['wings'])
    text = json.dumps(rows, indent=2, ensure_ascii=False)
    (out / 'preen-vlm.json').write_text(text + '\n')
    print(text)


async def activity_sheet(pg, name, out):
    size = SIZE * 3 // 2
    pair = Image.open(out / f'preen-{name}.png').crop((0, 0, 2*size, size))
    sheet = Image.new('RGB', (2*size, 2*size), 'white')
    sheet.paste(pair)
    sign = -1 if name == 'under-wing' else 1
    for i, direction in enumerate([(sign, .12, 0), (0, .16, -1)]):
        v = np.array(direction)
        score.VIEWS['diagnostic'] = (v/np.linalg.norm(v), (0, 1, 0))
        await score.set_view(pg, 'diagnostic')
        rgba = Image.open(io.BytesIO(await score.shoot(pg))).convert('RGBA')
        crop = rgba.crop(rgba.getbbox())
        crop.thumbnail((size-36, size-36), Image.Resampling.LANCZOS)
        sheet.paste(crop, (i*size+(size-crop.width)//2, size+(size-crop.height)//2), crop)
    sheet.resize((1056, 1056), Image.Resampling.LANCZOS).save(out / f'activity-{name}.png')



async def capture(path, out, visual_only, vlm):
    start = "$('msg').style.display='none';"
    src = path.read_text().replace(start, HOOK + start, 1)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(args=score.GL_ARGS)
        async def replay():
            page = await score.open_page(browser, score.prep(src))
            # Shader compilation failures appear as console errors.
            page.on('console', lambda m: page.errs.append(m.text) if m.type == 'error' else None)
            return page

        live = await replay()
        frames = await live.evaluate('window.preenSchedule')
        studies = await live.evaluate('window.wingStudies')
        frozen = await replay() if studies else None
        await live.evaluate('flag=>window.auditMotion=flag', not visual_only)
        results = {}
        for name in sorted(TARGET, key=frames.get):
            pg = frozen if name in studies else live
            el = math.radians(TARGET[name][0])
            # The approved shoulder drawing looks down the back, with
            # Mona's left on screen right. Reflect the rear projection
            # and all its landmarks together, never the source drawing.
            rear = name == 'shoulder'
            score.VIEWS[name] = ((0, math.sin(el), (-1 if rear else 1)*math.cos(el)), (0, 1, 0))
            await score.set_view(pg, name)
            points = await pg.evaluate('name=>window.preenPose(name)', name)
            png = await score.shoot(pg)
            image = Image.open(io.BytesIO(png))
            if rear:
                image = ImageOps.mirror(image)
                points = [(1-x, y) for x, y in points]
            image.save(out / f'model-preen-{name}.png')
            results[name] = compare(name, image, points, out)
            results[name]['camera'] = 'rear_mirrored' if rear else 'front'
            results[name]['wings'] = await pg.evaluate('window.inspectWings', name)
            if vlm:
                await activity_sheet(pg, name, out)
            results[name]['frame'] = frames[name]
            results[name]['source'] = 'study' if name in studies else 'button'
            if name in studies and not visual_only:
                results[name]['head_pixels'] = await pg.evaluate('window.frozenHeadPixels()')
        trace = [] if visual_only else await live.evaluate('window.finishPreen()')
        await browser.close()
        for pg in (live, frozen):
            if pg and pg.errs:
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
    flips = [f['bodyFlips'] + f['neckFlips'] + f['wingFlips'] for f in trace]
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


def visibility(trace, poses):
    """Normalise each view by its own unposed projected head area."""
    rest = trace[0].pop('rest_pixels')
    if not all(rest.values()):
        raise ValueError(f'Empty rest head mask: {rest}')
    limit = .25
    for row in trace:
        row['visible'] = {v: round(row['head_pixels'][v]/ref, 5) for v, ref in rest.items()}

    def minima(rows):
        result = {}
        for view in rest:
            worst = min(rows, key=lambda f: f['visible'][view])
            count = sum(f['visible'][view] < limit for f in rows)
            result[view] = dict(minimum=worst['visible'][view], frame=worst['frame'],
                                below_limit=count, passed=count == 0)
        return result

    for pose in poses.values():
        if pose['source'] == 'study':
            pixels = pose.pop('head_pixels')
            pose['visible'] = {v: round(pixels[v]/ref, 5) for v, ref in rest.items()}
        else:
            pose['visible'] = trace[pose['frame']-1]['visible']
    spans = []
    for site, group in groupby(trace, key=lambda f: (f['site'], f['side'])):
        rows = list(group)
        spans.append(dict(site=site[0] or 'transition', side=site[1], start=rows[0]['frame'],
                          end=rows[-1]['frame'], cameras=minima(rows)))
    worst = minima(trace)
    return dict(limit=limit, rest_pixels=rest, cameras=worst,
                passed=all(d['passed'] for d in worst.values()), spans=spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html', type=Path, default=HERE.parents[1] / 'index.html')
    parser.add_argument('--out', type=Path, default=HERE / 'out')
    parser.add_argument('--visual-only', action='store_true', help='Skip motion diagnostics')
    parser.add_argument('--vlm', action='store_true', help='Also review the activity and wings with Codex CLI')
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    poses, trace = asyncio.run(capture(args.html, args.out, args.visual_only, args.vlm))
    total = round(sum(p['score'] for p in poses.values()) / len(poses), 2)
    report = dict(total=total, poses=poses)
    if trace:
        report['visibility'] = visibility(trace, poses)
        report['timing'], report['mechanics'] = diagnose(trace)
        (args.out / 'preen-motion.json').write_text(json.dumps(trace))
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / 'preen.json').write_text(text + '\n')
    print(text)
    if args.vlm:
        ask_vlm(args.out, poses)
    if trace and not report['visibility']['passed']:
        raise SystemExit('Head visibility below 25% in the review cameras. See preen.json.')


if __name__ == '__main__':
    main()
