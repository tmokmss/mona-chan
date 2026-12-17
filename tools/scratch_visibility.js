// Loaded only in the offline capture, with the six review cameras.
// Difference images keep partially covered edge pixels, including MSAA.
const foot = asset('Feet').geometry;
const skinIndices = foot.attributes.skinIndex;
function firstVertex(name) {
  const joint = skeleton.bones.indexOf(bones[name]);
  for (let i=0; i<skinIndices.count; i++) {
    if (skinIndices.getX(i) === joint) return i;
  }
  throw Error('No skin for ' + name);
}
const femur = firstVertex('FemurL'), shin = firstVertex('TibiotarsusL');
if (shin-femur !== 65*18) throw Error('Check the sweep layout in feet.py');
const original = foot.index;
function omitBand(first, end) {
  // Collapse whole triangles only. Keep index count and draw order fixed.
  const ix = original.array.slice();
  for (let i=0; i<ix.length; i+=3) {
    if (Math.min(ix[i],ix[i+1],ix[i+2]) >= first &&
        Math.max(ix[i],ix[i+1],ix[i+2]) < end) {
      ix[i+1] = ix[i+2] = ix[i];
    }
  }
  return new THREE.BufferAttribute(ix, 1);
}
const rim = omitBand(femur,shin+18*2), band = omitBand(femur,shin+18*40);
// feet.py sweeps the curved hock between .315 and .411 of the 160
// segments. Include both boundary rings, excluding the straight blade.
const firstBend = shin + 18*Math.floor(.315*160);
const lastBend = shin + 18*Math.ceil(.411*160);
const bend = omitBand(firstBend,lastBend+18);
const face = [...globes.map(g=>g.parent), window.auditClosed, upperJaw, lowerJaw];
const wing = [wings.L.mesh, asset('MantleL'), body.getObjectByName('UnderwingL')].filter(Boolean);
const gl=renderer.getContext(), width=size*3, height=size*2;
const reference=new Uint8Array(width*height*4), probe=reference.slice();
const read=buf=>gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,buf);
function compare(draw, objects=[]) {
  const visible=objects.map(o=>o.visible);
  for(const obj of objects) obj.visible=false;
  draw();
  read(probe);
  objects.forEach((o,i)=>o.visible=visible[i]);
  const results=cameras.map(()=>({pixels:0,rows:0,peak:0}));
  for (let y=0; y<height; y++) {
    for (let x=0; x<3; x++) {
      const cell=results[(y<size?3:0)+x];
      let n=0;
      for(let i=(y*width+x*size)*4, end=i+4*size; i<end; i+=4) {
        const delta=Math.max(Math.abs(probe[i]-reference[i]),
                             Math.abs(probe[i+1]-reference[i+1]),
                             Math.abs(probe[i+2]-reference[i+2]));
        if (delta) n++;
        cell.peak=Math.max(cell.peak,delta);
      }
      if (n) cell.rows++;
      cell.pixels+=n;
    }
  }
  return results;
}
window.auditScratch = steps=>{
  const draw=()=>window.orbitFrame({steps:0,geometry:false});
  window.orbitFrame({steps,geometry:false});
  read(reference);
  // The first rings become ordinary perched scales during re-gripping.
  // Test the wider band only when the shin is fully extended.
  foot.setIndex(asset('Feet').morphTargetInfluences[1]>=.9999 ? band : rim);
  const leg=compare(draw);
  foot.setIndex(bend);
  const hock=compare(draw);
  foot.setIndex(original);
  return {leg,hock,face:compare(draw,face),wing:compare(draw,wing),raking:!!scratch?.motion?.chin && scratch.motion.arch>.99};
};
