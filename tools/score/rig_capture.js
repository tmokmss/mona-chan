// Injected by rig.py only. Keep the production render loop and IK unchanged.
const encode = array => {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  let text = '';
  for (let offset=0; offset<bytes.length; offset+=24576)
    text += String.fromCharCode(...bytes.subarray(offset,offset+24576));
  return btoa(text);
};
const surfaces = {Plumage:skinMesh};
for (const key of ['Feet','FlankL','FlankR','LiningL','LiningR','FlightsL','FlightsR'])
  surfaces[key] = asset(key);

window.rigTopology = () => {
  const geometry = {};
  for (const [name,m] of Object.entries(surfaces)) {
    const {index,attributes:a} = m.geometry;
    geometry[name] = {
      index: encode(new Uint32Array(index.array)),
      joints: encode(new Uint16Array(a.skinIndex.array)),
      weights: encode(a.skinWeight.array),
      source: m.userData.source,
    };
  }
  return {geometry, bones:skeleton.bones.map(b=>b.name), mantle:encode(skin.W), checks};
};

function standingSlip() {
  let distance=0;
  for (let i=1;i<=4;i++) {
    for (let b=bones['Toe'+i+'_1R'];b;b=b.children[0]) {
      const tip=new V3(...b.userData.tip);
      const posed=tip.clone().applyMatrix4(b.matrixWorld);
      distance=Math.max(distance,posed.distanceTo(tip.add(bindPoint(b))));
    }
  }
  return distance;
}
function clawDistance(point) {
  const claw=bones.Claw3L;
  const tip=new V3(...claw.userData.tip).applyMatrix4(claw.matrixWorld);
  return tip.distanceTo(point.clone().sub(NP).applyMatrix4(headG.matrixWorld));
}

// Check the complete sweep at sub-frame resolution, even between
// expensive mesh snapshots. Measure the solved chain, after skinning.
function sampleRake() {
  const stats=window.scratchStats;
  stats.ticks++;
  stats.max_slip=Math.max(stats.max_slip,standingSlip());
  const a=scratch?.motion;
  if(!a?.chin || a.r.out>1e-6) return;
  const i=sweepTimes.findIndex(end=>a.t<=end);
  const gap=clawDistance(a.chin);
  const stroke=stats.strokes[i];
  stroke.samples++;
  stroke.max_gap=Math.max(stroke.max_gap,gap);
}

function advance(action,steps) {
  if (action==='scratch') {
    scratchButton.click();
    window.scratchStats={
      ticks:0, max_slip:0,
      strokes:sweepTimes.map(t=>({outward_s:+t.toFixed(6), samples:0, max_gap:0})),
    };
    clock.getDelta=()=>1/240;
  }
  if (checks.includes(action)) window.rigPose(action);
  if (action==='reset') window.rigPose('');
  if (['glance','tilt'].includes(action)) {
    idleEl.checked=true;
    Object.assign(head,{ty:action==='glance' ? .66 : -.1,tr:action==='tilt' ? .37 : 0,tp:-.08,next:Infinity});
  }
  if (action==='level') idleEl.checked=false;
  if (action==='blink') blink.t=0;
  if (action==='wind') { windEl.value=.89; wdirEl.value=60; }
  if (action==='calm') windEl.value=0;
  if (action==='pet') {
    const contact=new V3(.11,.13,.86).applyMatrix4(body.matrixWorld);
    for (const layer of layers) layer.pet(contact,new V3(0,2,3),.32);
  }
  if (action.startsWith('b') && action!=='blink' && action!=='breast') $(action).click();
  for (let i=0; i<steps; ++i) {
    frame();
    if(window.scratchStats) sampleRake();
  }
}

window.rigSample = (action,steps,size,span) => {
  advance(action,steps);
  if (!size) return;
  const inv=body.matrixWorld.clone().invert(), v=new V3();
  const vertices={}, visible=[];
  // Get the actual skinned surface (including corrective shapes). Hidden
  // panels are also sampled so each has a neutral reference of its own.
  for (const [name,m] of Object.entries(surfaces)) {
    const g=m.geometry, a=g.attributes, x=new Float32Array(3*a.position.count);
    const mtx=inv.clone().multiply(m.matrixWorld);
    if (m.visible) visible.push(name);
    for (let i=0;i<a.position.count;i++) {
      m.getVertexPosition(i,v);
      if (m!==skinMesh && a.loft) v.addScaledVector(dir.fromBufferAttribute(a.loft,i),uLoft.value);
      v.applyMatrix4(mtx).toArray(x,3*i);
    }
    vertices[name]=encode(x);
  }
  const transforms=skeleton.bones.map((b,i)=>inv.clone().multiply(b.matrixWorld)
    .multiply(skeleton.boneInverses[i]).elements);
  const angles={}, points={};
  for (const b of skeleton.bones) {
    angles[b.name]=THREE.MathUtils.radToDeg(b.quaternion.angleTo(restRotation));
    points[b.name]=new V3().setFromMatrixPosition(b.matrixWorld).applyMatrix4(inv).toArray();
  }
  const bill=[];
  const {position:P,billSurface:channel}=window.rigBill.attributes;
  for (let i=0;i<P.count;i+=13) {
    const horn=channel.getW(i)>.5?lowerJaw:upperJaw;
    v.fromBufferAttribute(P,i).applyMatrix4(env.jaw?horn.matrixWorld:headG.matrixWorld);
    bill.push(...v.applyMatrix4(inv).toArray());
  }
  // Inspect the actual instance transforms, including the unstacked webs.
  const fan=layers[2].mesh, instance=new THREE.Matrix4(), tips=[];
  for (let i=0;i<fan.count;i++) {
    fan.getMatrixAt(i,instance);
    tips.push(v.set(0,1,-.03).applyMatrix4(instance).x);
  }
  const fanWidth=Math.max(...tips)-Math.min(...tips);
  let pinError=null, clawGap=null;
  if (scratch||preview==='chin'||preview==='stand') {
    pinError=standingSlip();
    if (scratch?.motion?.chin) clawGap=clawDistance(scratch.motion.chin);
  }
  const views={};
  for (const [view,x,z] of [['front',0,1],['side',1,0],['back',0,-1]]) {
    camera.aspect=1; camera.near=.1; camera.far=100;
    camera.fov=2*Math.atan(span/22)*180/Math.PI;
    camera.updateProjectionMatrix();
    camera.position.set(x,.06,z).multiplyScalar(11); camera.position.y-=.098;
    camera.lookAt(0,-.098,0);
    renderer.render(scene,camera);
    views[view]={
      png:renderer.domElement.toDataURL('image/png').split(',')[1],
      clip:camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse).multiply(body.matrixWorld).elements,
    };
  }
  return {vertices,visible,transforms,angles,points,views,fanWidth,pinError,clawGap,bill:encode(new Float32Array(bill)),
    head:skullRotation.toArray(),blink:blink.closed,puff:env.loft,
    neckResidual:skullPoint.distanceTo(joints[6])};
};
