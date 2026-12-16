// Injected by rig.py only. Keep the production render loop and IK unchanged.
const encode = array => {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  let text = '';
  for (let offset=0; offset<bytes.length; offset+=24576)
    text += String.fromCharCode(...bytes.subarray(offset,offset+24576));
  return btoa(text);
};
const surfaces = {Plumage:skinMesh};
for (const key of ['Feet','Rump','Rectrices','FlankL','FlankR','FlightsL','FlightsR'])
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
      feathers: m.userData.feathers,
      stride: m.userData.verticesPerFeather,
      columns: m.userData.columns, normal: m.userData.normal,
      grid: m.userData.vanes && [m.userData.vanes.length, m.userData.rows, m.userData.columns],
    };
  }
  return {geometry, sculpt:encode(sculptRest.array), bones:skeleton.bones.map(b=>b.name), mantle:encode(skin.W), checks};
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

// Use the solved skeleton, independently of the pad target or curl
// controls. A single well-aimed claw can hide an inverted or splayed foot.
function footOrientation(point) {
  const at=b=>new V3().setFromMatrixPosition(b.matrixWorld);
  const tip=b=>new V3(...b.userData.tip).applyMatrix4(b.matrixWorld);
  const jaw=point.clone().sub(NP).applyMatrix4(headG.matrixWorld);
  const ankle=at(bones.TarsusL), pad=at(bones.PadL);
  const segment=new THREE.Line3(), q=new V3();
  let proximal=Infinity;
  function measure(b) {
    segment.set(at(b),tip(b)).closestPointToPoint(jaw,true,q);
    proximal=Math.min(proximal,q.distanceTo(jaw));
  }
  for(const b of [bones.FemurL,bones.TibiotarsusL,bones.TarsusL]) measure(b);
  const claws=[];
  for(let n=1;n<=4;n++){
    for(let b=bones['Toe'+n+'_1L'];b && !b.name.startsWith('Claw');b=b.children[0]) measure(b);
    claws.push(tip(bones['Claw'+n+'L']));
  }
  const forward=claws.slice(1), gaps=forward.map(p=>p.distanceTo(jaw)).sort((a,b)=>a-b);
  // A hallux folded toward the lens can read as a hook at the heel.
  // Measure its offset from the shank in the frontal review projection.
  const horizontal=new V3(Math.cos(8*Math.PI/180),0,-Math.sin(8*Math.PI/180));
  const xy=p=>new V3(p.dot(horizontal),p.y,0);
  const heel=segment.set(xy(ankle),xy(pad));
  const hallux=[at(bones.Claw1L),claws[0]].map(xy);
  return {
    nearest_margin:Math.min(proximal,claws[0].distanceTo(jaw))-gaps[0],
    pad_above_ankle:pad.y-ankle.y,
    tips_above_pad:Math.min(...forward.map(p=>p.y))-pad.y,
    second_tip_gap:gaps[1],
    hallux_offset:Math.max(...hallux.map(p=>heel.closestPointToPoint(p,true,q).distanceTo(p))),
  };
}

// Check the complete sweep at sub-frame resolution, even between
// expensive mesh snapshots. Measure the solved chain, after skinning.
let digitCheck;
function sampleRake() {
  digitCheck.tick();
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
  const orientation=footOrientation(a.chin);
  for(const [key,value] of Object.entries(orientation)){
    const extreme=key==='second_tip_gap'||key==='hallux_offset' ? Math.max : Math.min;
    stroke[key]=extreme(value,stroke[key]??value);
  }
}

function advance(action,steps) {
  if (action==='scratch') {
    scratchButton.click();
    digitCheck=digitContact();
    window.scratchStats={
      solid:digitCheck.stats,
      ticks:0, max_slip:0,
      strokes:sweepTimes.map(t=>({outward_s:+t.toFixed(6), samples:0, max_gap:0})),
    };
    clock.getDelta=()=>1/240;
  }
  if (checks.includes(action)) window.rigPose(action);
  if (/^(spread|fan)_/.test(action)) {
    const [pose, percent] = action.split('_');
    window.rigPose(pose, Number(percent)/100);
  }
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
  // Shaft endpoints on the rendered shells, in the trunk frame.
  const tail=surfaces.Rectrices;
  const pygostyleTip=new V3(...bones.Pygostyle.userData.tip)
    .applyMatrix4(bones.Pygostyle.matrixWorld).applyMatrix4(inv).toArray();
  // The bone ends inside the abdomen. Measure exposed feather roots
  // against their emergence plane, and retain the actual bony tip.
  const bed=bones.FanBed||bones.Pygostyle;
  const fanSocket=new V3(...bed.userData.tip).applyMatrix4(bed.matrixWorld).applyMatrix4(inv).toArray();
  const tips=tail.userData.tips.map(i=>tail.getVertexPosition(i,v)
    .applyMatrix4(tail.matrixWorld).applyMatrix4(inv).x);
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
  // Rear close-up looking down at the sockets. Keep this camera
  // independent of the three orthographic-style silhouette views.
  let join;
  if (!steps || action.startsWith('fan')) {
    const close=camera.clone(), target=new V3(0,-.46,-.69), distance=5.772;
    close.position.set(.04051,.63846,-1).setLength(distance).add(target);
    close.lookAt(target);
    close.fov=2*Math.atan(.7568/(2*distance))*180/Math.PI;
    close.setViewOffset(1,1,-.00034,-.18866,1,1);
    renderer.render(scene,close);
    join={
      png:renderer.domElement.toDataURL('image/png').split(',')[1],
      clip:close.projectionMatrix.clone().multiply(close.matrixWorldInverse).multiply(body.matrixWorld).elements,
    };
  }
  return {vertices,visible,transforms,angles,points,views,join,fanWidth,pygostyleTip,fanSocket,pinError,clawGap,bill:encode(new Float32Array(bill)),
    head:skullRotation.toArray(),blink:blink.closed,puff:env.loft,
    neckResidual:skullPoint.distanceTo(new V3().setFromMatrixPosition(headG.matrixWorld).applyMatrix4(inv))};
};
