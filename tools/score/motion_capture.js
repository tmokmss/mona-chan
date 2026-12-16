// Injected into the settled page by motion.py. Only the movie path renders.
// Record world landmarks after skinning, including the animated feather tips.
window.motionStart = ({button, hz, side, view}) => {
  clock.getDelta = () => 1 / hz;
  const lead = bones['Claw3' + side], support = side === 'L' ? 'R' : 'L';
  const left = wings[side].mesh;
  const {vanes, rows, columns} = left.userData;
  const tips = vanes.flatMap((f,i) => f.row === 'Primary' ?
    [((i+1)*rows-1)*columns + Math.floor(columns/2)] : []);
  const world = (p, obj) => p.applyMatrix4(obj.matrixWorld).toArray();
  const origin = obj => new V3().setFromMatrixPosition(obj.matrixWorld).toArray();
  const horn = window.motionHorn;
  function read() {
    const jaw = env.jaw ? lowerJaw : headG;
    const toe = world(new V3(...lead.userData.tip), lead);
    const chin = world(new V3(-.012,.309,.943).sub(NP), jaw);
    // Measure the lateral sweep relative to the moving jaw, in world axes.
    return {
      grip: origin(bones['Pad'+support]), pad: origin(bones['Pad'+side]),
      toe, chin, sweep: toe[0]-chin[0],
      head: world(CH.clone().sub(NP), headG),
      bill: world(new V3().fromBufferAttribute(horn,horn.count-1), env.jaw ? upperJaw : headG),
      skull: headG.getWorldQuaternion(new THREE.Quaternion()).toArray(),
      gape: THREE.MathUtils.radToDeg(bones.Mandible.rotation.x-bones.UpperBill.rotation.x),
      upper: world(new V3(0,.16,.56),body), lower: world(new V3(0,-.22,.56),body),
      arm: -bones['Humerus'+side].rotation.x,
      primaries: tips.map(i => world(new V3().fromBufferAttribute(left.geometry.attributes.position,i),left))
    };
  }
  const v = new V3();
  let crown = [0,-Infinity,0];
  for(const i of new Set(skinGeo.index.array)){
    skinMesh.getVertexPosition(i,v).applyMatrix4(skinMesh.matrixWorld);
    if(v.y>crown[1]) crown=v.toArray();
  }
  const rest = read();
  // A separate camera cannot be moved by OrbitControls in frame().
  const cam = camera.clone();
  if(view){
    const {size, eye, target, fov, offset} = view;
    renderer.setPixelRatio(1);
    renderer.setSize(size,size,false);
    cam.position.fromArray(eye);
    cam.lookAt(...target);
    cam.fov=fov;
    cam.near=.01;
    cam.far=100;
    cam.setViewOffset(size,size,...offset,size,size);
    cam.updateProjectionMatrix();
  }
  const trigger = Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()===button);
  if(!trigger || trigger.disabled) throw Error('Missing motion button: '+button);
  trigger.click();
  window.motionRead = n => Array.from({length:n},()=>{frame();return read();});
  window.motionImage = n => {
    for(let i=0;i<n;i++) frame();
    renderer.render(scene,cam);
    return renderer.domElement.toDataURL('image/png').split(',')[1];
  };
  return {rest,crown};
};
