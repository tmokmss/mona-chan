// Injected in the judge page only. Every camera sees the same skinned pose
// before advancing the next tick. The controls never move these cameras.
window.reviewOrbit = ({views, size, span}) => {
  const target = new THREE.Vector3(0, -.098, .08);
  const cameras = views.map(({azimuth, elevation}) => {
    const c = camera.clone(), rad = Math.PI / 180;
    c.clearViewOffset();
    c.aspect = 1;
    c.near = .1;
    c.far = 100;
    c.fov = 2 * Math.atan(span / 22) / rad;
    c.position.setFromSphericalCoords(11, (90-elevation)*rad, azimuth*rad).add(target);
    c.up.set(0, 1, 0);
    c.lookAt(target);
    c.updateProjectionMatrix();
    c.updateMatrixWorld();
    return c;
  });
  renderer.setPixelRatio(1);
  renderer.setSize(size*3, size*2, false);
  const meshes = [skinMesh, asset('FlankL'), asset('FlankR'), asset('Rump')];
  const encode = a => {
    const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    let s = '';
    for (let i=0; i<b.length; i+=24576) s += String.fromCharCode(...b.subarray(i,i+24576));
    return btoa(s);
  };
  const points = new Float32Array(3*meshes.reduce((n,m)=>n+m.geometry.attributes.position.count,0));
  // Same trunk space, flank source indices and loft correction as rigSample.
  function sample() {
    let offset=0;
    const inv = body.matrixWorld.clone().invert(), v = new V3();
    for (const m of meshes) {
      const a = m.geometry.attributes, mat = inv.clone().multiply(m.matrixWorld);
      for (let i=0; i<a.position.count; i++) {
        m.getVertexPosition(i,v);
        if (m!==skinMesh && a.loft) v.addScaledVector(dir.fromBufferAttribute(a.loft,i),uLoft.value);
        v.applyMatrix4(mat).toArray(points,offset);
        offset+=3;
      }
    }
    return {
      vertices: encode(points),
      clips: cameras.map(c => c.projectionMatrix.clone().multiply(c.matrixWorldInverse)
                                  .multiply(body.matrixWorld).elements)
    };
  }
  window.orbitFrame = ({steps, geometry}) => {
    for (let i=0; i<steps; i++) frame();
    renderer.setScissorTest(true);
    cameras.forEach((c,i)=>{
      const rect = [i%3*size,(1-Math.floor(i/3))*size,size,size];
      renderer.setViewport(...rect);
      renderer.setScissor(...rect);
      renderer.render(scene,c);
    });
    renderer.setScissorTest(false);
    return {image:renderer.domElement.toDataURL('image/png').split(',')[1],
            sample:geometry ? sample() : null};
  };
  return {rest:sample(), meshes:meshes.map(m=>({
    count:m.geometry.attributes.position.count,
    faces:encode(new Uint32Array(m.geometry.index.array)),
    mantle:encode(Float32Array.from({length:m.geometry.attributes.position.count},
      (_,i)=>skin.W[m.userData.source?.[i] ?? i]))
  }))};
};
