// Independent of the IK target. Refit two trees to the rendered skin after
// each tick. A vertex-only test misses edges crossing a thin fold; a crossing-
// only test misses a digit that has already gone entirely inside the bird.
function digitContact() {
  const eps=1e-6, scratchPoint=new V3(), tri=new THREE.Triangle();
  const ray=new THREE.Ray(), box=new THREE.Box3();
  const axes=[new V3(.37,.13,1),new V3(1,.27,-.16),new V3(-.21,1,.07)].map(v=>v.normalize());
  const horn=[], skin=[], digits=[], parts=[], probes=[], groups=new Set();
  const blades=[], pads={L:bindPoint(bones.PadL),R:bindPoint(bones.PadR)};
  for(const name of ['Plumage','FlankL','FlankR','Rump','Feet','upper','lower']){
    const jaw=name==='upper' ? upperJaw : name==='lower' ? lowerJaw : null;
    const m=jaw ? jaw.children[0] : surfaces[name], {index,attributes:a}=m.geometry;
    const isFoot=name==='Feet';
    const vertices=new Map();
    function vertex(i) {
      if(!vertices.has(i)){
        const p=new V3();
        if(isFoot){
          let k=0;
          for(let j=1;j<4;j++) if(a.skinWeight.getComponent(i,j)>a.skinWeight.getComponent(i,k)) k=j;
          const bone=skeleton.bones[a.skinIndex.getComponent(i,k)].name;
          p.part=/^(Toe|Claw|Pad)/.test(bone) ? bone : null;
          p.shaft=bone.startsWith('Tarsus');
          p.side=bone.slice(-1);
          p.toe=/^(Toe|Claw)/.test(bone);
          // The sweeps meet in a common joint. Bound that junction by
          // one pad width in bind space, independent of the pose.
          p.socket=scratchPoint.fromBufferAttribute(a.position,i).distanceTo(pads[p.side])<.068;
        }
        vertices.set(i,p);
      }
      return vertices.get(i);
    }
    for(let j=0;j<index.count;j+=3){
      const a=vertex(index.array[j]), b=vertex(index.array[j+1]), c=vertex(index.array[j+2]);
      if(isFoot){
        // Use the same skinned vertices as the page. A capsule misses
        // the broad rear edge when the hallux folds back beside it.
        if(a.shaft && b.shaft && c.shaft) blades.push({a,b,c});
      }
      if(isFoot && !(a.part||b.part||c.part)) continue;
      const f={a,b,c};
      if(isFoot) digits.push(f);
      else if(jaw) horn.push(f);
      else skin.push(f);
    }
    if(isFoot) for(const p of vertices.values()){
      if(p.part){ probes.push(p); groups.add(p.part); }
    }
    parts.push({m,vertices,jaw});
  }
  const claws=skeleton.bones.filter(b=>/^Claw[1-4][LR]$/.test(b.name));
  if(claws.length!==8 || claws.some(b=>!groups.has(b.name))) throw Error('Missing claw surface');
  if(!blades.length) throw Error('Missing shaft or digit surface');
  const stats={ticks:0, shaft_triangles:blades.length, shaft_crossings:0,
               vertices:probes.length, triangles:digits.length, bones:[...groups].sort(),
               lead_skin_gap:{samples:0,min:null,max:null}, epsilon:eps, failed_ticks:0, bill_crossings:0, crossings:0, inside:0, max_depth:0, parts:{}};
  function update(){
    for(const {m,vertices,jaw} of parts){
      if(jaw){
        const geom=jaw.parent ? m.geometry : window.rigBill;
        const transform=jaw.parent ? m.matrixWorld : headG.matrixWorld;
        for(const [i,p] of vertices) p.fromBufferAttribute(geom.attributes.position,i).applyMatrix4(transform);
        continue;
      }
      const offset=m!==skinMesh && m.geometry.attributes.loft;
      for(const [i,p] of vertices){
        m.getVertexPosition(i,p);
        if(offset) p.addScaledVector(scratchPoint.fromBufferAttribute(offset,i),uLoft.value);
        p.applyMatrix4(m.matrixWorld);
      }
    }
  }
  function bound(faces) {
    const bounds=new THREE.Box3();
    for(const {a,b,c} of faces) bounds.expandByPoint(a).expandByPoint(b).expandByPoint(c);
    return bounds;
  }
  function build(faces){
    const bounds=bound(faces);
    if(faces.length<=8) return {bounds,faces};
    const s=bounds.getSize(scratchPoint);
    const k=s.x>s.y && s.x>s.z ? 'x' : s.y>s.z ? 'y' : 'z';
    for(const f of faces) f.mid=f.a[k]+f.b[k]+f.c[k];
    faces.sort((a,b)=>a.mid-b.mid);
    const h=faces.length>>1;
    return {bounds,left:build(faces.slice(0,h)),right:build(faces.slice(h))};
  }
  function fit(node){
    const {bounds,faces,left,right}=node;
    if(!faces) return bounds.copy(fit(left)).union(fit(right));
    bounds.makeEmpty();
    for(const {a,b,c} of faces) bounds.expandByPoint(a).expandByPoint(b).expandByPoint(c);
    return bounds;
  }
  function hits(node){
    if(!ray.intersectsBox(node.bounds)) return 0;
    if(!node.faces) return hits(node.left)+hits(node.right);
    let count=0;
    for(const {a,b,c} of node.faces) if(ray.intersectTriangle(a,b,c,false,scratchPoint)) count++;
    return count;
  }
  function distance(node,p,best){
    if(node.bounds.distanceToPoint(p)>=best) return best;
    if(!node.faces){
      const l=node.left,r=node.right;
      if(l.bounds.distanceToPoint(p)<r.bounds.distanceToPoint(p))
        return distance(r,p,distance(l,p,best));
      return distance(l,p,distance(r,p,best));
    }
    for(const f of node.faces){
      const q=tri.set(f.a,f.b,f.c).closestPointToPoint(p,scratchPoint);
      best=Math.min(best,p.distanceTo(q));
    }
    return best;
  }
  // Proper transverse crossings only. Endpoints on the surface are legal.
  function cuts(p,q,f){
    ray.origin.copy(p);
    ray.direction.subVectors(q,p);
    if(!ray.intersectTriangle(f.a,f.b,f.c,false,scratchPoint)) return false;
    const d=scratchPoint.distanceTo(p);
    return d>eps && d+eps<ray.direction.length();
  }
  function crosses(a,b){
    return cuts(a.a,a.b,b)||cuts(a.b,a.c,b)||cuts(a.c,a.a,b);
  }
  let shell, bill, foot, shafts, failed;
  function record(name,kind,depth=0){
    failed=true;
    const row=stats.parts[name]??={first_tick:stats.ticks,inside:0,crossings:0,max_depth:0};
    row.last_tick=stats.ticks;
    row[kind]++; stats[kind]++;
    if(depth>row.max_depth){row.max_depth=depth;row.worst_tick=stats.ticks;}
    stats.max_depth=Math.max(stats.max_depth,depth);
  }
  function intersect(a,b,blade=false){
    if(!a.bounds.intersectsBox(b.bounds)) return;
    if(!a.faces && (b.faces||a.bounds.getSize(scratchPoint).lengthSq()>b.bounds.getSize(scratchPoint).lengthSq())){
      intersect(a.left,b,blade); intersect(a.right,b,blade);
    }else if(!b.faces){
      intersect(a,b.left,blade); intersect(a,b.right,blade);
    }else for(const f of a.faces){
      box.setFromPoints([f.a,f.b,f.c]);
      if(!box.intersectsBox(b.bounds)) continue;
      for(const g of b.faces){
        if(blade && f.a.side===g.a.side){
          if(!g.a.toe && !g.b.toe && !g.c.toe) continue;
          if(f.a.socket && f.b.socket && f.c.socket && g.a.socket && g.b.socket && g.c.socket) continue;
        }
        if(crosses(f,g)||crosses(g,f)) record(g.a.part||g.b.part||g.c.part,'crossings');
      }
    }
  }
  function probe(p,name) {
    if(!shell.bounds.containsPoint(p)) return;
    ray.set(p,axes[0]);
    if(!(hits(shell)%2)) return;
    // Require a second direction to guard against a seam or a ray
    // through a triangle edge on this non-convex envelope.
    ray.set(p,axes[1]);
    if(!(hits(shell)%2)){
      ray.set(p,axes[2]);
      if(!(hits(shell)%2)) return;
    }
    const d=distance(shell,p,Infinity);
    if(d>eps) record(name,'inside',d);
  }
  const tip=new V3();
  function tick(){
    update();
    if(!shell){
      shell=build(skin);bill=build(horn);foot=build(digits);
      shafts=build(blades);
    }else {fit(shell);fit(bill);fit(foot);fit(shafts);}
    stats.ticks++; failed=false;
    intersect(shell,foot);
    // The two open horn surfaces aren't part of the closed skin.
    // Check crossings separately, without using them for ray parity.
    const before=stats.crossings;
    intersect(bill,foot);
    stats.bill_crossings+=stats.crossings-before;
    const atShaft=stats.crossings;
    intersect(shafts,foot,true);
    stats.shaft_crossings+=stats.crossings-atShaft;
    for(const p of probes) probe(p,p.part);
    for(const b of claws){
      tip.fromArray(b.userData.tip).applyMatrix4(b.matrixWorld);
      probe(tip,b.name);
      const action=scratch?.motion;
      if(b.name==='Claw3L' && action?.chin && action.r.out<=1e-6){
        const gaps=stats.lead_skin_gap, gap=distance(shell,tip,Infinity);
        gaps.samples++;
        gaps.min=Math.min(gaps.min??Infinity,gap);
        gaps.max=Math.max(gaps.max??0,gap);
      }
    }
    if(failed) stats.failed_ticks++;
  }
  return {tick,stats};
}
