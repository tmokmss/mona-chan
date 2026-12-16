// Offline only. Convert the output of rig.bind on stdin to a shipping GLB.
// --unpack restores ordinary buffer views and a PNG for editing and rebakes.
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const { MeshoptEncoder, MeshoptDecoder } = require('meshoptimizer');
const sharp = require('sharp');
const codec = 'EXT_meshopt_compression', webp = 'EXT_texture_webp';
const align = n => (n + 3) & ~3;

function glb(doc, bytes) {
  const json = Buffer.from(JSON.stringify(doc));
  const n = align(json.length);
  const result = Buffer.alloc(28 + n + bytes.length, 32);
  result.write('glTF');
  result.writeUInt32LE(2, 4);
  result.writeUInt32LE(result.length, 8);
  result.writeUInt32LE(n, 12);
  result.write('JSON', 16);
  json.copy(result, 20);
  result.writeUInt32LE(bytes.length, 20 + n);
  result.write('BIN\0', 24 + n);
  bytes.copy(result, 28 + n);
  return result;
}

// EXPONENTIAL stores a signed 24-bit integer and a power of two. glTF
// consumers still get ordinary float attributes in the original bone frame.
function precision(mesh, name) {
  if (mesh === 'Plumage') return null;
  if (name === 'NORMAL' || name === 'COLOR_0') return 12;
  if (name === 'POSITION') return mesh.startsWith('Flights') ? 14 : 20;
  if (name === '_WEB') return 16;
  if (name === '_BED') return 18;
  return null;
}

function fixedPoint(raw, bits, accessor) {
  const data = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const out = new Int32Array(data.length);
  const scale = 2 ** bits;
  const lo = [Infinity, Infinity, Infinity], hi = lo.map(v => -v);
  for (let i = 0; i < data.length; ++i) {
    const n = Math.round(data[i] * scale);
    if (!Number.isFinite(n) || n < -8388608 || n > 8388607) throw Error('Quantization overflow');
    out[i] = ((-bits) << 24) | (n & 0xffffff);
    const k = i % 3;
    lo[k] = Math.min(lo[k], n / scale);
    hi[k] = Math.max(hi[k], n / scale);
  }
  if (accessor.min) Object.assign(accessor, { min: lo, max: hi });
  return new Uint8Array(out.buffer);
}

function encode(raw, accessor, bits) {
  const size = raw.length / accessor.count;
  const data = bits ? fixedPoint(raw, bits, accessor) : raw;
  function pack(mode, byteStride) {
    const count = data.length / byteStride;
    const bytes = MeshoptEncoder.encodeGltfBuffer(data, count, byteStride, mode);
    const info = { mode, byteStride, count };
    if (bits) info.filter = 'EXPONENTIAL';
    return { bytes, info };
  }
  if (accessor.componentType !== 5125) return pack('ATTRIBUTES', size);
  // No triangle rotations: down placement and the foot sweep use ordered
  // triples. Regular grids often compress best as deltas between quads.
  let best = pack('INDICES', size);
  for (const stride of [12, 24]) {
    if (raw.length % stride) continue;
    const candidate = pack('ATTRIBUTES', stride);
    if (candidate.bytes.length < best.bytes.length) best = candidate;
  }
  return best;
}

// The page recomputes these normals from the posed surfaces before
// their first draw. Omit only the optional, unused rest normals.
function dynamicNormals(doc) {
  const omit = new Set();
  for (const mesh of doc.meshes) {
    if (!['FlightsL', 'FlightsR', 'Rump'].includes(mesh.name)) continue;
    const a = mesh.primitives[0].attributes;
    omit.add(a.NORMAL);
    delete a.NORMAL;
  }
  const views = new Set([...omit].map(i => doc.accessors[i].bufferView));
  function indexMap(array, removed) {
    let j = 0;
    return array.map((_, i) => removed.has(i) ? -1 : j++);
  }
  const attr = indexMap(doc.accessors, omit);
  const view = indexMap(doc.bufferViews, views);
  for (const m of doc.meshes) for (const p of m.primitives) {
    p.indices = attr[p.indices];
    for (const block of [p.attributes, ...(p.targets || [])])
      for (const name in block) block[name] = attr[block[name]];
  }
  for (const skin of doc.skins) skin.inverseBindMatrices = attr[skin.inverseBindMatrices];
  doc.accessors = doc.accessors.filter((_, i) => !omit.has(i));
  doc.bufferViews = doc.bufferViews.filter((_, i) => !views.has(i));
  for (const item of [...doc.accessors, ...doc.images]) {
    if (item.sparse) {
      for (const sub of [item.sparse.indices, item.sparse.values]) sub.bufferView = view[sub.bufferView];
    } else item.bufferView = view[item.bufferView];
  }
}

async function main() {
  const unpack = process.argv.includes('--unpack');
  const file = fs.readFileSync(0), n = file.readUInt32LE(12);
  const doc = JSON.parse(file.subarray(20, 20 + n));
  const bin = file.subarray(n + 28);
  const block = v => bin.subarray(v.byteOffset, v.byteOffset + v.byteLength);
  if (!!doc.extensionsRequired?.includes(codec) !== unpack) throw Error('Unexpected GLB format');
  await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
  const chunks = [], identical = new Map();
  let offset = 0;
  function append(bytes, share = false) {
    const key = share && createHash('sha256').update(bytes).digest('hex');
    if (share && identical.has(key)) return identical.get(key);
    const range = { buffer: 0, byteOffset: offset, byteLength: bytes.length };
    if (share) identical.set(key, range);
    chunks.push(bytes, Buffer.alloc(align(bytes.length) - bytes.length));
    offset += align(bytes.length);
    return range;
  }
  if (!unpack) dynamicNormals(doc);
  const accessors = new Map(), bits = new Map();
  for (const a of doc.accessors) if (a.bufferView != null) accessors.set(a.bufferView, a);
  for (const mesh of doc.meshes) for (const p of mesh.primitives) {
    for (const [name, i] of Object.entries(p.attributes)) {
      bits.set(doc.accessors[i].bufferView, precision(mesh.name, name));
    }
  }
  const image = doc.images[0];
  const views = doc.bufferViews;
  const fallback = { byteLength: 0, extensions: { [codec]: { fallback: true } } };
  for (const [i, v] of views.entries()) {
    const ext = v.extensions?.[codec];
    if (i === image.bufferView) {
      const atlas = sharp(block(v));
      const bytes = unpack ? await atlas.png().toBuffer()
        : await atlas.webp({ lossless: true, quality: 98, effort: 4 }).toBuffer();
      image.mimeType = unpack ? 'image/png' : 'image/webp';
      Object.assign(v, append(bytes));
    } else if (unpack) {
      let bytes = block(v);
      if (ext) {
        bytes = Buffer.alloc(v.byteLength);
        MeshoptDecoder.decodeGltfBuffer(bytes, ext.count, ext.byteStride, block(ext), ext.mode, ext.filter);
        delete v.extensions;
      }
      Object.assign(v, append(bytes));
    } else if (accessors.has(i)) {
      const { bytes, info } = encode(block(v), accessors.get(i), bits.get(i));
      v.extensions = { [codec]: { ...append(bytes, true), ...info } };
      v.buffer = 1;
      v.byteOffset = fallback.byteLength;
      fallback.byteLength += align(v.byteLength);
    } else {
      // Sparse foot correctives remain byte-exact.
      Object.assign(v, append(block(v)));
    }
  }
  doc.buffers = [{ byteLength: offset }];
  if (unpack) {
    delete doc.extensionsUsed;
    delete doc.extensionsRequired;
    doc.textures = [{ source: 0 }];
    // The lossless re-encoded PNG can have a different byte length.
    const base = doc.asset.extras.sculpt;
    let start = 0;
    for (const [i, v] of base.bufferViews.entries()) {
      if (i === image.bufferView) v.byteLength = views[i].byteLength;
      v.byteOffset = start;
      start += align(v.byteLength);
    }
    base.buffers[0].byteLength = start;
  } else {
    doc.buffers.push(fallback);
    doc.extensionsRequired = doc.extensionsUsed = [codec, webp];
    doc.textures = [{ extensions: { [webp]: { source: 0 } } }];
  }
  process.stdout.write(glb(doc, Buffer.concat(chunks)));
}
main().catch(e => { console.error(e); process.exitCode = 1; });
