import * as T from './vendor/three.js';

const byId = id => document.getElementById(id);
const up = new T.Vector3(0, 1, 0);

// Draw both tracks through the same orbit camera, in separate viewports.
function skeleton(frames, parents, color, floor, height, head) {
  const scene = new T.Scene();
  scene.fog = new T.Fog(0x0b1624, height * 3, height * 6);
  const light = new T.DirectionalLight(0xffffff, 2.4);
  light.position.set(3, 5, 4);
  scene.add(light, new T.AmbientLight(0xffffff, 1.55));
  // Short segments keep the floor fog smooth as the camera moves.
  const lines = [];
  const step = height / 4;
  for (let i = -20; i <= 20; i++) {
    for (let j = -20; j < 20; j += 2) {
      lines.push(new T.Vector3(i*step,0,j*step),new T.Vector3(i*step,0,(j+2)*step),
                 new T.Vector3(j*step,0,i*step),new T.Vector3((j+2)*step,0,i*step));
    }
  }
  const grid = new T.LineSegments(new T.BufferGeometry().setFromPoints(lines),
    new T.LineBasicMaterial({color:0x233d54}));
  grid.position.y = floor;
  scene.add(grid);
  const rig = new T.Group();
  scene.add(rig);
  const material = new T.MeshStandardMaterial({color, roughness: 0.45});
  const sphere = new T.SphereGeometry(height * 0.022, 16, 12);
  const shaft = new T.CylinderGeometry(height * 0.011, height * 0.014, 1, 12);
  const joints = parents.map(() => new T.Mesh(sphere, material));
  joints[head].scale.set(2.15, 2.7, 2.3);
  const bones = parents.slice(1).map(() => new T.Mesh(shaft, material));
  rig.add(...joints, ...bones);
  const direction = new T.Vector3();
  return {
    scene,
    fog: scene.fog,
    update(index, follow) {
      const pose = frames[Math.min(index, frames.length - 1)];
      joints.forEach((joint, i) => joint.position.fromArray(pose[i]));
      bones.forEach((bone, i) => {
        const a = joints[parents[i + 1]].position;
        const b = joints[i + 1].position;
        direction.subVectors(b, a);
        bone.scale.y = direction.length();
        bone.visible = bone.scale.y > 1e-6;
        if (!bone.visible) return;
        bone.position.lerpVectors(a, b, 0.5);
        bone.quaternion.setFromUnitVectors(up, direction.normalize());
      });
      const root = joints[0].position;
      rig.position.set(follow ? -root.x : 0, 0, follow ? -root.z : 0);
      grid.position.x = rig.position.x % (height / 4);
      grid.position.z = rig.position.z % (height / 4);
    },
    dispose() {
      sphere.dispose();
      shaft.dispose();
      material.dispose();
      grid.geometry.dispose();
      grid.material.dispose();
    }
  };
}

export function createViewer() {
  const canvas = byId('motion-canvas');
  const renderer = new T.WebGLRenderer({canvas, antialias:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x0b1624);
  renderer.setScissorTest(true);
  const camera = new T.PerspectiveCamera(36, 1, 0.01, 500);
  const orbit = new T.OrbitControls(camera, canvas);
  orbit.maxPolarAngle = Math.PI * 0.54;
  const slider = byId('playhead'), play = byId('play-motion');
  const follow = byId('follow');
  let rigs = [], fps, count, frame, bounds, height, timer, start, offset;
  function paint() {
    if (!rigs.length || !canvas.clientWidth) return;
    const w = canvas.clientWidth / 2, h = canvas.clientHeight;
    rigs.forEach((rig, i) => {
      const distance = camera.position.distanceTo(orbit.target);
      rig.fog.near = distance + height;
      rig.fog.far = distance + 3 * height;
      renderer.setViewport(i*w, 0, w, h);
      renderer.setScissor(i*w, 0, w, h);
      renderer.render(rig.scene, camera);
    });
  }
  function seek(index) {
    frame = Math.max(0, Math.min(count - 1, index));
    slider.value = frame;
    byId('clock').textContent = (frame/fps).toFixed(2) + ' / ' + ((count-1)/fps).toFixed(2) + ' s';
    rigs.forEach(rig => rig.update(frame, follow.checked));
    paint();
  }
  function reset() {
    if (!rigs.length) return;
    const center = bounds.getCenter(new T.Vector3());
    if (follow.checked) center.x = center.z = 0;
    const width = follow.checked ? height : bounds.getSize(new T.Vector3()).length();
    const distance = Math.max(height, width / camera.aspect) * 2.05;
    orbit.target.copy(center);
    orbit.minDistance = height * 0.35;
    orbit.maxDistance = distance * 5;
    camera.position.set(-0.65, 0.32, 1).normalize().multiplyScalar(distance).add(center);
    orbit.update();
    paint();
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w,h,false);
    camera.aspect = w / (2*h);
    camera.updateProjectionMatrix();
    paint();
  }
  function pause() {
    cancelAnimationFrame(timer);
    timer = null;
    play.textContent = 'Play';
  }
  function tick(now) {
    const index = offset + Math.floor(Math.max(0,now-start) * fps * Number(byId('rate').value)/1000);
    if (index >= count && !byId('loop').checked) {
      seek(count - 1);
      pause();
      return;
    }
    if (index % count !== frame) seek(index % count);
    timer = requestAnimationFrame(tick);
  }
  function resume() {
    if (frame === count - 1) seek(0);
    start = performance.now();
    offset = frame;
    play.textContent = 'Pause';
    timer = requestAnimationFrame(tick);
  }
  play.onclick = () => timer == null ? resume() : pause();
  slider.oninput = () => { pause(); seek(Number(slider.value)); };
  byId('prev-frame').onclick = () => { pause(); seek(frame-1); };
  byId('next-frame').onclick = () => { pause(); seek(frame+1); };
  byId('reset-view').onclick = reset;
  byId('rate').onchange = () => { if (timer != null) { pause(); resume(); } };
  follow.onchange = () => { seek(frame); reset(); };
  orbit.addEventListener('change', paint);
  new ResizeObserver(resize).observe(canvas);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  function clear() {
    pause();
    rigs.forEach(rig => rig.dispose());
    rigs = [];
  }
  return {
    clear, pause, resize,
    load(data) {
      clear();
      const {original, edited, parents} = data;
      fps = data.fps;
      count = Math.max(original.length,edited.length);
      slider.max = count-1;
      bounds = new T.Box3();
      const point = new T.Vector3();
      for (const track of [original,edited]) {
        for (const pose of track) for (const xyz of pose) bounds.expandByPoint(point.fromArray(xyz));
      }
      height = Math.max(0.1,bounds.max.y-bounds.min.y);
      rigs = [original,edited].map((track,i) => skeleton(track,parents,i ? 0x70ecc1 : 0x9bbef6,bounds.min.y,height,data.head));
      resize();
      seek(0);
      reset();
    }
  };
}
