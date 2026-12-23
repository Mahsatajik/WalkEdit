import {Vector3} from './vendor/three.js';

const $ = id => document.getElementById(id);
const limbs = [9,13,20,16];
const axes = ['dx','dy','dz'];
const point = p => new Vector3().fromArray(p);
const clamp = x => Math.max(-100, Math.min(100, Math.round(x)));

// Match the two-sphere intersection in walkedit/ik.py for live feedback.
function solve(pose, j, delta) {
  if (!delta.some(Boolean)) return;
  const a = point(pose[j-2]), b = point(pose[j-1]), c = point(pose[j]);
  const axis = c.clone().addScaledVector(point(delta), .01).sub(a);
  const x = a.distanceTo(b), y = b.distanceTo(c), d = axis.length();
  if (Math.min(x,y,d) < 1e-8) return;
  axis.normalize();
  const reach = Math.min(x+y,Math.max(d,Math.abs(x-y)+1e-9));
  const along = (x*x-y*y+reach*reach)/(2*reach);
  const bend = c.clone().sub(a).cross(b.sub(a)).cross(axis);
  if (bend.length() < 1e-7) {
    const components = axis.toArray().map(Math.abs);
    bend.set(0,0,0).setComponent(components.indexOf(Math.min(...components)),1);
    bend.addScaledVector(axis,-bend.dot(axis));
  }
  pose[j-1] = a.clone().addScaledVector(axis,along)
    .addScaledVector(bend.normalize(),Math.sqrt(Math.max(0,x*x-along*along))).toArray();
  const end = a.addScaledVector(axis,reach);
  pose[j] = end.toArray();
  if (j >= 16) pose[j+1] = point(pose[j+1]).sub(c).add(end).toArray();
}

function offset(layer, joint, time) {
  const {start,end,keys} = layer;
  if (time < start || time > end) return [0,0,0];
  const knots = keys.filter(k=>k[0]===joint).sort((a,b)=>a[1]-b[1]);
  if (knots[0]?.[1] !== start) knots.unshift([joint,start,0,0,0]);
  if (knots.at(-1)[1] !== end) knots.push([joint,end,0,0,0]);
  const i = Math.max(1,knots.findIndex(k=>k[1]>=time));
  const a = knots[i-1], b = knots[i];
  const t = (time-a[1])/(b[1]-a[1]);
  return a.slice(2).map((v,n)=>v+(b[n+2]-v)*t*t*(3-2*t));
}

export function createEditor(camera, pause, seek) {
  const panel = $('key-editor'), selector = $('key-joint'), scene = $('motion-canvas').parentElement;
  let state, base, times, last, layer, frame, drag, saved, dirty, busy;
  const selected = () => Number(selector.value);
  const time = () => times[Math.min(frame,times.length-1)];
  const current = () => layer.keys.find(k=>k[0]===selected() && k[1]===time());
  const empty = () => ({start:0,end:last,keys:[]});
  const valid = t => (t>layer.start || t===0) && (t<layer.end || t===last);
  function refresh() {
    if (!state) return;
    const t = time(), j = selected(), key = current();
    $('key-time').textContent = (t/1000).toFixed(3)+' s';
    $('key-note').textContent = !valid(t) ? 'Move inside the interval to add a key.' :
      dirty ? 'Preview only · Save keys before other edits.' : 'Drag a ring on the right, or adjust X, Y and Z in cm.';
    $('save-keys').disabled = !dirty || busy || (!layer.keys.length && !saved.keys.length);
    $('key-start').disabled = $('key-end').disabled = busy;
    if (!layer.keys.length && !saved.keys.length && valid(t)) $('key-note').textContent = 'Drag a ring on the right, or adjust X, Y and Z in cm.';
    $('discard-keys').disabled = !dirty || busy;
    $('remove-key').disabled = !key || busy;
    $('add-key').disabled = !!key || !valid(t) || busy;
    $('reset-keys').disabled = !layer.keys.length || busy;
    if (document.activeElement!==$('key-start')) $('key-start').value = layer.start/1000;
    if (document.activeElement!==$('key-end')) $('key-end').value = layer.end/1000;
    const xyz = offset(layer,j,t);
    axes.forEach((id,n)=>{
      $(id).disabled = busy || !valid(t);
      $(id).value = Math.round(xyz[n]);
      $(id+'-value').textContent = $(id).value;
    });
    $('key-count').textContent = layer.keys.length+' / 128 keys';
    $('key-band').style.left = layer.start/last*100+'%';
    $('key-band').style.width = (layer.end-layer.start)/last*100+'%';
    $('key-cursor').style.left = t/last*100+'%';
  }
  function markers() {
    $('key-marks').replaceChildren();
    for (const [j,t] of layer.keys) {
      if (j!==selected()) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.title = 'Jump to '+(t/1000).toFixed(3)+' s';
      btn.setAttribute('aria-label',btn.title);
      btn.style.left = t/last*100+'%';
      btn.onclick = () => {
        pause();
        const i = times.reduce((a,v,b)=>Math.abs(v-t)<Math.abs(times[a]-t)?b:a,0);
        seek(i);
        // A fast retime may skip the exact timestamp. Keep that key removable.
        if (time()!==t) {
          $('key-note').textContent = 'Nearest frame to '+btn.title.slice(8)+'. Remove to delete this key.';
          $('remove-key').disabled = busy;
          $('remove-key').onclick = () => remove(j,t);
        }
      };
      $('key-marks').append(btn);
    }
  }
  function preview() {
    dirty = JSON.stringify(layer)!==JSON.stringify(saved);
    $('compare-contact').disabled = $('contact-method').disabled = dirty;
    times.forEach((t,i)=>{
      const pose = base[i].slice();
      for (const j of limbs) solve(pose,j,offset(layer,j,t));
      state.tracks.edited[i] = pose;
    });
    markers();
    seek(frame);
  }
  function put(xyz) {
    if (!valid(time()) || busy) return;
    const key = current();
    if (key) key.splice(2,3,...xyz);
    else if (layer.keys.length<128) layer.keys.push([selected(),time(),...xyz]);
    else { $('key-note').textContent='Remove a key first.'; return; }
    preview();
  }
  function remove(j,t) {
    layer.keys = layer.keys.filter(k=>k[0]!==j || k[1]!==t);
    preview();
  }
  const handles = limbs.map(j=>{
    const button = document.createElement('button');
    button.className = 'handle';
    button.hidden = true;
    button.dataset.joint = j;
    button.title = selector.querySelector('[value="'+j+'"]').textContent;
    button.setAttribute('aria-label','Drag '+button.title);
    scene.append(button);
    button.onpointerdown = e=>{
      if (busy || e.button!==0) return;
      pause();
      selector.value = j;
      selector.onchange();
      if (!valid(time())) return;
      const scale = 200*button.depth*Math.tan(camera.fov*Math.PI/360)/scene.clientHeight;
      drag = {x:e.clientX,y:e.clientY,origin:point(offset(layer,j,time())),scale};
      button.setPointerCapture(e.pointerId);
    };
    button.onpointermove = e=>{
      if (!drag || !button.hasPointerCapture(e.pointerId)) return;
      const change = new Vector3(e.clientX-drag.x,drag.y-e.clientY,0)
        .applyQuaternion(camera.quaternion).multiplyScalar(drag.scale);
      put(change.add(drag.origin).toArray().map(clamp));
    };
    button.onlostpointercapture = () => { drag=null; };
    return button;
  });
  selector.onchange = () => { pause(); markers(); seek(frame); };
  axes.forEach(id=>$(id).oninput = () => { pause(); put(axes.map(name=>Number($(name).value))); });
  $('add-key').onclick = () => { pause(); put(axes.map(id=>Number($(id).value))); };
  $('reset-keys').onclick = () => { pause(); layer=empty(); preview(); };
  $('discard-keys').onclick = () => { pause(); layer=structuredClone(saved); preview(); };
  $('save-keys').onclick = () => { pause(); state.save(layer.keys.length ? structuredClone(layer) : null); };
  $('key-start').onfocus = $('key-end').onfocus = pause;
  $('key-start').onchange = $('key-end').onchange = () => {
    pause();
    const start = Math.round($('key-start').valueAsNumber*1000);
    const end = Math.round($('key-end').valueAsNumber*1000);
    if (!(0<=start && start<end && end<=last) ||
        layer.keys.some(([,t])=>(t<=start && start!==0) || (t>=end && end!==last))) {
      $('key-start').value = layer.start/1000;
      $('key-end').value = layer.end/1000;
      refresh();
      $('key-note').textContent = 'Keep all keys inside a valid source interval.';
      return;
    }
    layer.start=start; layer.end=end;
    preview();
  };
  return {
    load(options) {
      $('compare-contact').disabled = $('contact-method').disabled = false;
      state=options;
      dirty=false; busy=false; drag=null;
      panel.hidden=!state;
      handles.forEach(b=>b.hidden=true);
      if (!state) return;
      times=state.times.map(t=>Math.round(t*1000));
      last=Math.round((state.tracks.original.length-1)*1000/state.tracks.fps);
      base=(state.tracks.before_keys || state.tracks.edited).slice();
      saved=structuredClone(state.keys || empty());
      layer=structuredClone(saved);
      selector.value=layer.keys[0]?.[0] || 13;
      for (const opt of selector.options) opt.disabled=state.plant && Number(opt.value)>=16;
      $('key-start').max=$('key-end').max=last/1000;
      markers();
    },
    get dirty() {return dirty;},
    lock(value) {busy=value; if(state) refresh();},
    seek(index) {
      if (!state) return;
      frame=index;
      $('remove-key').onclick = () => {pause();remove(selected(),time());};
      refresh();
    },
    paint(joints, comparing) {
      if (!state) return;
      panel.hidden=comparing;
      handles.forEach((button,i)=>{
        const j=limbs[i];
        const p=joints[j].getWorldPosition(new Vector3());
        button.depth=-p.clone().applyMatrix4(camera.matrixWorldInverse).z;
        p.project(camera);
        button.hidden=comparing || (state.plant && j>=16) || Math.abs(p.x)>1 || Math.abs(p.y)>1;
        button.style.left=(75+25*p.x)+'%';
        button.style.top=(50-50*p.y)+'%';
        button.classList.toggle('selected',selected()===j);
      });
    }
  };
}
