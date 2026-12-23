'use strict';
const $ = id => document.getElementById(id);
const video = $('comparison');
let uploadReady = false, defaultReady = false;
let motionFixReady = false;
let session = null, polling = null, displayedRevision = null, messageCount = 0, pending = false;
async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) { const body = await response.json().catch(() => ({})); throw new Error(typeof body.detail === 'string' ? body.detail : 'The request could not be completed.'); }
  return response.json();
}
const post = value => ({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
function showError(error) { $('error').textContent = error.message; $('error').hidden = false; }
function controls(busy) {
  pending = busy;
  viewer?.editor.lock(busy);
  refineControls();
  const noStyle = busy || !(session?.plan?.style || session?.plan?.motionfix);
  $('motionfix-run').disabled = $('motionfix-prompt').disabled = busy;
  $('vary-style').disabled = $('clear-style').disabled = noStyle;
  $('generate-style').disabled = $('walk-style').disabled = $('style-strength').disabled = busy;
  const unavailable = busy || !session?.source;
  $('clip').disabled = busy || !uploadReady;
  $('reconstruct').disabled = $('clip').disabled || !$('clip').files.length;
  $('send').disabled = unavailable;
  $('use-model').disabled = unavailable;
  $('apply-plan').disabled = unavailable;
  $('dismiss-plan').disabled = unavailable;
  $('command').disabled = unavailable;
  $('new-session').disabled = busy || !defaultReady;
  $('undo').disabled = busy || !session?.can_undo;
  document.querySelectorAll('[data-command]').forEach(button => button.disabled = unavailable);
  $('chat-form').setAttribute('aria-busy', String(busy));
}
function messages(rows) {
  if (messageCount > rows.length) { $('messages').replaceChildren(); messageCount = 0; }
  for (const row of rows.slice(messageCount)) {
    const item = document.createElement('div'); item.className = `message ${row.role}`;
    const label = document.createElement('div'); label.className = 'who'; label.textContent = row.role === 'user' ? 'YOU' : 'WALKEDIT';
    const content = document.createElement('p'); content.textContent = row.text;
    item.append(label, content); $('messages').append(item);
  }
  if (rows.length !== messageCount) { messageCount = rows.length; $('messages').scrollTop = $('messages').scrollHeight; }
}
const processing = data => ['reconstructing','rendering'].includes(data.state);
let viewer, tracksUrl, loadedUrl, requestId = 0;
function switchView(use3D) {
  $('viewer').hidden = !use3D;
  $('video-stage').hidden = use3D;
  $('skeleton-tab').setAttribute('aria-pressed',String(use3D));
  $('video-tab').setAttribute('aria-pressed',String(!use3D));
  if (use3D) { video.pause(); viewer?.resize(); }
  else viewer?.pause();
}
function configureViewer(url, label='', speed=1) {
  requestId++;
  viewer?.clear();
  viewer?.editor.load(null);
  loadedUrl = null;
  tracksUrl = url;
  switchView(false);
  $('view-bar').hidden = !url;
  $('video-tab').hidden = !video.hasAttribute('src');
  $('view-label').textContent = label;
  $('edited-track').textContent = 'Edited · '+speed+'×';
}
async function openViewer() {
  const id = ++requestId;
  if (!tracksUrl) return;
  if (loadedUrl === tracksUrl) { switchView(true); return; }
  const label = $('view-label').textContent;
  $('skeleton-tab').disabled = true;
  try {
    const [module,tracks] = await Promise.all([import('/static/viewer.js'),api(tracksUrl)]);
    if (id !== requestId) return;
    viewer ??= module.createViewer();
    switchView(true);
    const source = session?.result;
    viewer.load(tracks, source?.sample ? {
      times:source.source_times, keys:session.plan.keyframes, plant:session.plan.plant,
      save:layer=>send('Save joint keys',false,null,{revision:session.revision,layer})
    } : null);
    loadedUrl = tracksUrl;
    $('view-label').textContent = label;
  } catch {
    if (id !== requestId) return;
    switchView(false);
    $('view-label').textContent = '3D unavailable. Check WebGL 2 and the joint file.';
  } finally { $('skeleton-tab').disabled = false; }
}
$('skeleton-tab').onclick = openViewer;
$('video-tab').onclick = () => { requestId++; switchView(false); };
function demo() {
  configureViewer('/static/walk-demo.json','Demo · ACCAD Quick Walk · 1.5×',1.5);
  $('preview-kind').textContent = 'Sample motion';
  $('speed').firstChild.textContent = '1.5';
  $('source-duration').textContent = '4.00 s';
  $('edited-duration').textContent = '2.67 s';
  $('time-line').setAttribute('d','M12 88 L474 12');
  $('render-details').textContent = 'Demo only · Upload a clip to edit and export.';
  openViewer();
}
function display(data) {
  session = data;
  $('style-tools').hidden = !data.source?.sample;
  $('motionfix-tools').hidden = !motionFixReady || !data.source?.sample;
  if (data.source?.sample && data.revision !== displayedRevision) {
    const {style, strength, seed, motionfix, region, reach, smooth, plant, mix} = data.plan;
    $('region').value = region || 'full';
    $('reach').value = reach || 'free';
    $('mix').value = mix || 100;
    $('mix-value').textContent = $('mix').value+'%';
    $('smooth').checked = !!smooth;
    $('plant').checked = !!plant;
    $('refine-current').textContent = region ? $('region').selectedOptions[0].text+' · '+mix+'%' : 'Off';
    const drift = data.result?.foot_drift;
    $('drift').textContent = !drift ? '' : drift.samples ? 'Stance toe drift · '+drift.before+' → '+drift.after+' cm/s' : 'No sustained steps detected';
    $('style-current').textContent = motionfix ? 'MotionFix · seed '+seed : style ? style+' · '+strength+'% · seed '+seed : 'Original';
    $('walk-style').value = style || 'tired';
    $('style-strength').value = strength || 100;
    $('style-value').textContent = $('style-strength').value + '%';
  }
  updateHint();
  localStorage.setItem('walkedit-session', data.id);
  messages(data.messages);
  $('status-text').textContent = data.message;
  $('render-status').className = 'render-status' + (data.state === 'rendering' ? ' busy' : data.state === 'failed' ? ' failed' : '');
  if (data.uploaded) {
    $('upload-note').textContent = data.state === 'ready' ? 'Motion ready. Send a command below or choose another clip.' : data.message;
    $('upload-note').classList.toggle('failed',data.state === 'failed');
  }
  if (!data.source) {
    $('status-text').textContent = data.message;
    $('empty-stage').querySelector('p').textContent = data.state === 'failed' ? 'Choose another clip to retry.' : data.message;
    $('source-duration').textContent = '—';
    controls(data.state === 'reconstructing');
    return;
  }
  $('source-duration').textContent = `${data.source.seconds.toFixed(2)} s`;
  $('speed').replaceChildren(document.createTextNode(String(Number(data.plan.speed.toFixed(3)))), Object.assign(document.createElement('span'), {textContent:'×'}));
  $('scope').textContent = data.plan.start === null ? 'Whole motion' : `Source ${data.plan.start}–${data.plan.end} s`;
  $('ramp').textContent = data.plan.transition ? `${data.plan.transition} s transition at each edge` : 'No transition ramp';
  if (data.result && data.revision !== displayedRevision) {
    const base = `/api/sessions/${data.id}/renders/${data.revision}/`;
    if (!data.result.sample) {
      video.src = base + 'comparison.mp4';
      video.classList.add('ready');
      $('empty-stage').hidden = true;
    }
    $('preview-kind').textContent = data.result.sample ? 'ACCAD demo · Skeleton only' : 'Rendered 3D edit / 30 FPS';
    $('edited-duration').textContent = `${data.result.edited_seconds.toFixed(2)} s`;
    $('render-details').textContent = `${data.result.edited_frames} edited frames · final pose held after completion`;
    const downloads = [['download-plan','edit.json']];
    if (data.result.sample) {
      $('download-motion').firstChild.textContent = 'Joints JSON ';
      downloads.push(['download-motion','joints.json']);
    } else {
      $('download-motion').firstChild.textContent = 'Motion .pt ';
    }
    if (!data.result.sample) downloads.push(['download-video','comparison.mp4'],['download-motion','edited.pt']);
    for (const [id,file] of downloads) {
      $(id).href = base + file + '?download=true';
      $(id).removeAttribute('aria-disabled');
    }
    const times = data.result.source_times;
    const maxOutput = Math.max((times.length - 1) / data.result.output_fps, data.source.span);
    // Retain original frame indices when decimating the plot.
    const step = Math.max(1,Math.floor(times.length/140));
    const path = times.map((t,i) => (i%step===0 || i===times.length-1) ? `${i===0?'M':'L'}${(12+696*(i/data.result.output_fps)/maxOutput).toFixed(2)} ${(88-76*t/data.source.span).toFixed(2)}` : '').join(' ');
    $('time-line').setAttribute('d',path);
    $('identity-line').setAttribute('d',`M12 88 L${12+696*data.source.span/maxOutput} 12`);
    const keep3D = !$('viewer').hidden && displayedRevision !== null;
    configureViewer(data.result.viewer ? base+'joints.json' : null, 'Body joints · '+data.result.output_fps+' FPS', data.plan.speed);
    if (data.plan.motionfix) $('edited-track').textContent = 'MotionFix · TMED';
    if (data.plan.style) $('edited-track').textContent = data.plan.style+' · '+data.plan.strength+'%';
    if (data.plan.region) $('edited-track').textContent = 'Refined · '+$('refine-current').textContent;
    if (data.plan.keyframes) $('edited-track').textContent = 'Edited · '+data.plan.keyframes.keys.length+' keys';
    if ((data.result.sample || keep3D) && data.result.viewer) openViewer();
    displayedRevision = data.revision;
  }
  controls(data.state === 'rendering');
}
async function poll() {
  clearTimeout(polling);
  try { const data = await api(`/api/sessions/${session.id}`); display(data); if (processing(data)) polling = setTimeout(poll,1000); }
  catch(error) { controls(false); showError(error); $('status-text').textContent = 'Connection interrupted. Reload to check the render.'; }
}
function updateHint() {
  const hint = session?.source?.sample ? 'Try “Walk tired” or “Style confident at 70%”.' : 'Timing edits only for SMPL-X motion.';
  document.querySelector('.chat-note').textContent = hint + ' Quick buttons run locally.';
}
function refineControls() {
  const legs = $('region').value === 'legs';
  const canPlant = legs || $('region').value === 'full';
  for (const control of $('refine-form').elements) control.disabled = pending;
  $('clear-refinement').disabled = pending || !session?.plan?.region;
  $('plant').disabled = pending || !canPlant;
  $('reach').disabled = pending || legs;
  if (!canPlant) $('plant').checked = false;
  if (legs) $('reach').value = 'free';
  $('refine-note').textContent = $('plant').checked
    ? 'Keep the original pelvis path and reduce toe drift during the original steps. Correction is included in the export.'
    : 'Applies to the full clip. Unselected joints keep their original motion.';
}
$('region').onchange = $('plant').onchange = refineControls;
$('mix').oninput = () => { $('mix-value').textContent = $('mix').value+'%'; };
$('refine-form').onsubmit = event => {
  event.preventDefault();
  send('Refine '+$('region').value+' '+$('mix').value+'% '+$('reach').value+
    ($('smooth').checked ? ' smooth' : '')+($('plant').checked ? ' plant' : ''));
};
$('clear-refinement').onclick = () => send('Clear refinement');
$('style-strength').oninput = () => { $('style-value').textContent = $('style-strength').value+'%'; };
$('motionfix-tools').onsubmit = event => {
  event.preventDefault();
  const prompt = $('motionfix-prompt').value.trim();
  if (prompt) send('MotionFix: '+prompt);
};
$('generate-style').onclick = () => send('Style '+$('walk-style').value+' at '+$('style-strength').value+'%');
$('vary-style').onclick = () => send('New variation');
$('clear-style').onclick = () => send('Clear style');
let suggestion = null;
function dismiss() {
  suggestion = null;
  $('suggestion').hidden = true;
}
function configureLanguage(provider) {
  if (!provider) return;
  $('language-controls').hidden = false;
  $('parser-name').textContent = 'Local commands · Optional AI suggestions';
  $('provider-name').textContent = provider === 'openai' ? 'Suggest with OpenAI' : 'Suggest with local AI';
  $('provider-note').textContent = provider === 'openai'
    ? 'When selected, typed requests, edit settings and clip length go to OpenAI. Usage may incur charges.'
    : 'When selected, typed requests go to a local model. Review the timing before applying.';
}
$('use-model').onchange = () => {
  dismiss();
  const enabled = $('use-model').checked;
  $('command-hint').textContent = enabled ? 'Enter to preview · Apply to render' : 'Enter to send · Shift + Enter for a new line';
  $('command').placeholder = enabled ? 'Play the first second at half speed' : 'Set speed to 1.5x';
  $('send').setAttribute('aria-label', enabled ? 'Preview motion suggestion' : 'Send motion command');
  updateHint();
};
$('command').addEventListener('input',dismiss);
$('dismiss-plan').onclick = () => { dismiss(); $('command').focus(); };
$('apply-plan').onclick = () => {
  if (suggestion) send($('command').value,false,suggestion.id);
};
function abandonDraft() {
  return !viewer?.editor.dirty || window.confirm('Discard unsaved joint keys?');
}
window.addEventListener('beforeunload',event=>{
  if (viewer?.editor.dirty) { event.preventDefault(); event.returnValue=''; }
});
async function send(text, typed=false, token=null, keyEdit=null) {
  if (!keyEdit && !abandonDraft()) return;
  if (!text.trim() || pending || !session) return;
  dismiss();
  $('error').hidden = true;
  controls(true);
  $('status-text').textContent = 'Interpreting your command…';
  const base = '/api/sessions/'+session.id;
  try {
    if (typed && $('use-model').checked) {
      suggestion = await api(base+'/suggestions',post({text}));
      $('proposed-plan').textContent = suggestion.description;
      $('suggestion').hidden = false;
      $('status-text').textContent = session.message;
      controls(false);
      return;
    }
    const data = keyEdit ? await api(base+'/keyframes',post(keyEdit)) : token
      ? await api(base+'/suggestions/'+token+'/apply',{method:'POST'})
      : await api(base+'/messages',post({text}));
    display(data);
    $('command').value = '';
    if (processing(data)) polling = setTimeout(poll,700);
  } catch(error) {
    controls(false);
    $('status-text').textContent = session.message;
    showError(error);
  }
}
$('chat-form').addEventListener('submit',event => {event.preventDefault();send($('command').value,true);});
$('command').addEventListener('keydown',event => {if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();send($('command').value,true);}});
document.querySelectorAll('[data-command]').forEach(button => button.addEventListener('click',() => send(button.dataset.command)));
$('undo').addEventListener('click',() => send('Undo'));
async function newSession() {
  if (!abandonDraft()) return;
  const data = await api('/api/sessions',{method:'POST'});
  openSession(data);
}
function openSession(data) {
  dismiss();
  $('error').hidden = true;
  $('empty-stage').querySelector('p').textContent = 'Your next edit starts with a sentence.';
  $('upload-note').textContent = uploadReady ? 'Video is processed locally. The source clip is removed after fitting.' : setupNote;
  $('upload-note').classList.remove('failed');
  configureViewer(null);
  $('speed').firstChild.textContent = '1';
  clearTimeout(polling); messageCount = 0; $('messages').replaceChildren(); displayedRevision = null;
  video.pause(); video.removeAttribute('src');video.load();video.classList.remove('ready');$('empty-stage').hidden=false;
  $('edited-duration').textContent='—';$('preview-kind').textContent='Ready for your first edit';$('render-details').textContent='A command creates a new motion file and MP4.';
  document.querySelectorAll('.download').forEach(link=>{link.removeAttribute('href');link.setAttribute('aria-disabled','true');});
  $('time-line').setAttribute('d','M12 88 708 12');$('identity-line').setAttribute('d','M12 88 708 12');display(data);
}
$('new-session').addEventListener('click',()=>newSession().catch(showError));
let setupNote = '';
$('clip').addEventListener('change', () => {
  const file = $('clip').files[0];
  $('clip-name').textContent = file?.name || 'Choose video';
  $('upload-note').classList.remove('failed');
  $('upload-note').textContent = file ? 'Ready to reconstruct. This starts a separate session.' : setupNote;
  controls(false);
});
$('upload-form').addEventListener('submit',async event => {
  event.preventDefault();
  const file = $('clip').files[0];
  if (!file || pending || !uploadReady || !abandonDraft()) return;
  controls(true);
  $('error').hidden = true;
  $('upload-note').textContent = 'Uploading clip…';
  try {
    if (file.size > 50*1024*1024) throw new Error('Choose a video up to 50 MiB.');
    const data = await api('/api/videos',{method:'POST',headers:{'Content-Type':'video/mp4'},body:file});
    $('clip').value = '';
    $('clip-name').textContent = 'Choose video';
    openSession(data);
    polling = setTimeout(poll,500);
  } catch(error) {
    $('upload-note').classList.add('failed');
    $('upload-note').textContent = error.message;
    controls(false);
  }
});
async function initialize() {
  controls(true);
  try {
    const health = await api('/api/health');
    motionFixReady = health.motionfix;
    configureLanguage(health.llm);
    defaultReady = health.ready;
    uploadReady = !health.upload_error;
    if (health.source?.sample) {
      $('upload-form').hidden = !uploadReady;
      document.querySelector('.model-tag').textContent = 'ACCAD / Joint editor';
      document.querySelector('.intro').textContent = 'Drag a wrist or ankle on the edited walk, then save your joint keys.';
    }
    setupNote = health.upload_error || 'Processed locally. The video is removed after fitting.';
    $('upload-note').textContent = setupNote;
    const saved = localStorage.getItem('walkedit-session');
    if (saved && /^[a-f0-9]{32}$/.test(saved)) {
      try { display(await api('/api/sessions/'+saved)); }
      catch (error) { if (!defaultReady) showError(error); }
    }
    if (!session && defaultReady) await newSession();
    if (!session) {
      $('status-text').textContent = uploadReady ? 'Choose a video to begin.' : 'Motion setup required';
      $('empty-stage').querySelector('p').textContent = uploadReady ? 'Choose a video to reconstruct your motion.' : setupNote;
      controls(false);
      demo();
      return;
    }
    if (processing(session)) poll();
    if (!session.uploaded && !session.result && health.reference_available) {
      video.src='/reference.mp4'; video.classList.add('ready'); $('empty-stage').hidden=true;
      $('preview-kind').textContent='Reference example / 1.5× — send a command to edit';
    }
  } catch(error) { showError(error);controls(false); }
}
initialize();
