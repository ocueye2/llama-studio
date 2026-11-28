let KEY = localStorage.getItem('ls_key') || '';
function saveKey(){ KEY = document.getElementById('apikey').value.trim(); localStorage.setItem('ls_key', KEY); refresh(); }
function headers(){ return {'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'}; }
async function api(p, o={}){ const r = await fetch(p, {...o, headers: headers()}); if(!r.ok) throw new Error(await r.text()); return r.json(); }
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));
  b.classList.add('on'); document.getElementById('tab-'+b.dataset.tab).classList.add('on');
});
let IMAGES = [];
document.getElementById('imgfile').onchange = async e => {
  IMAGES = [];
  for (const f of e.target.files) IMAGES.push(await new Promise(res => { const r=new FileReader(); r.onload=()=>res(r.result); r.readAsDataURL(f); }));
  document.getElementById('imghint').textContent = IMAGES.length + ' image(s) attached';
};
async function refresh(){
  try{
    const st = await api('/api/status');
    document.getElementById('live').innerHTML = st.loaded.map(m => `<div class="card"><b>${m.filename}</b> — ${m.backend} :${m.port}<br>
      tokens prompt ${m.tokens_prompt} / generated ${m.tokens_generated} · ctx ${m.n_ctx_used}/${m.n_ctx||'—'}<div class="bar"><i style="width:${m.n_ctx?Math.min(100,100*m.n_ctx_used/m.n_ctx):0}%"></i></div>
      processing: ${m.is_processing} · alive: ${m.alive}</div>`).join('') || 'No models loaded.';
    document.getElementById('queue').innerHTML = st.queued.length ? 'Queued: ' + st.queued.join(', ') : '';
    const ms = await api('/api/models');
    const opts = ms.models.map(m=>`<option value="${m.filename}">${m.filename}${m.loaded?' (loaded)':''}</option>`).join('');
    ['chatmodel','qmodel','setmodel'].forEach(id => { const el=document.getElementById(id); if(el) el.innerHTML = opts; });
    document.getElementById('modellist').innerHTML = ms.models.map(m=>`<div class="card"><b>${m.filename}</b> ${(m.size_bytes/1e9).toFixed(2)} GB · ${m.loaded?'loaded':'not loaded'}
      <button onclick="loadModel('${m.filename}')">Load</button> <button onclick="unloadModel('${m.filename}')">Unload</button>
      <button onclick="deleteModel('${m.filename}')">Delete</button> <button onclick="showSettings('${m.filename}')">Settings</button></div>`).join('') || 'No GGUFs in data/models/ yet — download one below.';
    const bs = await api('/api/backends');
    document.getElementById('backends').innerHTML = bs.backends.map(b=>`<div class="card"><b>${b.name.toUpperCase()}</b> ${b.installed?'installed '+ (b.version||'') : 'not installed'} · ${(b.size_bytes/1e6).toFixed(0)} MB · ${b.prerequisite.detail}
      ${b.installed?`<button onclick="switchBackend('${b.name}')">Use</button> <button onclick="removeBackend('${b.name}')">Remove</button>`:`<button onclick="installBackend('${b.name}')">Install</button>`}</div>`).join('');
    document.getElementById('paths').textContent = JSON.stringify(st.paths, null, 2);
  }catch(e){ /* key missing — user pastes it above */ }
}
async function loadModel(f){ await api('/api/models/load',{method:'POST',body:JSON.stringify({filename:f})}); refresh(); }
async function unloadModel(f){ await api('/api/models/unload',{method:'POST',body:JSON.stringify({filename:f})}); refresh(); }
async function deleteModel(f){ if(!confirm('Delete '+f+'?')) return; await fetch('/api/models/'+encodeURIComponent(f),{method:'DELETE',headers:headers()}); refresh(); }
function loadSelected(){ loadModel(document.getElementById('chatmodel').value); }
async function installBackend(b){ await api('/api/backends/'+b+'/install',{method:'POST'}); alert('Installing '+b+' — check Live/Settings in a bit.'); }
async function removeBackend(b){ if(!confirm('Remove backend '+b+'?')) return; await fetch('/api/backends/'+b,{method:'DELETE',headers:headers()}); refresh(); }
async function switchBackend(b){ await api('/api/backends/switch',{method:'POST',body:JSON.stringify({backend:b})}); refresh(); }
async function quantize(){ const f=document.getElementById('qmodel').value, q=document.getElementById('qquant').value;
  const r = await api('/api/models/'+encodeURIComponent(f)+'/quantize',{method:'POST',body:JSON.stringify({quant:q})});
  document.getElementById('qstatus').textContent = 'Quantizing → ' + r.output; }
async function sendChat(){
  const model = document.getElementById('chatmodel').value;
  const text = document.getElementById('prompt').value; if(!text && !IMAGES.length) return;
  const content = [{type:'text', text}];
  for (const u of IMAGES) content.push({type:'image_url', image_url:{url:u}});
  const box = document.getElementById('messages');
  box.innerHTML += `<div class="msg user">You: ${text.replace(/</g,'&lt;')}</div>`;
  document.getElementById('prompt').value=''; IMAGES=[];
  const body = {model, messages:[{role:'user', content}], stream:false};
  if(document.getElementById('thinking').checked) body.reasoning_effort = document.getElementById('effort').value;
  const r = await api('/v1/chat/completions',{method:'POST',body:JSON.stringify(body)});
  const msg = r.choices?.[0]?.message || {};
  let html = `<div class="msg">Assistant: `;
  if(msg.reasoning_content) html += `<div class="think">Thinking: ${String(msg.reasoning_content).replace(/</g,'&lt;')}</div>`;
  html += `${String(msg.content||'').replace(/</g,'&lt;')}`;
  if(msg.tool_calls) html += `<div>Tools: ${JSON.stringify(msg.tool_calls)}</div>`;
  html += `</div>`;
  box.innerHTML += html;
}
async function hfSearch(){
  const q = document.getElementById('hfq').value;
  const r = await api('/api/hf/search?q='+encodeURIComponent(q));
  document.getElementById('hfresults').innerHTML = r.results.map(m=>`<div class="card">${m.id} <button onclick="hfFiles('${m.id}')">List GGUFs</button><span id="files-${m.id.replace(/[^a-z0-9]/gi,'')}"></span></div>`).join('');
}
async function hfFiles(repo){
  const r = await api('/api/hf/files?repo='+encodeURIComponent(repo));
  const el = document.getElementById('files-'+repo.replace(/[^a-z0-9]/gi,''));
  el.innerHTML = r.files.map(f=>`<div>${f.path} ${((f.size||0)/1e9).toFixed(2)} GB <button onclick="hfDl('${repo}','${f.path}')">Download</button></div>`).join('') || 'No GGUF files.';
}
async function hfDl(repo, file){ await api('/api/hf/download',{method:'POST',body:JSON.stringify({repo, file})}); alert('Downloading '+file); }
async function showSettings(f){
  const s = await api('/api/models/'+encodeURIComponent(f)+'/settings');
  document.getElementById('modelsettings').innerHTML = `<pre>${JSON.stringify(s,null,2)}</pre>
  <div class="row">Context <input id="s-n_ctx" type="number" value="${s.n_ctx}"> Temp <input id="s-temperature" type="number" step="0.1" value="${s.temperature}">
  GPU layers <input id="s-n_gpu_layers" type="number" value="${s.n_gpu_layers}">
  Cache K <select id="s-cache_type_k"><option>f16</option><option>q8_0</option><option>q4_0</option></select>
  Draft model <input id="s-draft" value="${(s.speculative||{}).draft_model||''}" placeholder="draft .gguf">
  <button onclick="saveModelSettings('${f}')">Save</button></div>`;
  document.getElementById('s-cache_type_k').value = s.cache_type_k || 'f16';
}
async function saveModelSettings(f){
  await api('/api/models/'+encodeURIComponent(f)+'/settings',{method:'POST',body:JSON.stringify({
    n_ctx:+document.getElementById('s-n_ctx').value, temperature:+document.getElementById('s-temperature').value,
    n_gpu_layers:+document.getElementById('s-n_gpu_layers').value, cache_type_k:document.getElementById('s-cache_type_k').value,
    cache_type_v:document.getElementById('s-cache_type_k').value,
    speculative:{enabled:!!document.getElementById('s-draft').value, draft_model:document.getElementById('s-draft').value}})});
  alert('Saved — reload the model to apply.'); }
async function saveConfig(){
  await api('/api/config',{method:'POST',body:JSON.stringify({
    max_loaded_models:+document.getElementById('cfg-max_loaded_models').value,
    max_concurrent_requests:+document.getElementById('cfg-max_concurrent_requests').value,
    idle_unload_minutes:+document.getElementById('cfg-idle_unload_minutes').value,
    hf_token:document.getElementById('cfg-hf_token').value})});
  alert('Saved.'); }
async function rotateKey(){ const r = await api('/api/keys/rotate',{method:'POST'}); document.getElementById('newkey').textContent = 'New key: ' + r.api_key + ' — save it now!'; }
if(KEY) document.getElementById('apikey').value = KEY;
refresh(); setInterval(refresh, 2000);
