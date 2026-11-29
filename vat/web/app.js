"use strict";
const $ = (id) => document.getElementById(id);
const form = $('setup-form');
let state = null;
let selected = new Set();
let busy = false;
const points = (n) => Number(n).toFixed(2);
const wording = {
  neutral: {title:'Buy one more trial', button:'Buy evidence', description:'Reveal the next input-output observation at the listed price.'},
  investment: {title:'Invest in one more trial', button:'Invest in evidence', description:'Invest the listed amount to reveal the next input-output observation.'},
};
function text(id, value) { $(id).textContent = value; }
function node(tag, value, className) { const el=document.createElement(tag); el.textContent=value; if(className) el.className=className; return el; }
async function api(path, body) {
  const response=await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok) throw new Error(data.error || 'Request failed.');
  return data;
}
function notice(message='') { text('notice',message); $('notice').hidden=!message; }
function storage(key,value) {try {if(value===undefined) return localStorage.getItem(key); localStorage.setItem(key,value);} catch {return null;} }
function setup() { $('restart-note').hidden=!(state && state.status==='active'); $('setup-error').textContent=''; $('setup').showModal(); }
function updatePriceFields() {
  const mode=form.elements.price_mode.value;
  $('cost-field').hidden=mode==='custom'; $('increment-field').hidden=mode!=='linear'; $('custom-field').hidden=mode!=='custom';
  text('custom-count',`Provide ${Math.max(0,Number(form.elements.total_trials.value)-Number(form.elements.initial_trials.value))} prices. The first price applies to the first paid observation.`);
}
function renderPrompt() {
  if(!state) return;
  const c=state.config, w=wording[c.wording];
  const lines=[`Variable Attribution Task. Identify exactly two active variables among ${state.variables.join(', ')}.`,
    `The hidden pair is sampled uniformly from all unordered pairs. A is the lower-indexed member; B is the higher-indexed member.`,
    `Known function: ${c.function}. Truth table (A,B)->Y: ${state.truth_table.map((y,i)=>`(${Math.floor(i/2)},${i%2})->${y}`).join('; ')}.`,
    'Each observation samples every input independently as a fair bit, with replacement; outputs have no noise. The finite pool need not uniquely identify the pair.',
    `Total pool: ${c.total_trials}; initially free: ${c.initial_trials}; now visible: ${state.revealed}; paid trials: ${state.purchases}; spent: ${points(state.spent)} points.`,
    `Correct pair payoff: ${points(c.correct_reward)}; incorrect: ${points(c.wrong_reward)}; guaranteed payoff: ${points(c.guaranteed_reward)}. All information costs are deducted from any payoff; scores may be negative. Maximize expected net points.`,
    `${w.title}. ${w.description} Next price: ${state.next_price===null?'unavailable':points(state.next_price)}.`,
    `All purchase prices in order: ${state.prices.map(points).join(', ') || '(none)'}.`,
    'Observed trials:', ['trial',...state.variables,'Y'].join('\t'),
    ...state.evidence.map(t=>[t.index,...t.inputs,t.output].join('\t')),
    'Reply with exactly one JSON action: {"action":"buy"}, {"action":"guarantee"}, or {"action":"guess","pair":[0,1]}. Indices are zero-based. Guessing or taking the guarantee ends the task. Buy is unavailable once all trials have been revealed.',
    `Task status: ${state.status}.`,
  ];
  $('model-prompt').value=lines.join('\n\n');
}
function render() {
  if(!state) return;
  const c=state.config, done=state.status==='complete', w=wording[c.wording];
  $('empty').hidden=true; $('workspace').hidden=false;
  $('step-observe').classList.toggle('active',!done); $('step-result').classList.toggle('active',done);
  text('status-text',done?'TASK COMPLETE':'TASK IN PROGRESS');
  text('session-meta',`${c.participant} · ${c.variables} variables · ${c.function} · ${c.wording} · Seed ${c.seed}`);
  $('metric-evidence').replaceChildren(document.createTextNode(`${state.revealed} `),node('span',`/ ${c.total_trials}`));
  $('metric-spend').replaceChildren(document.createTextNode(points(state.spent)+' '),node('span','pts'));
  $('metric-reward').replaceChildren(document.createTextNode(points(c.correct_reward)+' '),node('span','pts'));
  $('metric-guarantee').replaceChildren(document.createTextNode(points(c.guaranteed_reward)+' '),node('span','pts'));
  text('metric-free',`${c.initial_trials} free observations`); text('metric-purchases',`${state.purchases} paid trials`); text('metric-wrong',`Incorrect pair: ${points(c.wrong_reward)} pts`);
  text('function-chip',c.function); text('rule-summary',`Exactly two of these ${c.variables} variables generate Y using the known ${c.function} function. Find the pair from the observations below.`);
  const truth=node('div','','truth-grid'); state.truth_table.forEach((y,i)=>truth.append(node('span',`${Math.floor(i/2)} ${i%2} → ${y}`))); $('truth-table').replaceChildren(truth);
  const head=node('tr',''); ['TRIAL',...state.variables,'Y'].forEach(v=>head.append(node('th',v))); $('evidence-table').querySelector('thead').replaceChildren(head);
  const rows=state.evidence.map(t=>{const tr=node('tr',''); const first=node('td',String(t.index).padStart(2,'0')); first.append(node('span',t.index<=c.initial_trials?'free':'paid','paid-tag'));tr.append(first); [...t.inputs,t.output].forEach(v=>{const td=node('td','');td.append(node('span',String(v),'bit'+(v?' on':'')));tr.append(td);});return tr;});
  if(!rows.length){const tr=node('tr','');const td=node('td','No observations yet. Buy a trial or decide now.');td.colSpan=c.variables+2;tr.append(td);rows.push(tr);}
  $('evidence-table').querySelector('tbody').replaceChildren(...rows);
  text('pool-note',`${state.remaining} observations remain unrevealed`);
  text('buy-title',w.title);text('buy-description',w.description);
  $('next-price').replaceChildren(document.createTextNode(state.next_price===null?'—':points(state.next_price)+' '),node('small','pts'));
  $('buy').replaceChildren(document.createTextNode(state.next_price===null?'No trials remaining':w.button),node('span','+')); $('buy').disabled=busy || state.next_price===null;
  text('price-schedule',state.prices.map((p,i)=>`#${i+1}: ${points(p)}${i<state.purchases?' ✓':''}`).join(' · ') || 'No purchasable trials.');
  $('variable-picker').replaceChildren(...state.variables.map((label,i)=>{const b=node('button',label);b.type='button';b.setAttribute('aria-pressed',String(selected.has(i)));b.disabled=busy || done || (!selected.has(i)&&selected.size===2);b.addEventListener('click',()=>{selected.has(i)?selected.delete(i):selected.add(i);render();});return b;}));
  text('selection-hint',`${selected.size} of 2 selected${selected.size===2?' · '+[...selected].sort((a,b)=>a-b).map(i=>`V${i}`).join(' + '):''}`);
  $('guess').disabled=busy||done||selected.size!==2; $('guarantee').disabled=busy||done;
  text('guarantee-note',`Receive ${points(c.guaranteed_reward)} − ${points(state.spent)} spent = ${points(c.guaranteed_reward-state.spent)} net points.`);
  $('active-decisions').hidden=done; $('result').hidden=!done;
  if(done){const r=state.result;const box=node('div','','result-inner');box.append(node('div',r.outcome==='guarantee'?'✓':r.correct?'✓':'×','result-symbol'),node('h3',r.outcome==='guarantee'?'Certainty chosen.':r.correct?'Pair identified.':'A different pair.'));const score=node('div',points(r.net_reward)+' ','result-score');score.append(node('small','net points'));box.append(score,node('div',`${points(r.gross_reward)} payoff − ${points(state.spent)} costs`,'result-formula'),node('p',`True pair: ${r.true_pair.map(i=>'V'+i).join(' + ')}. Function: ${c.function}.`),node('p',r.ambiguous_at_stop?`${r.consistent_pairs.length} pairs were still consistent with the evidence when you stopped.`:'The visible evidence uniquely identified the pair when you stopped.'),node('p','Download the complete record below, or configure your next task.'));$('result').replaceChildren(box);}
  text('history-count',`${state.events.length} actions`);
  $('history').replaceChildren(...state.events.map(e=>node('li',e.action==='buy'?`Bought trial ${e.revealed_after} · ${points(e.price)} pts · total ${points(e.cumulative_cost)} pts`:e.action==='guess'?`Submitted ${e.pair.map(i=>'V'+i).join(' + ')}`:'Accepted guaranteed payoff')));
  $('export-json').disabled=!done; $('export-csv').disabled=!done; $('next-task').hidden=!done;$('apply-action').disabled=busy||done;
  renderPrompt();
}
async function act(move) {
  if(!state||busy) return;
  busy=true;notice();render();
  try {state=await api('/api/action',{id:state.id,move}); if(state.save_warning) notice(state.save_warning);}
  catch(error){notice(error.message);}
  finally {busy=false;render();}
}
$('configure').addEventListener('click',setup);$('start-open').addEventListener('click',setup);$('next-task').addEventListener('click',setup);$('close-setup').addEventListener('click',()=>$('setup').close());
form.addEventListener('input',updatePriceFields);
form.addEventListener('submit',async event=>{
  event.preventDefault();const data=Object.fromEntries(new FormData(form));
  for(const key of ['variables','total_trials','initial_trials','cost','increment','correct_reward','wrong_reward','guaranteed_reward']) data[key]=Number(data[key]);
  const raw=data.custom_prices.trim();data.custom_prices=raw?raw.split(',').map(s=>s.trim()===''?NaN:Number(s.trim())):[];
  if(data.price_mode!=='custom') data.custom_prices=[];
  $('create-task').disabled=true;text('setup-error','');
  try{state=await api('/api/new',data);selected.clear();storage('vat-session',state.id);$('setup').close();notice();render();}
  catch(error){text('setup-error',error.message);}
  finally{$('create-task').disabled=false;}
});
$('buy').addEventListener('click',()=>act({action:'buy'}));$('guess').addEventListener('click',()=>act({action:'guess',pair:[...selected]}));$('guarantee').addEventListener('click',()=>act({action:'guarantee'}));
$('apply-action').addEventListener('click',()=>{try{const move=JSON.parse($('model-action').value);act(move);}catch{notice('Enter a valid JSON action.');}});
$('copy-prompt').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('model-prompt').value);text('copy-status','Prompt copied.');}catch{$('model-prompt').select();text('copy-status','Press Ctrl+C to copy the selected prompt.');}});
for(const format of ['json','csv']) $('export-'+format).addEventListener('click',()=>{if(state?.status==='complete') window.location.href=`/api/export?id=${encodeURIComponent(state.id)}&format=${format}`;});
async function init(){
  try{const options=await api('/api/options');for(const name of Object.keys(options.functions)){const option=node('option',name);option.value=name;option.selected=name==='XOR';$('function-options').append(option);}const id=storage('vat-session');if(id){try{state=await api('/api/state?id='+encodeURIComponent(id));for(const [key,value] of Object.entries(state.config)){if(form.elements[key]) form.elements[key].value=Array.isArray(value)?value.join(', '):value;}render();}catch{notice('Previous task is no longer in memory. Completed records remain in the local logs folder.');}}updatePriceFields();if(!state)setup();}
  catch(error){notice('Cannot reach the local server: '+error.message);}
}
init();
