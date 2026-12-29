'use strict';
const $=s=>document.querySelector(s), panel=$('#panel'), tabs=[...document.querySelectorAll('.tabs button')];
let d,cn=false,active=0,seq=0;
const tr=(a,b)=>cn?b:a, fmt=(v,n=2)=>v.toFixed(n), ids=['hMOF-5032952','hMOF-5032614'];
const state={heat:30,e:.08,ref:'13X',price:2,mof:30,gas:0,sample:'strict_valid',crystal:'hMOF-3001056',temp:298,pt:7};
const row=(a,b)=>`<div class="row pair"><span>${a}</span><b>${b}</b></div>`;
const note=t=>`<p class="note">${t}</p>`;
const grid=(left,right)=>`<div class="grid"><div>${left}</div><div id="results">${right}</div></div>`;
const range=(id,label,min,max,step)=>`<label><span class="pair">${label}<output id="${id}Value">${state[id]}</output></span><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${state[id]}"></label><div class="axis pair"><span>${min}</span><span>${max}</span></div>`;
const select=(id,label,list)=>`<label>${label}<select id="${id}">${list.map(v=>`<option ${v==state[id]?'selected':''}>${v}</option>`).join('')}</select></label>`;
function bind(ids,update){
 for(const key of ids)$('#'+key).oninput=ev=>{
   state[key]=+ev.target.value;$('#'+key+'Value').textContent=state[key];update();
 };update();
}
function toggle(id,labels,keys=labels.map((_,i)=>i)){
 return `<div class="options">${labels.map((t,i)=>`<button data-key="${id}" data-v="${keys[i]}" aria-pressed="${keys[i]===state[id]}">${t}</button>`).join('')}</div>`;
}
panel.addEventListener('click',e=>{
 const b=e.target.closest('button[data-key]');if(!b)return;
 const k=b.dataset.key;state[k]=k==='gas'?+b.dataset.v:b.dataset.v;render();
 panel.querySelector(`[data-key="${k}"][aria-pressed=true]`).focus({preventScroll:true});
});
function chart(labels,series,marker,unit,threshold=null){
 const narrow=innerWidth<620,w=narrow?320:625,h=narrow?235:255,l=39,r=w-14,b=h-32;
 const all=series.flat().map(p=>p[1]),low=threshold?50:0,hi=threshold?100:Math.ceil(Math.max(...all)*1.08*10)/10;
 const start=series[0][0][0],end=series[0].at(-1)[0],x=t=>l+(t-start)*(r-l)/(end-start),y=v=>b-(v-low)*(b-19)/(hi-low);
 let s=`<div class="legend">${labels.map((v,i)=>`<b class="${i?'green':'red'}">${v}</b>`).join('')}<span>${unit}</span></div><svg class="plot" viewBox="0 0 ${w} ${h}" role="img" aria-label="${unit}" font-size="14" fill="#535e68">`;
 for(let j=0;j<=5;j++){
  let a=low+(hi-low)*j/5,t=start+(end-start)*j/5;
  s+=`<path stroke="${a===threshold?'#A6344E':'#E4DECB'}" stroke-dasharray="${a===threshold?'5 4':'none'}" d="M${l} ${y(a)}H${r}"/><text x="${l-7}" y="${y(a)+4}" text-anchor="end">${+fmt(a)}</text><text x="${x(t)}" y="${b+21}" text-anchor="middle">${+fmt(t)}</text>`;
 }
 s+=`<path stroke="#245885" stroke-dasharray="4 4" d="M${x(marker)} 12V${b}"/>`;
 series.forEach((line,i)=>{
  const color=i?'#2E6F5E':'#A6344E';
  s+=`<polyline fill="none" stroke="${color}" stroke-width="2.8" points="${line.map(([a,v])=>x(a)+','+y(v)).join(' ')}"/>`;
  for(const [a,v] of line)s+=`<circle cx="${x(a)}" cy="${y(v)}" r="3.4" fill="${color}"/>`;
  s+=`<circle cx="${x(marker)}" cy="${y(interp(line,marker,1))}" r="5.8" stroke="#FCFBF7" stroke-width="2" fill="${color}"/>`;
 });
 return s+'</svg>';
}
function interp(rows,t,k){
 let j=rows.findIndex(r=>r[0]>=t);if(j<0)return rows.at(-1)[k];if(!j)return rows[0][k];
 let a=rows[j-1],b=rows[j];return a[k]+(b[k]-a[k])*(t-a[0])/(b[0]-a[0]);
}
function heat(){
 const data=ids.map(i=>d.heat[i]);
 panel.innerHTML=grid(`<h3>${tr('When does recovery fall below 90%?','何时回收率跌破 90%？')}</h3>${note(tr('Change the CO₂ adsorption heat at fixed cycle settings. Stronger binding heats the bed and can leave more gas behind.','在固定循环条件下改变 CO₂ 吸附热。更强的吸附会使床层升温，也可能增加再生后滞留的气体。'))}${range('heat','Qst  /  kJ mol⁻¹',15,55,.5)}
${note(tr('Last passing heat at 80 cells, with purity ≥95% and recovery ≥90%.','80 单元下满足纯度 ≥95%、回收率 ≥90% 的最高已测吸附热。'))}
${data.map((v,i)=>row(ids[i],v.edge.filter(p=>p[1]>=90&&p[3]>=95).at(-1)[0]+' kJ/mol')).join('')}`,'');
 bind(['heat'],()=>{
  const t=state.heat;
  $('#results').innerHTML=`<div class="chart">${chart(ids,data.map(v=>v.sweep),t,tr('Recovery (%)','回收率 (%)'),90)}
  <table><tr><th>${tr('Crystal','晶体')}</th><th>${tr('Recovery','回收率')}</th><th>kWh/t CO₂</th></tr>
  ${data.map((v,i)=>`<tr><td>${ids[i]}</td><td>${fmt(interp(v.sweep,t,1))}%</td><td>${fmt(interp(v.sweep,t,2))}</td></tr>`).join('')}</table></div>
  ${note(tr('Qst (kJ/mol) on the horizontal axis. Dots are 40-cell simulations with linear interpolation. Separate 80-cell runs bracket the thresholds at 27–27.5 and 38–38.5 kJ/mol.','横轴为 Qst（kJ/mol）。圆点为 40 单元模拟，点间线性插值。独立的 80 单元计算将边界限定在 27–27.5 和 38–38.5 kJ/mol。'))}`;
 });
}
function prices(){
 panel.innerHTML=grid(`<h3>${tr('What can the sorbent cost?','吸附剂最高可接受单价')}</h3>${select('ref',tr('Compare against','参照材料'),['13X','CALF-20'])}${range('e',tr('Power · USD/kWh','电价 · USD/kWh'),.04,.12,.005)}${range('price',state.ref+' · USD/kg',state.ref==='13X'?1:10,state.ref==='13X'?50:30,1)}${range('mof',ids[0]+' · USD/kg',1,100,1)}`,'');
 $('#ref').onchange=e=>{state.ref=e.target.value;state.price=state.ref==='13X'?2:10;prices();$('#ref').focus({preventScroll:true})};
 bind(['e','price','mof'],()=>{
  const {e,ref,price,mof}=state;
  const cost=(name,p)=>Math.min(...d.front[name].map(([a,b,w])=>a+b*p+w*e));
  let base=cost(ref,price),target=cost(ids[0],mof),limit=Math.max(...d.front[ids[0]].map(([a,b,w])=>(base-a-w*e)/b));
  $('#results').innerHTML=`<div class="chart">${tr('Break-even price for','盈亏平衡单价')} ${ids[0]}<div class="big">${fmt(limit)} USD/kg</div>
  ${row(ref,fmt(base)+' USD/t')+row(ids[0],fmt(target)+' USD/t')+row(tr('Savings per tonne of CO₂','每吨 CO₂ 净节省'),fmt(base-target)+' USD/t')}
  ${note(tr('Parametric 2022 USD. The least expensive feasible 80-cell cycle is selected for each material at every price. A negative saving means the MOF costs more. Scenario prices are assumptions.','按 2022 年美元估算。每次调价均为各材料重选满足要求的最低成本 80 单元工况。负节省表示 MOF 成本更高，单价均为情景假设。'))}</div>`;
 });
}
function evidence(){
 const {gas,sample}=state;
 let controls=toggle('gas',['Coal VSA','CBM PVSA',tr('Cracked C₃','裂解气 C₃'),tr('Cryo-H₂','低温 H₂'),tr('Non-MOF','非 MOF'),tr('Blind','盲测')]);
 const cards=[
 [tr('Fixed-bed work MAE','固定床比功 MAE'),toggle('sample',[tr('198 raw','198 原始'),tr('197 valid','197 有效'),tr('142 clean','142 洁净')],['locked_raw','strict_valid','raw_clean'])+
 Object.entries(d.repair[sample]).map(([m,v],i)=>row(['SpbNet','SpbNet-Iso','SpbNet-6Site','TP-4.9k','TP-98k'][i],fmt(v)+' kWh/t')+`<div class="bar" style="width:${v/d.repair[sample].spb_multi*100}%"></div>`).join(''),
 tr('One six-site replay exceeds 100% purity by 7.1 × 10⁻⁹ percentage points. The 197-pair comparison removes it from every method. The matched advantage is uncertain.','一条六位点结果的纯度超出 100% 约 7.1 × 10⁻⁹ 个百分点。197 对比较对所有方法共同剔除此项。同规模优势仍有不确定性。')],
 [tr('Methane purity and recovery','甲烷纯度与回收率'),Object.entries(d.cbm).map(([i,n])=>row(i,n+' / 4')).join(''),tr('Heat pairs passing both 90% targets. The lowest heat pair for XILLEL gives recovery above 100% and fails the physical check.','四组吸附热中同时达到双 90% 的组数。XILLEL 最低热组合的回收率超过 100%，判作无效。')],
 [tr('Propane / propylene','丙烷 / 丙烯'),row(tr('Paired crystals','配对晶体'),d.c3[0])+row(tr('Selectivity reversals','选择性反转'),d.c3[1]),tr('The preferred gas switches between infinite dilution and 1 bar. This is an equilibrium comparison.','从无限稀释到 1 bar，优先吸附的气体发生变化。此项只比较吸附平衡。')],
 [tr('Usable H₂ at 77 K','77 K 可交付氢量'),['Unified_4996','LightGBM_4996','Unified_97862','LightGBM_97862','descriptor_only_97862'].map(k=>row(k.replaceAll('_',' '),fmt(d.h2[k],3)+' g/L')).join(''),tr('Delivery MAE from 100 to 2 bar for 200 crystals, including four inverted references. The descriptor-only head has the lowest error.','200 个晶体从 100 到 2 bar 的交付量 MAE，含四条倒置参考曲线。仅用描述符的预测头误差最低。')],
 [tr('Beyond MOFs','跨材料迁移'),Object.entries(d.counts).map(([k,v])=>row(k.toUpperCase(),v)).join('')+row(tr('Total','合计'),Object.values(d.counts).reduce((a,b)=>a+b)),tr('Wins against descriptor and probe-enhanced trees across 32 comparisons','在 32 项比较中相对描述符树和增强探针树的胜出数')+' · '+d.wins.join(' / ')],
 [tr('Reserved families','留出家族'),row(tr('Compliance checks','物理合规检查'),d.blind.all)+row(tr('Labeled crystals','有标签晶体'),d.blind.labeled_ids)+row(tr('Gains vs SpbNet','优于 SpbNet'),d.blind.gain_positive+' / 24')+row(tr('Positive 95% intervals','95% 区间完全为正'),d.blind.ci_above_zero+' / 24'),tr('Archived aggregates only. No C₃ labels were available for this test.','仅展示既有汇总。本次盲测无 C₃ 标签。')]
 ];
 const [title,rows,desc]=cards[gas];
 const ranks=gas===0 ? note(tr('Rank by uptake at 2.5 bar → rank by work among feasible beds','2.5 bar 吸附量排名 → 达标床层比功排名'))+ids.map(i=>row(i,d.heat[i].rank.join(' → '))).join('') : '';
 panel.innerHTML=controls+grid(`<h3>${title}</h3>`+note(desc)+ranks,`<div class="chart">${rows}</div>`);
}
async function sandbox(){
 const ticket=++seq, live=document.documentElement.dataset.mode==='live';
 const choices=[...new Set(d.curves.map(r=>r.crystal_id))];
 panel.innerHTML=grid(`<h3>${tr('Crystal to isotherm','晶体等温线')}</h3><span class="mode" id="mode">${tr('Loading…','加载中…')}</span>`+select('crystal',tr('Crystal','晶体'),choices)+select('temp',tr('Temperature (K)','温度 (K)'),[298,308,318])+note(tr('Pure gases. Temperatures above 298 K are model extrapolations. For live CPU inference, open the local server URL.','纯组分预测。高于 298 K 的结果属模型外推。打开本地服务地址即可进行 CPU 实时推理。'))+'<code>python sandbox/server.py</code>','');
 for(const k of ['crystal','temp'])$('#'+k).onchange=e=>{state[k]=k==='temp'?+e.target.value:e.target.value;sandbox();$('#'+k).focus({preventScroll:true})};
 let r=d.curves.find(v=>v.crystal_id===state.crystal&&v.T_K===state.temp),ok=false;
 if(live)try{
  const res=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({crystal_id:r.crystal_id,T_K:r.T_K,pressure_bar:r.pressure_bar}),signal:AbortSignal.timeout(45000)});
  if(!res.ok)throw Error();const next=await res.json();
  if(next.sha256!==r.sha256||next.cif_sha256!==r.cif_sha256||!next.checks.strictly_increasing)throw Error();
  r=next;ok=true;
 }catch{}
 if(ticket!==seq||active!==3)return;
 $('#mode').textContent=ok?tr('Live CPU · v1.1','实时 CPU · v1.1'):tr('Precomputed · v1.1','预计算 · v1.1');
 const p=r.pressure_bar;
 $('#results').innerHTML='<div class="chart"><div id="curve"></div>'+select('pt',tr('Pressure (bar)','压力 (bar)'),p)+'<div id="q"></div></div>';
 const pick=$('#pt');pick.selectedIndex=state.pt;
 pick.onchange=()=>{
  const j=state.pt=pick.selectedIndex;
  $('#curve').innerHTML=chart(['CO₂','N₂'],[r.q_co2,r.q_n2].map(a=>p.map((t,i)=>[t,a[i]])),p[j],'mol/kg');
  $('#q').innerHTML=`<table><tr><th>${tr('Gas','气体')}</th><th>q · mol/kg</th><th>Qst · kJ/mol</th></tr>${['co2','n2'].map((g,i)=>`<tr><td>${i?'N₂':'CO₂'}</td><td>${fmt(r['q_'+g][j],4)}</td><td>${fmt(r['qst_'+g][j])}</td></tr>`).join('')}</table>`+note('q(0) = 0 · dq/dP > 0 · SHA-256 '+r.sha256.slice(0,12)+'…')
 };pick.onchange();
}
function render(){seq++;tabs.forEach((b,i)=>b.setAttribute('aria-pressed',active===i));if(d)[heat,prices,evidence,sandbox][active]()}
tabs.forEach((b,i)=>b.onclick=()=>{active=i;render()});
document.querySelectorAll('[data-cn]').forEach(el=>el.dataset.en=el.textContent);
$('#lang').onclick=()=>{cn=!cn;document.documentElement.lang=cn?'zh-CN':'en';document.querySelectorAll('[data-cn]').forEach(el=>el.textContent=cn?el.dataset.cn:el.dataset.en);render()};
function offline(){
 const s=document.createElement('script');s.src='data/offline.js';s.onload=()=>{d=window.portalData;render()};s.onerror=()=>panel.textContent='Dataset unavailable. Open the complete docs directory.';document.head.append(s)
}
if(location.protocol==='file:')offline();else fetch('data/portal_data.json').then(r=>r.json()).then(v=>{d=v;render()}).catch(offline);
