'use strict';
const $ = id => document.getElementById(id);
const base = '../../paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/';
const labels = ['','炸弹','迫击炮','燃烧弹'];
const storeKey = 'uxo-4425-pair-review-v1';
let marks = {};
try { marks = JSON.parse(localStorage.getItem(storeKey) || '{}'); } catch {}
let items = [], pos = 0;
function predictions(row, arm) { return row.pred?.['seed-'+$('seed').value+'-'+arm+'-flip']; }
function overlap(b, g) {
  const [x,y,w,h] = b, [X,Y,W,H] = g;
  const inter = Math.max(0,Math.min(x+w,X+W)-Math.max(x,X))*Math.max(0,Math.min(y+h,Y+H)-Math.max(y,Y));
  return inter/(w*h+W*H-inter);
}
function hit(row,arm) {
  const first = predictions(row,arm)?.[0];
  return first && first[0]===row.cat && overlap(first.slice(2),row.views.sonar.box)>=0.75;
}
function outcome(row) {
  if (!row.dev || !row.pred) return '';
  return hit(row,'a') ? (hit(row,'c')?'both':'a') : (hit(row,'c')?'c':'neither');
}
function inScope(r) {
  switch ($('scope').value) {
    case 'devval': return r.dev && r.role==='val';
    case 'dev': return r.dev;
    case 'all': return true;
    default: return r.role===$('scope').value;
  }
}
function refresh(resetRecording=false,keep='') {
  const scopeRows=pairs.filter(inScope);
  if(resetRecording) {
    $('rec').replaceChildren(new Option('全部录音',''));
    [...new Set(scopeRows.map(r=>r.rec))].sort().forEach(rec=>$('rec').add(new Option(rec,rec)));
  }
  const f=$('filter').value,q=$('q').value.toLowerCase().trim();
  items=scopeRows.filter(r=>(!$('rec').value || r.rec===$('rec').value) &&
    r.id.toLowerCase().includes(q) && (!f || (f==='marked'?Object.hasOwn(marks,r.id):r.flags.includes(f)||outcome(r)===f)));
  pos=Math.max(0,items.findIndex(r=>r.id===keep)); render();
}
function rect(b,color,dash=false) {
  const [x,y,w,h]=b;
  return '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" stroke="'+color+'" '+(dash?'stroke-dasharray="5 3"':'')+'/>';
}
function panel(row,arm) {
  const side=arm==='cam'?'camera':'sonar',v=row.views[side];
  const [w,h]=v.size;
  const list=arm==='cam'?undefined:predictions(row,arm);
  const visible=$('more').checked ? (list||[]) : (list||[]).slice(0,1);
  let shapes=$('gt').checked?rect(v.box,'#66ef8c',true):'';
  for(const b of visible.slice().reverse()) shapes+=rect(b.slice(2),arm==='a'?'#ff9f37':'#4fc7ff');
  const svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+w+' '+h+'"><image width="'+w+'" height="'+h+'" href="'+base+v.path+'"/>'+shapes+'</svg>';
  $(arm).innerHTML=svg;
  if(arm==='cam') {
    $('camtext').textContent='标注来源 '+v.lineage+' · '+w+' × '+h;
  } else {
    const b=list?.[0];
    const desc=list===undefined?'此页未接入该帧的预测':!b?'已评分，存档中无检测框':
      '首框 '+labels[b[0]]+' · 分数 '+b[1].toFixed(3)+' · IoU '+overlap(b.slice(2),v.box).toFixed(3)+' · 共 '+list.length+' 框';
    $(arm+'text').textContent=desc+' ｜ 声呐标注 '+v.lineage;
  }
}
function render(){
  const r=items[pos];
  $('count').textContent='/ '+items.length+' 对';
  $('jump').value=r?pos+1:''; $('jump').max=items.length;
  $('prev').disabled=pos===0; $('next').disabled=!r || pos+1>=items.length;
  $('mark').disabled=!r; $('notes').disabled=!r;
  $('feedback').textContent='';
  if(!r){
    $('id').textContent='当前条件无匹配样本'; $('meta').textContent='';
    for(const el of ['cam','a','c','camtext','atext','ctext','big']) $(el).replaceChildren();
    $('notes').value=''; return;
  }
  $('id').textContent=r.id+'　·　'+r.role.toUpperCase()+'　·　'+labels[r.cat];
  $('meta').textContent='ARIS 帧 '+r.frame+'　场景 '+r.scene+'　来源 '+r.source+
    (r.flags.length?'　'+r.flags.map(f=>f==='sonar-edge'?'声呐框贴边':'相机框贴边').join('、'):'')+
    (!r.dev?'　仅供手动查阅，本次未重读像素':'');
  ['cam','a','c'].forEach(arm=>panel(r,arm));
  $('notes').value=marks[r.id]??''; $('mark').textContent=Object.hasOwn(marks,r.id)?'取消标记':'标记此对';
}
function persist(){
  try { localStorage.setItem(storeKey,JSON.stringify(marks)); }
  catch { $('feedback').textContent='本机存储不可用，请导出标记留存。'; }
}
$('scope').onchange=()=>refresh(true);
['rec','filter','seed'].forEach(k=>$(k).onchange=()=>refresh(false,items[pos]?.id));
$('q').oninput=()=>refresh(); $('gt').onchange=render; $('more').onchange=render;
$('prev').onclick=()=>{if(pos>0){pos--;render();}};
$('next').onclick=()=>{if(pos+1<items.length){pos++;render();}};
$('jump').onchange=()=>{if(items.length){pos=Math.min(items.length,Math.max(1,parseInt($('jump').value)||1))-1;render();}};
$('notes').oninput=()=>{if(items[pos] && Object.hasOwn(marks,items[pos].id)){marks[items[pos].id]=$('notes').value;persist();}};
$('mark').onclick=()=>{const r=items[pos];if(!r)return;if(Object.hasOwn(marks,r.id))delete marks[r.id];else marks[r.id]=$('notes').value;
  if($('filter').value==='marked')refresh();else render();persist();};
$('save').onclick=()=>{const blob=new Blob([JSON.stringify(marks,null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='uxo-4425-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);};
for(const arm of ['cam','a','c']) $(arm).onclick=()=>{if(items.length){$('big').innerHTML=$(arm).innerHTML;$('zoom').showModal();}};
$('close').onclick=()=>$('zoom').close();
document.addEventListener('keydown',e=>{if($('zoom').open || ['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
  if(e.key==='ArrowRight')$('next').click();if(e.key==='ArrowLeft')$('prev').click();});
refresh(true);

