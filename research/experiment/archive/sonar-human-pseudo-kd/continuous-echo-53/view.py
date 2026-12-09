import json
import os
from release import DATA,OUT,read

def main():
    rows=read(OUT/'changes.json')
    images={i['sample']:i for i in read(OUT/'old-53.coco.json')['images']}
    for r in rows:
        i=images[r['sample']]
        r.update(src=os.path.relpath(DATA/i['file_name'],OUT).replace(os.sep,'/'),w=i['width'],h=i['height'])
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>53 张声呐图 · 修订框复核</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#203731;font:16px/1.55 "Microsoft YaHei",sans-serif}main{max-width:940px;margin:auto;padding:18px}h1{font-size:24px}nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}button,select{font:inherit}section{display:flex;gap:8px}figure{flex:1;margin:0;background:#151c19;color:#fff;text-align:center}figcaption{padding:5px}canvas{max-width:100%;vertical-align:middle}small{color:#526359}a{color:#16634c}</style>
<main><h1>连续可见主体回波 · 逐帧复核</h1>
<nav><select id="filter" aria-label="筛选"><option value="all">全部 53 张</option><option value="change">只看有修改的框</option><option value="keep">只看保留旧框</option></select><button id="prev">上一张</button><select id="sample" aria-label="选择帧"></select><button id="next">下一张</button><b id="counter"></b></nav>
<label><input type="checkbox" id="full">显示完整声呐图</label>
<section><figure><figcaption>无框原图</figcaption><canvas id="raw"></canvas></figure><figure><figcaption>旧框 · 黄</figcaption><canvas id="old"></canvas></figure><figure><figcaption>修订版 · 绿</figcaption><canvas id="revised"></canvas></figure></section>
<p id="decision"></p><p id="reason"></p><small id="coords"></small><p><a href="README.md">A/C 评分与数据下载</a></p></main>
<script>
const data=__ROWS__,E=k=>document.getElementById(k);let items=[],idx=0,img=null,seq=0;
function render(){const r=items[idx],a=r.old_xywh,b=r.final_xywh;const ymin=Math.min(a[1],b[1]),ymax=Math.max(a[1]+a[3],b[1]+b[3]);const pad=Math.max(15,(ymax-ymin)*.3);
const y=E('full').checked?0:Math.max(0,Math.floor(ymin-pad)),Y=E('full').checked?r.h:Math.min(r.h,Math.ceil(ymax+pad));
for(const [id,box,color] of [['raw',null,null],['old',a,'#ffdb55'],['revised',b,'#79ff9d']]){const c=E(id),s=Math.min(2.1,450/(Y-y));c.width=Math.round(r.w*s);c.height=Math.round((Y-y)*s);if(!img)continue;
const ctx=c.getContext('2d');ctx.drawImage(img,0,y,r.w,Y-y,0,0,c.width,c.height);
if(box){ctx.strokeStyle=color;ctx.lineWidth=1.5;ctx.strokeRect(box[0]*s,(box[1]-y)*s,box[2]*s,box[3]*s)}}
E('decision').textContent=(r.changed_edges.length?'修订边界：'+r.changed_edges.join('、'):'保留旧框')+'。边界判读信心：'+r.confidence+'。';E('reason').textContent=r.reason;
E('coords').textContent='原图像素 [左, 上, 宽, 高]　旧框 ['+a.join(', ')+']　修订版 ['+b.join(', ')+']';}
function show(){const r=items[idx];const ver=++seq;img=null;E('sample').value=r.sample;E('prev').disabled=idx===0;E('next').disabled=idx===items.length-1;E('counter').textContent=(idx+1)+' / '+items.length;render();const m=new Image();m.onload=()=>{if(ver===seq){img=m;render()}};m.onerror=()=>{if(ver===seq)E('reason').append(' 源图无法读取。')};m.src=r.src;history.replaceState(null,'','#'+r.sample)}
function filter(id){const f=E('filter').value;items=data.filter(r=>f==='all'||(f==='change')===Boolean(r.changed_edges.length));E('sample').replaceChildren(...items.map(r=>new Option(r.sample,r.sample)));idx=Math.max(0,items.findIndex(r=>r.sample===id));show()}
E('sample').onchange=()=>{idx=E('sample').selectedIndex;show()};E('prev').onclick=()=>{idx--;show()};E('next').onclick=()=>{idx++;show()};E('filter').onchange=()=>filter(E('sample').value);E('full').onchange=render;filter(location.hash.slice(1));
</script></html>'''
    (OUT/'index.html').write_text(page.replace('__ROWS__',json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')

if __name__=='__main__':main()
