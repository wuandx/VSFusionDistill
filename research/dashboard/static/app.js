"use strict";
const $=id=>document.getElementById(id);
const SONAR_2655_RUNS=["sonar_2655_t","sonar_2655_c","sonar_2655_a","sonar_2655_b"];
const AUX_KD_RUNS=[8,9,10].flatMap(seed=>[0,1,2,3,4].map(arm=>`aux_kd_a${arm}_s${seed}`));
const LINKED_RUNS=["regime_fusion_camera",...AUX_KD_RUNS,"comparisons","legacy-results","sonar_a_core210","sonar_a_core420","sonar_core420_merged","sonar_core420",...SONAR_2655_RUNS,"cmold_topk_b","cmold_topk_a","recording_half_a","recording_half_b","recording_resume_a","recording_resume_b","recording_a","recording_b","recording_teacher","camera_teacher","sonar_student","camera_s","camera_l","kd_clear","kd_blur"];
const C2KD_RUNS=["uxo_c2kd_teacher",...[11,23,37].flatMap(seed=>["a0","m1","m3"].map(arm=>`uxo_c2kd_${arm}-s${seed}`))];
const RGB_RUNS=["rgbs50_teacher","rgbs50_teacher-m","rgbs50_teacher-l","rgbs50_m4-m-s11","rgbs50_m4-l-s11",...[11,23,37].flatMap(seed=>["a0","m1","m3","m4"].map(arm=>`rgbs50_${arm}-s${seed}`))];
const fusionPilot=id=>/^regime_fusion_(?:(?:b0|orig|zs)_s[0-2]|b8_(?:b0|orig|zs)_s[0-7])$/.test(id);
const canLink=id=>id==="regime_fusion_sweep"||fusionPilot(id)||/^wave[\da-z]*_[\w-]+$/.test(id)||RGB_RUNS.includes(id)||LINKED_RUNS.includes(id)||C2KD_RUNS.includes(id)||/^(?:history|legacy):[\w:./-]+$/.test(id);
function route(){
    const path=location.hash.slice(1);
    if(/^comparisons(?:$|[/?])/.test(path))return ["comparisons","monitor"];
    const [,key,panel]=path.match(/^(.*?)(?:\/(validation|recipe|logs|structure))?$/);
    try{return [decodeURIComponent(key),panel||"monitor"];}catch{return ["","monitor"];}
}
const [linkedRun,linkedPanel]=route();
const S={overview:null,detail:null,id:canLink(linkedRun)?linkedRun:null,panel:linkedPanel,paused:false,busy:false,seq:0,epoch:"latest",logScale:false,follow:true,configOpen:false,range:"recent",query:"",error:null,lastSync:null};
let showAllHistory=false;
const STATUS={training:"训练中",queued:"排队中",blocked:"已阻塞",starting:"正在初始化",preflight:"GPU 预检",connecting:"连接中",completed:"已完成",stopped:"已停止",failed:"运行失败",offline:"连接中断",stale:"日志暂未更新",attention:"数值异常",archived:"旧运行 · 状态未核实",unknown:"状态未知"};
const CLASS={"100lbs_aircraft_bomb":"炸弹 · bomb","mortar_shell":"迫击炮弹 · mortar","incindiary_grenade":"燃烧弹 · grenade"};
const e=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=(v,d=0)=>typeof v==="number"&&Number.isFinite(v)?v.toLocaleString("en-US",{maximumFractionDigits:d,minimumFractionDigits:d}):"—";
const pct=v=>typeof v==="number"&&v>=0?`${num(v*100,2)}%`:"—";
const time=v=>v?new Date(v*1000).toLocaleTimeString("zh-CN",{hour12:false}):"—";
function duration(v){if(v==null||!Number.isFinite(v))return "—";if(v<60)return `${Math.floor(v)} 秒`;if(v<3600)return `${Math.floor(v/60)} 分`;return `${Math.floor(v/3600)} 小时 ${Math.floor(v%3600/60)} 分`;}
function age(v){return v==null?"无记录":`${duration(v)}前`;}
function freshState(r){if(!r)return "connecting";if(r.scope==="current"&&r.observed_at&&(Date.now()/1000-r.observed_at>75)&&["training","starting","stale","attention"].includes(r.state))return "offline";return r.state||"unknown";}
function badge(r){const state=freshState(r);const label=r.camera_teacher_baseline?"可用基线":STATUS[state]||state;return `<span class="badge ${e(state)}"><i class="status-dot"></i>${e(label)}</span>`;}
function friendly(r){if(r.scope==="current")return r.title;const name=r.title||"";if(name==="weak_coverage_sonar_s_student")return "单声呐 S · 上一版 (4,138 train)";if(name.includes("weak_coverage_camera"))return "相机 M · 本地迁出尝试";if(name.includes("camera_recording_m"))return "相机 M · 早期划分";if(name.includes("camera_recording_baseline"))return "相机 S · 早期划分";if(name.includes("scene_camera_m_pilot"))return "相机 M · pilot";if(name.includes("scene_camera_m"))return `相机 M · 场景划分${name.includes("after_pilot")?" · 复核后":" · 原尝试"}`;if(name.includes("scene_sonar_s"))return `声呐 S · 场景划分${name.includes("after_pilot")?" · 复核后":" · 原尝试"}`;return name;}
async function get(url){const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),10000);try{const response=await fetch(url,{cache:"no-store",signal:controller.signal});const value=await response.json();if(!response.ok)throw new Error(value.error||`HTTP ${response.status}`);return value;}finally{clearTimeout(timer);}}
function syncLabel(){const paused=S.error?"更新失败 · ":S.paused?"已暂停 · ":"";$("sync-status").textContent=S.lastSync?`${paused}更新于 ${time(S.lastSync)}`:S.error?"连接失败":`${paused}连接中`;$("sync-status").className=S.error?"error":S.paused?"paused":S.lastSync?"ok":"";
    $("pause").querySelector("path").setAttribute("d",S.paused?"M7 4l12 8-12 8Z":"M8 5v14m8-14v14");
    $("pause").querySelector("span").textContent=S.paused?"继续刷新":"暂停刷新";$("pause").title=S.paused?"继续自动刷新":"暂停自动刷新";$("network-error").hidden=!S.error;$("network-error").textContent=S.error?`暂时无法更新，保留上次读取内容。${S.error}`:"";}
function dateKey(value){if(value==null)return "时间未记录";const parts=new Intl.DateTimeFormat("en-CA",{timeZone:"Asia/Shanghai",year:"numeric",month:"2-digit",day:"2-digit"}).formatToParts(new Date(value*1000));const part=key=>parts.find(p=>p.type===key).value;return `${part("year")}-${part("month")}-${part("day")}`;}
function clock(value){return value==null?"未记录":new Date(value*1000).toLocaleTimeString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false,hour:"2-digit",minute:"2-digit",second:"2-digit"});}
function runStamp(r){const t=r.timing||{};return t.started_at==null?"开始时间未记录":`${dateKey(t.started_at)} ${clock(t.started_at)}`;}
function recordLabel(r){return r.history_number!=null?`记录 #${r.history_number}`:"历史记录";}
function displayedRuns(overview){
    const registered=overview.current||[];
    const active=registered.filter(r=>!["completed","stopped","failed","archived"].includes(freshState(r)));
    const finished=registered.filter(r=>!active.includes(r)).map(r=>({...r,scope:"history"}));
    const archived=[...finished,...(overview.history||[])].sort((a,b)=>
        (b.timing?.started_at??0)-(a.timing?.started_at??0)||a.title.localeCompare(b.title,"zh-CN"));
    return {active,archived};
}
const icon=name=>`<svg aria-hidden="true"><use href="#${name}"/></svg>`;
const waiting=r=>["queued","blocked"].includes(r.state);
function splitQueue(active){
    return {live:active.filter(r=>!waiting(r)),queued:active.filter(r=>r.state==="queued"),blocked:active.filter(r=>r.state==="blocked")};
}
function defaultRun(){
    const {active,archived}=displayedRuns(S.overview);
    return (active.find(r=>freshState(r)==="training")||active.find(r=>!waiting(r))||active[0]||archived[0])?.id;
}
function renderNav(){
    const comparing=S.id==="comparisons",legacy=S.id==="legacy-results";
    for(const button of document.querySelectorAll(".primary button")){
        const selected=S.panel==="structure"?button.id==="model-nav":button.dataset.id===(comparing||legacy?S.id:"");
        if(selected)button.setAttribute("aria-current","page");
        else button.removeAttribute("aria-current");
    }
    if(!S.overview)return;
    const {active,archived}=displayedRuns(S.overview),query=S.query.toLowerCase().trim();
    const matches=r=>[r.title,r.id,STATUS[freshState(r)],r.experiment_name,friendly(r),r.configuration?.model,r.host,runStamp(r),recordLabel(r)].join(" ").toLowerCase().includes(query);
    const row=r=>{
        const state=freshState(r),name=friendly(r);
        const meta=r.id==="regime_fusion_sweep"
            ?[["starting","training"].includes(state)?"验证中":STATUS[state],r.configuration?.validation_cadence]
            :r.scope==="history"?[r.history_number!=null?recordLabel(r):clock(r.timing?.started_at),STATUS[state]||state]:[STATUS[state]||state,r.configuration?.model];
        return `<button class="nav-run ${state}" data-id="${e(r.id)}" title="${e(name)} · ${e(runStamp(r))}" ${r.id===S.id?'aria-current="true"':""}><i class="status-dot"></i><span><strong>${e(name)}</strong><small>${e(meta.filter(Boolean).join(" · "))}</small></span></button>`;
    };
    const {live,queued,blocked}=splitQueue(active.filter(matches));
    const expanded=new Set([...$("current-nav").querySelectorAll("details[open]")].map(n=>n.id));
    const group=(id,label,runs)=>runs.length?`<details id="${id}" ${query||expanded.has(id)?"open":""}><summary>${label}<span>${runs.length}</span></summary>${runs.map(row).join("")}</details>`:"";
    $("run-count").textContent=active.length+archived.length;
    const fusion=[...queued,...blocked].filter(r=>fusionPilot(r.id));
    const fusionLabel=fusion.some(r=>r.state==="queued")?"5090 融合队列":"融合待启动";
    const fusionGroup=fusion.length?'<details id="fusion-planned" '+(query||expanded.has("fusion-planned")||S.id?.startsWith("regime_fusion_")?"open":"")+'><summary>'+fusionLabel+'<span>'+fusion.length+'</span></summary>'+fusion.map(row).join("")+'</details>':"";
    updateMarkup($("current-nav"),live.map(row).join("")+fusionGroup+group("pending","排队中",queued.filter(r=>!fusionPilot(r.id)))+group("blocked","已阻塞",blocked.filter(r=>!fusionPilot(r.id))));
    let day=null;
    const matching=archived.filter(matches);
    $("history-count").textContent=matching.length;
    const visible=query||showAllHistory?matching:matching.filter((r,i)=>i<16||r.id===S.id);
    updateMarkup($("history-nav"),visible.map(r=>{
        const stamp=dateKey(r.timing?.started_at),label=day!==stamp?`<div class="history-date">${e(stamp)}</div>`:"";
        day=stamp;return label+row(r);
    }).join("")||'<p class="nav-empty">无匹配记录</p>');
    $("history-toggle").hidden=Boolean(query)||matching.length<=16;
    $("history-toggle").textContent=showAllHistory?"仅显示最近记录":`查看全部 ${matching.length} 条`;
    if(query)document.querySelector(".history").open=true;
}
function updateMarkup(node,markup){
    if(node._markup===markup)return;
    node.innerHTML=markup;
    node._markup=markup;
}

// Decorative contours are independent of the measured progress.
const contours=`<svg class="contours" viewBox="0 0 680 210" preserveAspectRatio="none" aria-hidden="true">
    ${Array.from({length:34},(_,i)=>`<path d="M-10 ${134+i*2.7} C 160 ${25+i*5} 235 ${265-i*1.5} 385 ${123+i*2.45} S 540 ${113-i*4.5} 700 ${52+i*3.3}"/>`).join("")}
    </svg>`;
function overviewCard(r){
    if(!r)return '<div class="detail-section empty-panel">暂时没有训练记录</div>';
    const p=r.progress||{},cfg=r.configuration||{},gpu=r.gpu;
    const state=freshState(r),running=state==="training",validating=running&&p.phase==="validating";
    const validationCount=p.val_levels??p.val_frames;
    const percent=validating&&p.val_total?100*validationCount/p.val_total:p.percent;
    const value=Number.isFinite(percent)?Math.max(0,Math.min(100,percent)):null;
    const gauge=`<div class="gauge"><svg viewBox="0 0 140 140" aria-hidden="true"><circle cx="70" cy="70" r="65" stroke-dasharray="1 4.1"/><circle cx="70" cy="70" r="56" /><circle cx="70" cy="70" r="56" pathLength="100" stroke-dasharray="${value||0} 100"/></svg><strong>${value==null?"—":num(value,1)+"<small>%</small>"}</strong><span>${validating?"验证进度":"训练进度"}</span></div>`;
    const recovery={monitor:"自动恢复已启用",backoff:"等待断点恢复",starting:"正在恢复",low_memory:"等待内存释放",memory_hold:"内存紧张，暂缓训练",retry_limit:"多次恢复失败，请检查",needs_review:"错误需检查",paused:"自动恢复已暂停",unknown:"服务状态待确认",unconfirmed:"守护程序状态待确认",launch_error:"恢复启动失败"}[r.recovery_mode];
    const device=running&&gpu?`<span>整卡负载 <b>${num(gpu.util)}%</b></span><span>显存 <b>${num(gpu.used_mib/1024,1)} GB</b></span>`:"";
    return `<article class="hero">${contours}<div class="hero-main"><div class="hero-copy">
        <div class="hero-meta">${validating?'<span class="badge training">验证中</span>':badge(r)} ${e(cfg.model)} <span>${time(r.observed_at)} 采集</span></div>
        <h2>${e(friendly(r)).replace(/ · seed (\d+)$/,' <span>· seed&nbsp;$1</span>')}</h2>
        <div class="step">${waiting(r)?e(r.error||"等待训练"):validating?`${p.val_levels!=null?"已完成验证档":"验证帧"} <b>${num(validationCount)} / ${num(p.val_total)}</b>`:`轮次 <b>${num(p.epoch)} / ${num(p.epochs)}</b>　步数 <b>${num(p.current)} / ${num(p.total)}</b>`}</div>
        </div>${gauge}</div>
        <div class="hardware"><span>${icon("chip")} ${e(r.host)}</span>${device}${recovery?`<span>${e(recovery)}</span>`:""}${running&&Number.isFinite(p.eta_seconds)?`<span>预计剩余 ${duration(p.eta_seconds)}</span>`:""}</div>
    </article>`;
}
let queueFilter="queued";
function queuePanel(active){
    const groups=splitQueue(active);
    const names={queued:"排队",blocked:"阻塞",live:"其他状态"};
    if(groups.live.every(r=>freshState(r)==="training"))names.live="运行中";
    const keys=Object.keys(names).filter(k=>groups[k].length);
    if(!keys.includes(queueFilter))queueFilter=keys[0];
    const filters=keys.map(k=>`<button data-queue="${k}" aria-pressed="${queueFilter===k}">${names[k]} ${groups[k].length}</button>`).join("");
    const rows=(groups[queueFilter]||[]).map((r,i)=>{
        const name=r.title.replace(/^UXO C²KD · /,"").replace(/ · seed \d+$/,"");
        const seed=r.configuration?.seed;
        return `<button data-id="${e(r.id)}" title="${e(r.title)}" ${S.id===r.id?'aria-current="true"':""}><span>${String(i+1).padStart(2,"0")}</span><strong>${e(name)}</strong><small>${seed==null?e(STATUS[freshState(r)]):"seed "+num(seed)}</small>${icon("next")}</button>`;
    }).join("");
    return `<div class="queue-head"><h2>${icon("list")}任务队列</h2><div>${filters}</div></div><div class="queue-list">${rows||'<p class="empty-panel">暂无待执行任务</p>'}</div>`;
}
function renderCards(){
    if(!S.overview||["comparisons","legacy-results"].includes(S.id))return;
    const {active}=displayedRuns(S.overview);
    const selected=[...(S.overview.current||[]),...(S.overview.history||[])].find(r=>r.id===S.id);
    const home=!location.hash;
    $("monitor-intro").querySelector("h1").textContent=home?"训练看板":"训练详情";
    $("compare-link").href=relatedLink(S.id);
    $("structure-shortcut").href="#"+encodeURIComponent(S.id)+"/structure";
    if(S.panel==="structure"){
        $("monitor-intro").querySelector("h1").textContent="模型结构";
        return;
    }
    const cards=$("current-cards");
    if(!$("focus-card"))cards.innerHTML='<div id="focus-card"></div><section class="queue detail-section" aria-label="任务队列"></section>';
    updateMarkup($("focus-card"),overviewCard(S.detail?.id===S.id?S.detail:selected));
    updateMarkup(cards.querySelector(".queue"),queuePanel(active));
    renderCmold2077Overview(S.overview.cmold_2077_progress);
    renderCombinationOverview(S.overview.sonar_2655_combinations);
    renderAuxKDOverview(S.overview.aux_kd);
    $("other-batches").hidden=!$("other-batches").querySelector("section:not([hidden])");
}

const regimeRegister=JSON.parse($("regime-register")?.textContent||'{"history":[]}');
function regimeQueueTable(q){
    const stamp=dateKey(q.observed_at)+" "+clock(q.observed_at);
    const summary=q.groups.filter(g=>g.state==="blocked").length;
    const rows=[8,9,10].map(seed=>`<tr><td>seed ${seed}</td>${["A0","A1","A2","A3","A4"].map(arm=>{
        const g=q.groups.find(r=>r.seed===seed&&r.arm===arm);
        const label=`${e(STATUS[g?.state]||"未知")}${g?.updates!=null?` · ${num(g.epoch)}轮 / ${num(g.updates)}步`:""}`;
        return `<td>${g?.id&&canLink(g.id)?`<a href="#${encodeURIComponent(g.id)}">${label}</a>`:label}</td>`;
    }).join("")}</tr>`);
    return `<p>${q.state==="failed"?"队列失败 · ":q.state==="stopped"?"已停止 · ":""}已完成 ${num(q.completed)} / ${num(q.total)} · 阻塞 ${summary} 组 · ${q.connected&&Date.now()/1000-q.observed_at<75?"实时采集":"状态快照"} ${e(stamp)}（北京时间）</p>`+
        historicalTable(["种子","A0","A1","A2","A3","A4"],rows);
}
function regimeSections(overview){
    const q=overview.aux_kd?.groups?.length?overview.aux_kd:regimeRegister.queue;
    const blocks=q?[["声呐分档 · A0–A4 队列",regimeQueueTable(q)]]:[];
    for(const [stage,title] of [["kd-stage2","第二阶段 · 确定性复跑"],["kd","第一阶段 · 含零权重对照"],["shift","初始基线 · 含步数匹配"]]){
        const records=regimeRegister.history.filter(r=>r.stage===stage);
        if(!records.length)continue;
        const rows=records.map(r=>`<tr><td>${e(r.name)}</td><td>${num(r.seed)}</td><td>${num(r.epochs)}</td><td>${num(r.steps)} / ${num(r.budget)}</td><td>${r.done?"已完成":"待核对"}</td><td>${pct(r.metrics?.mAP)}</td><td>${pct(r.metrics?.AP50)}</td><td><code>${e(r.sha)}</code></td></tr>`);
        blocks.push([`声呐分档 · ${title}（${rows.length}）`,`<p>Train1445 / Val1531 · uxo-sonar-regime-${stage} · 根据各组 status.json 登记末轮指标，跨批次不合并；历史曲线未全部接入。</p>`+historicalTable(["实验","seed","轮次","更新步数 / 预算","末态","mAP","AP50","权重 SHA256 前缀"],rows)]);
    }
    if(regimeRegister.local_training)blocks.push(["声呐分档 · 本地 WSL 启动快照",`<p>启动时记录 · ${dateKey(regimeRegister.local_training.observed_at)} ${clock(regimeRegister.local_training.observed_at)} · ${e(regimeRegister.local_training.gpu)} · ${e(regimeRegister.local_training.reason)}</p>`]);
    return blocks;
}
function renderAuxKDOverview(queue){
    const panel=$("aux-kd-overview");
    if(!queue?.groups?.length&&regimeRegister.queue){
        panel.hidden=false;
        panel.innerHTML=`<div class="section-top"><h2>声呐分档 · A0–A4 队列</h2><button class="outline-button" data-id="comparisons/aux">查看队列记录</button></div>`+regimeQueueTable(regimeRegister.queue);
        return;
    }
    panel.hidden=!queue?.groups?.length;if(panel.hidden)return;
    const fresh=queue.connected&&Date.now()/1000-queue.observed_at<75;
    const active=queue.current;
    const alive=queue.queue_process_alive&&active?.process_alive;
    const label=!fresh?"连接中断 · 上次快照":queue.state==="completed"?"全部完成":queue.state==="failed"?"队列失败":queue.state==="stopped"?"已停止":alive?"训练进程已核实":queue.state==="running"?"队列初始化 / 验证中":"训练已中断";
    const stateName=state=>STATUS[state]||state;
    const cells=seed=>["A0","A1","A2","A3","A4"].map(arm=>{
        const r=queue.groups.find(g=>g.seed===seed&&g.arm===arm);
        return `<td><button class="outline-button" data-id="${e(r?.id)}">${e(stateName(r?.state||"queued"))}${r?.epoch!=null?` · ${num(r.epoch)}/50轮`:""}</button>${r?.final?`<small> mAP ${pct(r.final.mAP)}</small>`:""}</td>`;
    }).join("");
    panel.innerHTML=`<div class="section-top"><h2>声呐分档 · 辅助头蒸馏 A0–A4</h2><span>${e(label)}</span></div>
      <p>已完成 ${num(queue.completed)} / ${num(queue.total)} 次 · 本机 WSL · ${e(queue.gpu?.name||"设备未记录")} · 采集 ${clock(queue.observed_at)}（北京时间）</p>
      ${active?`<p><strong>${alive&&fresh?"当前":"上次记录"} ${e(active.arm)} · seed ${num(active.seed)}</strong> · 第 ${num(active.epoch)}/50 轮 · ${num(active.updates)}/9,050 步</p>`:""}
      ${active?.validation?.phase==="validating"?`<p>Val1531 验证 ${num(active.validation.done)} / ${num(active.validation.total)}；等待评分验收。</p>`:""}
      <div class="table-wrap"><table><thead><tr><th>种子</th><th>A0 纯声呐</th><th>A1 标签辅助</th><th>A2 主分支KD</th><th>A3 辅助头KD</th><th>A4 同类错配</th></tr></thead><tbody>${[8,9,10].map(seed=>`<tr><td>seed ${seed}</td>${cells(seed)}</tr>`).join("")}</tbody></table></div>
      <p class="result-note">主比较 A3−A1 · Val1531 mAP@[.5:.95]。仅末轮评分，未完成时不填分数；状态同时核对真实进程。配对为发布唯一同类框代理，A4未匹配相机质量。</p>`;
}

function renderCmold2077Overview(progress){
    const panel=$("cmold-2077-overview");
    panel.hidden=!progress;
    if(!progress)return;
    const ageSeconds=(Date.now()-Date.parse(progress.observed))/1000;
    const status=progress.pairs===5?"已验收":ageSeconds>180?"快照待更新":progress.running?"运行中":"等待后续训练";
    const active=progress.active.map(run=>`${e(run.arm.toUpperCase())} · 第 ${num(run.epochs)}/200 轮 · ${num(run.updates)} 步`).join(" / ");
    const observed=Date.parse(progress.observed)/1000;
    panel.innerHTML=`<div class="section-top"><h2>CMOLD Train2077 · 本机原生矩形</h2><button type="button" class="outline-button" data-id="comparisons/train2077">查看实验对比</button></div>
    <p>${e(progress.gpu)} · ${status} · 已验收 ${progress.pairs}/5 对 · ${dateKey(observed)} ${clock(observed)}（北京时间）</p>${active?`<p>${active}</p>`:""}`;
}

const COMBINATION_NAMES={
    a:"A · 纯声呐",b:"B · 普通声呐 KD",c:"C · CMOLD",
    "a-flip":"A＋镜像","b-flip":"B＋镜像","c-flip":"C＋镜像",
    "c-views":"C＋相机多视图","c-views-flip":"C＋相机多视图＋镜像",
    f:"F · 融合教师 KD","f-views":"F＋相机多视图","f-flip":"F＋镜像","f-views-flip":"F＋相机多视图＋镜像"
};
const COMBINATION_STATUS={...STATUS,ready:"预检通过",preparing:"正在初始化",failed_preflight:"预检失败",
    failed_train:"训练失败",fusion_teacher_failed:"等待教师",unverified:"核验中",completed_with_failures:"有失败记录"};

function combinationProgress(group){
    const label=COMBINATION_STATUS[group.state]||STATUS.unknown;
    return group.state==="training"&&group.epoch!=null?`${label} · 第 ${num(group.epoch)}/50 轮 · ${num(group.updates)} 步`:label;
}

function combinationFreshness(queue){
    if(!queue.connected||Date.now()/1000-queue.observed_at>150)return "连接暂不可用 · 上次快照";
    return `采集于 ${clock(queue.observed_at)}（北京时间）`;
}

function renderCombinationOverview(queue){
    const panel=$("sonar-combination-overview");
    panel.hidden=!queue?.seeds?.["0"];
    if(panel.hidden)return;
    const active=Object.entries(queue.seeds).flatMap(([seed,groups])=>groups
        .filter(group=>["training","preflight","preparing"].includes(group.state)).map(group=>[seed,group]));
    const running=active.map(([seed,group])=>`${COMBINATION_NAMES[group.name]} · seed ${seed} · ${combinationProgress(group)}`);
    panel.innerHTML=`<div class="section-top"><h2>Train2655 组合队列</h2><button type="button" class="outline-button" data-id="comparisons/train2655">查看 Val885 对比</button></div>
        <p class="result-note">seed 0 新组合已完成 ${num(queue.seed0_completed)} / ${num(queue.seed0_total)} · ${e(combinationFreshness(queue))}</p>
        ${running.length?`<ul class="combination-running">${running.map(item=>`<li>${e(item)}</li>`).join("")}</ul>`:""}`;
}

function sonar2655Combinations(overview){
    const queue=overview.sonar_2655_combinations;
    if(!queue?.seeds?.["0"])return "";
    const diff=value=>value.toLocaleString("en-US",{signDisplay:"exceptZero",minimumFractionDigits:2,maximumFractionDigits:2,style:"decimal"});
    const table=(seed,groups)=>{
        const row=group=>{
            const scores=group.final;
            const latest=group.latest;
            const baseline=group.sonar_mirror?"a-flip":"a";
            const delta=group.deltas[baseline];
            const change=delta?`${diff(100*delta.mAP)} / ${diff(100*delta.AP75)}`:group.name===baseline?"基线":"—";
            const progress=combinationProgress(group);
            return `<tr><th scope="row">${e(COMBINATION_NAMES[group.name])}</th><td>${e(progress)}</td>`+
                ["mAP","AP50","AP75"].map(k=>`<td>${pct(scores?.[k])}</td>`).join("")+
                `<td>${latest&&!scores?`第 ${num(latest.epoch)} 轮 ${pct(latest.scores.mAP)}`:"—"}</td>`+
                `<td>${e(change)}</td></tr>`;
        };
        return `<h4>Seed ${e(seed)}</h4><div class="table-wrap"><table><thead><tr><th scope="col">组别</th><th scope="col">状态</th>
            <th scope="col">末轮 mAP</th><th scope="col">末轮 AP50</th><th scope="col">末轮 AP75</th><th scope="col">训练中最新 mAP</th><th scope="col">相对同块基线 ΔmAP / ΔAP75（百分点）</th>
            </tr></thead><tbody>${groups.map(row).join("")}</tbody></table></div>`;
    };
    const block=(mirror,title,baseline)=>{
        const groupsBySeed=Object.entries(queue.seeds).map(([seed,groups])=>[seed,groups.filter(group=>group.sonar_mirror===mirror)]);
        const tables=groupsBySeed.filter(([,groups])=>groups.length).map(([seed,groups])=>table(seed,groups)).join("");
        return tables?`<section class="combination-block" aria-label="${e(title)}"><h3>${e(title)}</h3>`+
            `<p class="result-note">同 seed 基线为 ${e(baseline)}。</p>${tables}</section>`:"";
    };
    const teacher=queue.fusion_teacher;
    const scores=teacher?.scores;
    const scoreNote=scores?.paired?`同一声呐候选上的 mAP：无相机 ${pct(scores.acoustic_candidates?.mAP)}、真配 ${pct(scores.paired.mAP)}、置换 ${pct(scores.permuted?.mAP)}。`:"";
    return `<p class="result-note">5090 · 原图 Val885 · 第 50 轮 actual raw · ${e(combinationFreshness(queue))}</p>`+
        block(true,"声呐镜像训练","A＋镜像")+block(false,"声呐原图训练","原 A")+
        `<p class="result-note">融合教师 · ${e(COMBINATION_STATUS[teacher?.state]||STATUS.unknown)}。${e(scoreNote)}</p>`;
}

function sonar2655PairedScores(overview){
    const results=overview.sonar_2655_combinations?.score_fusion;
    if(!results||!Object.keys(results).length)return "";
    const rows=Object.entries(results).map(([name,scores])=>`<tr><th scope="row">${e(COMBINATION_NAMES[name])}</th>`+
        ["original","paired","permuted"].map(key=>`<td>${pct(scores[key])}</td>`).join("")+"</tr>");
    return `<div class="table-wrap"><table><thead><tr><th scope="col">学生</th><th scope="col">纯声呐 mAP</th><th scope="col">真配相机 mAP</th><th scope="col">置换相机 mAP</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`+
        '<p class="result-note">同一批 Val885，使用已保存的原图检测结果。相机缺失时回退原声呐分数。</p>';
}
function heading(){
    const d=S.detail;if(!d){$("detail-heading").innerHTML="";return;}
    const t=d.timing||{},history=d.scope==="history";
    const startNote=t.start_source==="MMEngine session"?"运行目录时间":"训练开始";
    const dates=`${startNote} ${runStamp(d)}${t.ended_at!=null?` · 结束 ${dateKey(t.ended_at)} ${clock(t.ended_at)}`:history&&t.last_log_at!=null?` · 最后日志 ${dateKey(t.last_log_at)} ${clock(t.last_log_at)}`:""} · 北京时间`;
    const name=d.configuration?.legacy?`${d.run_path}/${d.timing?.session||""}`:history?d.id.replace("history:",""):(d.experiment_name||d.id);
    $("detail-heading").innerHTML=`<div class="metadata"><span>${history?e(recordLabel(d))+" · ":""}${e(name)}</span><span>${e(dates)}</span></div>`;
}
function stat(label,value,note=""){return `<div class="stat"><label>${e(label)}</label><strong>${value}</strong><small>${e(note)}</small></div>`;}
function empty(title,description){return `<div class="empty-panel"><div class="empty-symbol">◌</div><strong>${e(title)}</strong>${e(description)}</div>`;}
function stateNotice(d){const state=freshState(d);if(state==="archived")return `<div class="notice info">从旧训练产物导入的历史快照，${d.archive_imported_at?`导入于 ${dateKey(d.archive_imported_at)} ${clock(d.archive_imported_at)}。`:""}每个时间目录单列一次启动；最终完成状态尚未核实。旧评测在「验证结果」及「旧工具实验结果」中单列，raw/EMA 身份待核实。${d.mirrors?.length?`另有 ${d.mirrors.length} 份相同内容镜像，已合并。`:""}</div>`;if(state==="offline")return `<div class="notice">连接已中断，以下为 ${time(d.observed_at)} 的最后快照。恢复连接后自动更新。${d.error?`<br>${e(d.error)}`:""}</div>`;if(state==="stale")return '<div class="notice">训练日志暂未更新，可能正在验证、保存，或进程已停止。当前状态待确认，ETA 暂停显示。</div>';if(state==="failed")return `<div class="notice">此记录已失败。${e(d.error||"请查看运行日志。")}</div>`;if(state==="completed"&&d.progress?.current<d.progress?.total)return '<div class="notice info">该训练记录已完成。曲线按日志写入间隔保留最后采样点，累计更新显示最后一条日志的位置。</div>';if(state==="stopped")return '<div class="notice info">此尝试已停止，下面保留停止前的进度与记录。</div>';if(state==="attention")return '<div class="notice">最近一次记录出现非有限数值，请查看运行日志及训练状态。</div>';return "";}
function lossComponents(last){
    const keys=Object.keys(last||{});
    const det=suffix=>keys.find(key=>!key.startsWith("kd/")&&key.endsWith(suffix));
    return [["loss","总损失","#008e89"],[det("/loss_cls"),"分类","#5076d9"],
        [det("/loss_bbox"),"定位","#c99957"],[det("/loss_obj"),"目标性","#a59abf"],
        ["kd/loss_obj","KD 目标性","#ca5c47"],["kd/loss_cls","KD 分类","#367d87"],
        ["kd/loss_feat","KD 特征","#7b668f"],
        ["kd/loss_bbox","KD 定位","#7b668f"],["loss_det","检测损失","#5076d9"],["loss_aux","辅助分类","#c99957"]]
        .filter(([key])=>keys.includes(key));
}
function monitorPanel(d){const p=d.progress||{},l=d.last||{},latest=d.latest_val;const components=lossComponents(l);return `${stateNotice(d)}<div class="stat-grid">${stat("累计优化更新",num(p.current),`共 ${num(p.total)} 次 · ${num(p.percent,2)}%`)}${stat("训练速度",p.seconds_per_iter!=null?`${num(p.seconds_per_iter,3)}<span class="metric-label"> s/步</span>`:"—",`本轮 ${num(p.in_epoch)} / ${num(p.steps_per_epoch)} 步`)}${stat("最新训练 loss",num(l.loss,3),"训练损失，不代表检测精度")}${stat("最新 val mAP@[.5:.95]",latest?pct(latest.metrics?.pooled?.mAP):"—",latest?`epoch ${latest.epoch} · actual raw`:d.configuration?.legacy?"已有旧评测请查看验证结果":d.configuration?.validation_cadence||"每 10 epoch 验证一次")}</div><div class="section-top"><h3>训练损失</h3><div class="chart-controls"><select class="select-control" id="curve-range" aria-label="曲线显示范围"><option value="recent" ${S.range==="recent"?"selected":""}>最近 10 epoch</option><option value="all" ${S.range==="all"?"selected":""}>全部训练</option></select><label class="tiny-option"><input id="log-scale" type="checkbox" ${S.logScale?"checked":""}>对数纵轴</label></div></div><div class="legend">${components.map(([k,t,c])=>`<span style="--c:${c}">${t}</span>`).join("")}</div><div class="chart-wrap"><canvas class="chart" id="loss-chart" aria-label="训练损失曲线"></canvas><div id="chart-tip" class="chart-tip" hidden></div></div><div class="chart-foot"><span>横轴：累计优化更新 · 原始记录，无平滑</span><span>${num(d.record_count)} 条记录，展示 ${num(chartRows().length)} 个采样点</span></div><div class="small-charts"><div><div class="section-top"><h3>学习率</h3><p>当前 ${l.lr!=null?Number(l.lr).toExponential(2):"—"}</p></div><canvas class="chart" id="lr-chart" aria-label="学习率曲线"></canvas></div><div><div class="section-top"><h3>每步耗时</h3><p>单位：秒</p></div><canvas class="chart" id="speed-chart" aria-label="训练速度曲线"></canvas></div></div>`;}
function metricRow(label,m){return `<tr><td>${e(label)}</td>${["mAP","AP50","AP75","AR1"].map(k=>`<td>${pct(m?.[k])}</td>`).join("")}</tr>`;}
function metricTable(rows){return `<div class="table-wrap"><table><thead><tr><th>类别 / 范围</th><th>mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>AR1</th></tr></thead><tbody>${rows}</tbody></table></div>`;}
function validationScenes(metrics){
    const scenes=Object.entries(metrics.per_scene||{});
    if(!scenes.length)return "";
    const weakest=metrics.lowest_AP_scene;
    const label=key=>{
        const [cls,placement,motion]=key.split("|");
        const name=(CLASS[cls]||cls).split(" · ")[0];
        const trajectory={L_to_R:"左右扫拍",ellipse:"椭圆",flyby:"flyby"}[motion]||motion;
        return [name,placement==="floor"?"地面":"常规",trajectory].join(" · ");
    };
    return `<div class="table-title">逐场景验证结果</div>${weakest?`<p class="result-note">最低场景 AP · ${e(label(weakest))} · ${pct(metrics.lowest_AP)}</p>`:""}${metricTable(scenes.map(([scene,v])=>metricRow(`${label(scene)} · ${v.images} 图`,v.metrics)).join(""))}`;
}
function validationPanel(d){if(d.configuration?.legacy)return legacyValidationPanel(d);const results=d.results||[];if(!results.length)return stateNotice(d)+empty("还没有已落盘的验证结果",d.configuration?.validation_cadence||"每 10 epoch 评估一次 val；在首轮验证完成前，这里保持为空。")+'<p class="result-note">训练 loss 与 val mAP 分开展示。历史记录若没有已确认的 actual raw val 产物，也不会补写分数。</p>';let selected=S.epoch==="latest"?results.at(-1):results.find(r=>String(r.epoch)===S.epoch)||results.at(-1);const m=selected.metrics||{},pooled=m.pooled||{};return `${stateNotice(d)}<div class="section-top"><h3>val · actual raw ${selected.final?"· 最终评价":"· 训练中监测"}</h3><select class="select-control" id="val-epoch" aria-label="选择验证轮次"><option value="latest" ${S.epoch==="latest"?"selected":""}>最新一次 · epoch ${results.at(-1).epoch}</option>${results.map(r=>`<option value="${r.epoch}" ${String(r.epoch)===S.epoch?"selected":""}>epoch ${r.epoch}${r.final?" · 最终":""}</option>`).join("")}</select></div><div class="stat-grid">${stat("val mAP@[.5:.95]",pct(pooled.mAP),`epoch ${selected.epoch} · pooled COCOeval`)}${stat("AP50",pct(pooled.AP50),"IoU = 0.50")}${stat("AP75",pct(pooled.AP75),"IoU = 0.75")}${stat("AR1",pct(pooled.AR1),"每张图最多 1 个检测框")}</div><div class="table-title">逐类验证结果</div>${metricTable(metricRow("全部类别 · pooled",pooled)+Object.entries(m.per_class||{}).map(([k,v])=>metricRow(CLASS[k]||k,v)).join(""))}${validationScenes(m)}${m.per_recording?`<div class="table-title">逐录音验证结果</div>${metricTable(Object.entries(m.per_recording).map(([k,v])=>metricRow(`${k} · ${v.images} 图`,v.metrics)).join(""))}`:""}<p class="result-note">逐录音结果不能简单平均成 pooled mAP。当前分数来自 val，最终权重按本运行的预设轮次选取。此表展示 actual raw val。</p><div class="path-line">来源：${e(selected.path)}</div>`;}
function definitions(rows){return `<dl class="definition">${rows.map(([k,v])=>`<div><dt>${e(k)}</dt><dd>${e(v??"未记录")}</dd></div>`).join("")}</dl>`;}
function legacyRecipe(d){const c=d.configuration||{};return `${stateNotice(d)}<section class="recipe-box"><h3>旧运行的实际配置</h3>${definitions([["原始实验名",d.experiment_name],["来源主机",d.host],["模型",c.model],["epochs / batch / seed",`${num(c.epochs)} / ${num(c.batch)} / ${num(c.seed)}`],["开始时间",runStamp(d)],["数据与评价协议","沿用该次历史配置，不套用本轮划分与 epoch 200 规则"]])}</section><div class="path-line">run：${e(d.run_path)}${(d.mirrors||[]).map(v=>`<br>镜像：${e(v)}`).join("")}</div><details class="raw-detail" id="config-detail" ${S.configOpen?"open":""}><summary>查看旧运行的完整配置</summary><pre>${e(d.config_text||"未找到配置")}</pre></details>`;}
function augmentationLabel(value){if(value==null)return "未记录";if(!value)return "无";if(typeof value==="string")return value;if(!Array.isArray(value.scale_range))return "有";return `等比缩放 ${value.scale_range.join("–")} 倍 / 平移 ±${value.translate_fraction*100}% / 尝试概率 ${value.probability*100}%`;}
function recipePanel(d){if(d.configuration?.legacy)return legacyRecipe(d);const c=d.configuration||{},o=c.optimizer||{},p=d.progress||{};return `<div class="recipe-grid"><section class="recipe-box"><h3>数据划分</h3>${definitions([["train / val",`${num(c.train_images)} / ${num(c.val_images)} 张`],["train / val 录音数",c.train_recordings!=null?`${c.train_recordings} / ${c.val_recordings}`:null],["train / val 来源组",c.train_groups!=null?`${c.train_groups} / ${c.val_groups}`:null],["当前输入",c.modality==="sonar"?"声呐图 + 声呐框":"相机图 + 相机框"],["标注语义",c.annotation_note||(d.scope==="history"?"见该版本标注说明":c.modality==="sonar"?"已审核可见回波框":"原始 SD 框 / 助手补充标注")],["test", "本看板不执行 test 评价"]])}</section><section class="recipe-box"><h3>模型与训练预算</h3>${definitions([["模型",c.model],["角色",c.modality==="sonar"?(c.distillation?"sonar-only 蒸馏学生":"sonar-only 学生基线"):"camera-only teacher"],["初始化",c.initialization_label||(c.resumed_updates?`第 10 轮检查点 · ${num(c.resumed_updates)} 步`:c.fresh_coco?"fresh COCO backbone / neck":"见原始配置")],["蒸馏",c.distillation?"有":"无"],["epochs / batch / seed",`${num(c.epochs)} / ${num(c.batch)} / ${num(c.seed)}`],["总优化更新",num(p.total)],["数据增广",augmentationLabel(c.augmentation)]])}</section><section class="recipe-box"><h3>优化与输入处理</h3>${definitions([["优化器",o.type],["初始学习率",o.lr],["momentum / weight decay",`${o.momentum??"—"} / ${o.weight_decay??"—"}`],["梯度裁剪",c.clip_grad?.max_norm!=null?`max_norm ${c.clip_grad.max_norm}`:null],["输入", c.input_summary||"见实际 pipeline"],["精度",c.wrapper==="AmpOptimWrapper"?"AMP":"FP32"],["日程",(c.schedule||[]).map(x=>`${x.type.replace(/LR$/,"")} ${x.begin}–${x.end} ep`).join(" · ")||null]])}</section><section class="recipe-box"><h3>评价规则</h3>${definitions([["验证时间",c.validation_cadence||(d.scope==="current"?"每 10 epoch · val · actual raw":"仅展示已确认的 actual raw val 产物")],["主权重",c.checkpoint_selection||(c.epochs!=null?`固定 epoch ${c.epochs} actual raw`:"未记录")],["EMA","单独导出，不替代主权重"],["score / NMS",`${c.test_cfg?.score_thr??"—"} / ${c.test_cfg?.nms?.iou_threshold??"—"}`],["每图最大检测框",c.test_cfg?.max_per_img],["最终 checkpoint",d.artifacts?.final_checkpoint?"已存在":"尚未生成"],["raw / EMA 导出",`${d.artifacts?.raw_export?"已有":"未生成"} / ${d.artifacts?.ema_export?"已有":"未生成"}`]])}</section></div>${c.development_history?'<p class="protocol-note">本轮划分依据旧 val/test 诊断调整，属于开发协议。覆盖更多已知条件不等于获得独立泛化证据；声呐可见回波框与补充相机标注均保留助手审核血缘。</p>':""}<details class="raw-detail" id="config-detail" ${S.configOpen?"open":""}><summary>查看实际配置与数据指纹</summary><div class="path-line">数据 SHA256：${e(c.dataset_sha256||"未记录")}<br>初始化 SHA256：${e(c.initialization_sha256||"未记录")}<br>run：${e(d.run_path)}</div><pre>${e(d.config_text||"此记录没有可读取的 resolved config。")}</pre></details>`;}
function logsPanel(d){return `${stateNotice(d)}<div class="section-top"><h3>最近 ${d.logs?.length||0} 行日志</h3><label class="tiny-option"><input id="follow-log" type="checkbox" ${S.follow?"checked":""}>跟随底部</label></div><pre class="logs" id="log-output">${e((d.logs||[]).join("\n")||"暂无日志")}</pre><div class="path-line">${e(d.log_path)}<br>数据采集 ${time(d.observed_at)} · 日志${age(d.log_age)}</div>`;}
function finalVal50(run){
    const latest=run?.latest_val;
    return latest?.final&&latest.epoch===50?latest.metrics?.pooled:null;
}
function sonarBaselineComparison(run){
    const baseline=run?.sonar_baseline;
    const latest=run?.experiment_name==="sonar_s_baseline_4787"&&finalVal50(run)?run.latest_val.metrics:null;
    const fields=["mAP","AP50","AP75","AR1"];
    const cmold=[.7345,.4729,.7741,.661,.943,.764,.718];
    const cmhd=[.874,.565,.870,.770,null,null,.799];
    const localScores=metrics=>[
        ...Object.keys(CLASS).map(key=>metrics?.per_class?.[key]?.mAP),
        ...fields.map(key=>metrics?.pooled?.[key])
    ];
    const cells=scores=>scores.map(value=>`<td>${pct(value)}</td>`).join("");
    return `<p class="result-note">本项目使用 4,787 张声呐图训练，固定第 50 轮 actual raw。表内均为纯声呐、无蒸馏结果。</p>
    <div class="table-wrap"><table><thead><tr><th>模型与评价集</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>mAR@1</th></tr></thead><tbody>
    <tr><td>本项目 YOLOX-S · Val445</td>${cells(localScores(baseline?.val445||latest))}</tr>
    ${baseline?`<tr><td>本项目 YOLOX-S · Test608</td>${cells(localScores(baseline.test608))}</tr>`:""}
    <tr><td><a href="https://doi.org/10.1109/ACCESS.2026.3666096">CMOLD · 论文测试集（表 4–5）</a></td>${cells(cmold)}</tr>
    <tr><td><a href="https://www.mdpi.com/1424-8220/26/14/4340#sensors-26-04340-t006">CMHD YOLOX-S-Ghost · UXO† 测试集（表 6）</a></td>${cells(cmhd)}</tr></tbody></table></div>
    <p class="result-note">论文值采用各自的测试划分与标注。${baseline?"Test608 限常规左右扫拍，部分录音与 Train 共 GoPro 母片。":""}</p>`;
}
function cameraScaleComparison(overview){
    const current=overview.current||[];
    const fields=["mAP","AP50","AP75","AR100"];
    const models=[
        {name:"YOLOX-S",id:"camera_s",reference:"40.5%"},
        {name:"YOLOX-M",id:"camera_teacher",reference:"46.9%"},
        {name:"YOLOX-L",id:"camera_l",reference:"49.7%"}
    ];
    const rows=models.map(model=>{
        const run=current.find(r=>r.id===model.id);
        const scores=model.id==="camera_teacher"?overview.camera_scale_m_val445:finalVal50(run);
        const cells=scores?fields.map(key=>`<td>${pct(scores[key])}</td>`).join(""):`<td>${e(STATUS[run?.state]||"待测")}</td><td>—</td><td>—</td><td>—</td>`;
        return `<tr><td>${model.name}</td>${cells}<td>${model.reference}</td></tr>`;
    }).join("");
    return `<div class="table-wrap"><table><thead><tr><th>模型</th><th>Val445 mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>mAR@100</th><th>作者 COCO test mAP</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="result-note">本项目统一比较 Val445 的第 50 轮 actual raw。M 使用存档预测复算。S/L 与 M 的 COCO 初始化权重来源不同。 <a href="https://github.com/Megvii-BaseDetection/YOLOX#standard-models">YOLOX 作者的 COCO 参考指标</a></p>`;
}
function cameraTeacherComparison(baseline){
    if(!baseline)return empty("等待读取相机基线","数据加载后显示 Val445、Test608 和 CMOLD。");
    const {val445,test608,epoch}=baseline;
    // CMOLD Table 3 camera row and Table 4 teacher columns.
    const localScores=metrics=>[
        ...Object.keys(CLASS).flatMap(key=>[metrics.per_class[key]?.mAP,metrics.per_class[key]?.AR100]),
        metrics.pooled.mAP,metrics.pooled.AR100
    ];
    const cmold=[.9756,.9837,.9186,.9382,.9749,.9817,.958,.969];
    const cells=scores=>scores.map(value=>`<td>${pct(value)}</td>`).join("");
    return `<p class="result-note">本项目使用 4,787 张训练图，固定第 ${num(epoch)} 轮 actual raw。AP 与 AR 在 IoU 0.50–0.95 上平均。</p>
    <div class="table-wrap"><table><thead><tr><th>评价集</th><th>炸弹 AP</th><th>AR</th><th>迫击炮 AP</th><th>AR</th><th>燃烧弹 AP</th><th>AR</th><th>mAP</th><th>mAR</th></tr></thead><tbody>
    <tr><td>本项目 · Val445</td>${cells(localScores(val445))}</tr>
    <tr><td>本项目 · Test608</td>${cells(localScores(test608))}</tr>
    <tr><td><a href="https://doi.org/10.1109/ACCESS.2026.3666096">CMOLD 相机教师（表 3–4）</a></td>${cells(cmold)}</tr>
    </tbody></table></div>
    <p class="result-note">AP50 / AP75 分别为 Val445 ${pct(val445.pooled.AP50)} / ${pct(val445.pooled.AP75)}，Test608 ${pct(test608.pooled.AP50)} / ${pct(test608.pooled.AP75)}，CMOLD 99.70% / 99.70%。</p>
    <p class="result-note">本项目 AR 与 mAR 取 maxDets=100。CMOLD 的 mAR 取表 3 的 AR@100，表 4 的逐类 AR 未注明 maxDets。CMOLD 未披露相机教师评价集的构成。Test608 含炸弹 120 张、迫击炮 146 张、燃烧弹 342 张。炸弹录音此前用于 Val，炸弹和燃烧弹测试录音均与部分 Train 共用 GoPro 母片。</p>`;
}
function recordingFinal(run){
    const latest=run?.latest_val;
    return latest?.final&&latest.epoch===50?latest.metrics:null;
}
function recordingResumeComparison(overview){
    const {recording_resume_a:a,recording_resume_b:b}=overview.resume_val||{};
    if(!overview.current.some(run=>run.id==="recording_resume_a"))return "";
    const fields=["mAP","AP50","AP75"];
    const rows=[10,20,30,40,50].map(epoch=>{
        const scores=fields.map(key=>{
            const left=a?.[epoch]?.[key],right=b?.[epoch]?.[key];
            const delta=Number.isFinite(left)&&Number.isFinite(right)?((right-left)*100):null;
            return `<td>${pct(left)}</td><td>${pct(right)}</td><td>${delta==null?"—":`${delta>=0?"+":""}${delta.toFixed(2)} pp`}</td>`;
        });
        return `<tr><td>${epoch}${epoch===50?"（末轮）":""}</td>${scores.join("")}</tr>`;
    });
    return `<p class="result-note">A 纯声呐，B 加清晰相机 Top-1 KD。两组在同一张 RTX 5090 D v2 上从第 10 轮续训。Val1045 采用纯声呐输入和 actual raw 权重。</p>
    <div class="table-wrap"><table><thead><tr><th>轮次</th>${fields.map(key=>`<th>${key} A</th><th>${key} B</th><th>${key} B−A</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function recordingHalfComparison(overview){
    if(!overview.current.some(run=>run.id==="recording_half_a"))return "";
    const {recording_half_a:a,recording_half_b:b}=overview.half_val||{};
    const {recording_resume_a:fullA,recording_resume_b:fullB}=overview.resume_val||{};
    const delta=(left,right)=>{
        if(!Number.isFinite(left)||!Number.isFinite(right))return "—";
        const value=(right-left)*100;
        return `${value>=0?"+":""}${value.toFixed(2)} pp`;
    };
    const rows=[20,40,60,80,100].map(epoch=>{
        const x=a?.[epoch]?.mAP,y=b?.[epoch]?.mAP;
        const u=fullA?.[epoch/2]?.mAP,v=fullB?.[epoch/2]?.mAP;
        const values=[num(epoch*242),pct(u),pct(x),pct(v),pct(y),delta(u,v),delta(x,y)];
        return `<tr>${values.map(value=>`<td>${value}</td>`).join("")}</tr>`;
    });
    return `<p class="result-note">同 5090、同 Val1045。半量组在原 34 条录音内均匀抽帧。两种数据量按相同更新步数比较 pooled mAP。</p>
    <div class="table-wrap"><table><thead><tr><th>更新步数</th><th>全量 A</th><th>半量 A</th><th>全量 B</th><th>半量 B</th><th>全量 B−A</th><th>半量 B−A</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function recordingRepartitionComparison(overview){
    const current=overview.current||[];
    const a=current.find(run=>run.id==="recording_a"),b=current.find(run=>run.id==="recording_b"),teacher=current.find(run=>run.id==="recording_teacher");
    const fields=["mAP","AP50","AP75"];
    const scoreCells=metrics=>Object.keys(CLASS).map(key=>`<td>${pct(metrics?.per_class?.[key]?.mAP)}</td>`).join("")+fields.map(key=>`<td>${pct(metrics?.pooled?.[key])}</td>`).join("");
    const statusLabel=run=>{if(!run)return "未接入";if(run.id==="recording_b"&&run.state==="offline")return "等待教师完成后启动";const state=STATUS[run.state]||run.state||"未知";const progress=run.progress?.percent;return run.state==="training"&&progress!=null?`${state} · ${num(progress,1)}%`:state;};
    const row=(name,run,host)=>`<tr><td>${name}</td><td>${host}</td>${scoreCells(recordingFinal(run))}<td>${statusLabel(run)}</td></tr>`;
    const difference=(x,y)=>{if(typeof x!=="number"||typeof y!=="number")return "—";const value=(x-y)*100;return `${value>=0?"+":""}${value.toFixed(2)} pp`;};
    const ma=recordingFinal(a),mb=recordingFinal(b);
    const delta=ma&&mb?`<tr><td>A → B 差值</td><td>GPU 不同</td>${Object.keys(CLASS).map(key=>`<td>${difference(mb.per_class?.[key]?.mAP,ma.per_class?.[key]?.mAP)}</td>`).join("")}${fields.map(key=>`<td>${difference(mb.pooled?.[key],ma.pooled?.[key])}</td>`).join("")}<td>不是纯 KD 因果估计</td></tr>`:"";
    return `<p class="result-note">冻结新划分：Train 3,872 / Val 1,045 / Test 973 对，按整条声呐录音与场次内时间块分组。A 为纯声呐 YOLOX-S，B 为同一学生加清晰相机 YOLOX-M 的固定 Top-1 objectness/分类蒸馏；均固定第 50 轮 actual raw。A 在 RTX 5060 Ti、B 与教师在本机外 RTX 5090 D v2 上训练，因此 B−A 同时包含设备和 KD 差异，不能当作纯 KD 效应。Test 973 只作同场次开发对照，A/B 都完成并冻结权重后才读取。</p>
    <div class="table-wrap"><table><thead><tr><th>运行</th><th>设备</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>Val1045 mAP</th><th>AP50</th><th>AP75</th><th>状态</th></tr></thead><tbody>
    ${row("A · 纯声呐，无 KD",a,"RTX 5060 Ti")}
    ${row("B · 相机 M Top-1 KD",b,"RTX 5090 D v2")}
    ${delta}
    ${row("相机 M 教师 · 仅相机",teacher,"RTX 5090 D v2")}
    </tbody></table></div>
    <p class="result-note">教师行是相机模态读数，与纯声呐 A/B 不同输入，不能横向当作同一任务的第三名参赛者。Val1045 分数是 pooled COCOeval；逐录音结果需单独报告，不能把逐录音均值与 pooled 混称。新增 50 对为助手目视标注，尚无专家复核。</p>`;
}
function recordingTestComparison(overview){
    const results=overview.repartition_results||{},a=results.a?.test,b=results.b?.test;
    if(!a?.pooled||!b?.pooled)return "";
    const fields=["mAP","AP50","AP75"];
    const scoreCells=metrics=>Object.keys(CLASS).map(key=>`<td>${pct(metrics?.per_class?.[key]?.mAP)}</td>`).join("")+fields.map(key=>`<td>${pct(metrics?.pooled?.[key])}</td>`).join("");
    const difference=(x,y)=>{if(typeof x!=="number"||typeof y!=="number")return "—";const value=(x-y)*100;return `${value>=0?"+":""}${value.toFixed(2)} pp`;};
    const row=(name,metrics,host)=>`<tr><td>${name}</td><td>${host}</td>${scoreCells(metrics)}</tr>`;
    const delta=`<tr><td>A → B 差值</td><td>GPU 不同</td>${Object.keys(CLASS).map(key=>`<td>${difference(b.per_class?.[key]?.mAP,a.per_class?.[key]?.mAP)}</td>`).join("")}${fields.map(key=>`<td>${difference(b.pooled?.[key],a.pooled?.[key])}</td>`).join("")}</tr>`;
    return `<p class="result-note">这是 A/B 权重与评价协议冻结后才读取的 Test973 独立复算结果。Test 仅作同场次开发对照：整条声呐录音与场次内时间块不跨集合，但完整 GoPro 母片仍跨集合。A 在 RTX 5060 Ti、B 在 RTX 5090 D v2 上训练，B−A 不是纯 KD 因果估计。</p>
    <div class="table-wrap"><table><thead><tr><th>运行</th><th>设备</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>Test973 mAP</th><th>AP50</th><th>AP75</th></tr></thead><tbody>
    ${row("A · 纯声呐，无 KD",a,"RTX 5060 Ti")}
    ${row("B · 相机 M Top-1 KD",b,"RTX 5090 D v2")}
    ${delta}
    </tbody></table></div>
    <p class="result-note">Test 逐录音结果仍需按录音单独报告；不能把逐录音均值与 pooled COCOeval 混称。</p>`;
}
function recentTable(block){
    const cells=row=>row.map((value,i)=>`<td>${e(typeof value==="number"?(/mAP|\bAP\d|\bAR@/.test(block.columns[i])?pct(value):num(value)):(value??"—"))}</td>`).join("");
    return `<div class="table-wrap"><table><thead><tr>${block.columns.map(name=>`<th scope="col">${e(name)}</th>`).join("")}</tr></thead><tbody>${block.rows.map(row=>`<tr>${cells(row)}</tr>`).join("")}</tbody></table></div><p class="result-note">${e(block.note)}</p>`;
}
function researchTable(block){
    const settings=block.settings;
    return recentTable(block)+(settings?`<div class="comparison-settings"><h3>实验设置与主要差异</h3>${recentTable(settings)}</div>`:"");
}
function teacherScaleTable(c){
    if(!c?.scales)return "";
    const cell=v=>`<a class="cell-link ${v.score==null?e(v.state):"score"}" href="#${v.id}${v.score==null?"":"/validation"}">${v.score==null?e(STATUS[v.state]||"等待验证"):pct(v.score)}</a>`;
    const diff=(a,b)=>a==null||b==null?"—":((a>=b?"+":"")+((a-b)*100).toFixed(2)+" pp");
    const rows=c.scales.map(({size,teacher,student})=>`<tr><th scope="row">YOLOX-${size}</th><td>${cell(teacher)}</td><td>${cell(student)}</td><td>${diff(student.score,c.rows[0].scores[0])}</td><td>${size==="S"?"基准":diff(student.score,c.scales[0].student.score)}</td></tr>`);
    return '<h3>光学教师规模对照 · seed 11</h3><p>学生固定 YOLOX-S，差值仅比较声呐 Val6518。新增任务单独统计。</p>'+historicalTable(["教师规模","光学 Val4082","M4 声呐 Val6518","相对 A0","相对 M4-S"],rows);
}
function c2kdComparison(comparison,rgb=false){
    const arms=rgb?["a0","m1","m3","m4"]:["a0","m1","m3"],count=arms.length*3;
    if(!comparison)return "";
    const pp=value=>Number.isFinite(value)?`${value>=0?"+":""}${(value*100).toFixed(2)} pp`:"—";
    const rows=comparison.rows.map(({seed,scores,states,delta})=>{
        const cells=arms.map((arm,index)=>{
            const id=`${rgb?"rgbs50":"uxo_c2kd"}_${arm}-s${seed}`;
            const score=scores[index], label=score==null?(STATUS[states[index]]||"等待验证"):pct(score);
            return `<td><a class="cell-link ${score==null?e(states[index]):"score"}" href="#${id}${score==null?"":"/validation"}">${e(label)}</a></td>`;
        }).join("");
        return `<tr><th scope="row">${seed}</th>${cells}<td>${pp(delta)}</td></tr>`;
    });
    const outcome=comparison.mean_delta==null?"等待三对末轮结果":
        `三种子平均差 ${pp(comparison.mean_delta)} · ${comparison.positive}/3 为正 · ${comparison.confirmed_gate?"达到确认门槛":"未达到确认门槛"}`;
    return `<p>${rgb?"声呐 Train19021 / Val6518 · 第 20 轮":"声呐 Train1445 / Val1531 · 第 50 轮"} actual raw pooled mAP@[.5:.95]</p>
        <div class="pair-summary"><div><strong>已完成 ${num(comparison.completed)} / ${count}</strong><div class="segments">${Array.from({length:count},(_,i)=>i<comparison.completed?"<b></b>":"<i></i>").join("")}</div></div><div><strong>${e(outcome)}</strong><p>确认门槛为平均差 ≥ +1.0 pp，且至少 2/3 种子为正。</p></div></div>`+
        historicalTable(["seed","A0 纯声呐","M1 固定教师","M3 双向 + 筛选 + NT",...(rgb?["M4 双代理头","M4 − A0"]:["M3 − A0"])],rows)+
        `<p class="result-note"><a href="#${rgb?"rgbs50":"uxo_c2kd"}_teacher">光学教师 · ${rgb?"Train12330 / Val4082":"Train 内 3 条录音留组"}</a> · ${e(STATUS[comparison.teacher]||"等待训练")}${comparison.teacher_map==null?"":` · mAP ${pct(comparison.teacher_map)}`}</p>`;
}
function cmoldComparison(overview){
    if(!overview.current.some(run=>run.id==="cmold_topk_b"))return "";
    const a=overview.cmold_val?.cmold_topk_a||{},b=overview.cmold_val?.cmold_topk_b||{};
    const rows=[10,20,30,40,50].map(epoch=>{
        const left=a[epoch]?.mAP,right=b[epoch]?.mAP;
        return ["第 "+epoch+" 轮",pct(left),pct(right),
            Number.isFinite(left)&&Number.isFinite(right)?`${((right-left)*100>=0?"+":"")}${((right-left)*100).toFixed(2)} pp`:"—"];
    });
    return recentTable({columns:["检查点","A 纯声呐 mAP","B CMOLD mAP","B − A"],rows,
        note:"Train4787 / Val445，RTX 5060 Ti。两组固定轮次的 actual raw 指标会随产物更新，第 50 轮差值为主结果。"});
}
const groups=["全部","C²KD","声呐分档","训练与标注","Train2655","录音划分","基线与其他"];
function category(title){
    if(title.includes("C²KD"))return groups[1];
    if(/声呐分档|本地 WSL/.test(title))return groups[2];
    if(/2655/.test(title))return groups[4];
    if(/1045|Test973|新划分/.test(title))return groups[5];
    if(/Train20|Train38|开发帧|polar2|标注|Train2315/.test(title))return groups[3];
    return groups[6];
}
const titlesByKey={
    rgbs50:"RGBS50 · A0 / M1 / M3 / M4",
    c2kd:"UXO C²KD · A0 / M1 / M3",aux:"声呐分档 · A0–A4 队列",
    train2077:"Train2077 · 本机原生矩形五种子 · Val725",
    train2655:"Train2655 组合队列 · Val885",cmold:"CMOLD 多候选 · 同卡 Val445",
    half:"Train1936 与 Train3872 · Val1045",resume:"同 5090 A/B 续训 · Val1045",
    split:"新划分 · 跨设备 A/B（Val1045）",teacher:"相机 YOLOX-M 基线与论文",
    sonar:"第 1 组 · 纯声呐基线与论文",camera:"第 2 组 · 纯相机模型规模对比"
};
const keyByTitle=new Map(Object.entries(titlesByKey).map(([k,t])=>[t,k]));
function relatedLink(id=""){
    const key=RGB_RUNS.includes(id)?"rgbs50":C2KD_RUNS.includes(id)?"c2kd":AUX_KD_RUNS.includes(id)?"aux":SONAR_2655_RUNS.includes(id)?"train2655":
        id.startsWith("recording_half")?"half":id.startsWith("recording_resume")?"resume":
        ["recording_a","recording_b"].includes(id)?"split":id.startsWith("cmold_topk")?"cmold":
        ({camera_teacher:"teacher",sonar_student:"sonar",camera_s:"camera",camera_l:"camera"})[id];
    return key?"#comparisons/"+key:"#comparisons";
}
function comparisonRoute(){
    const [path,params]=location.hash.slice(1).split("?");
    let key;
    try{key=decodeURIComponent(path.slice("comparisons/".length));}catch{key="";}
    const query=new URLSearchParams(params);
    return {key,q:query.get("q")||"",group:groups[Number(query.get("g"))]||groups[0]};
}
function comparisonURL(key,group,q){
    const params=new URLSearchParams();
    if(group!==groups[0])params.set("g",groups.indexOf(group));
    if(q)params.set("q",q);
    return "#comparisons"+(key?"/"+encodeURIComponent(key):"")+(params.size?"?"+params:"");
}
function showComparisons(sections){
    const {key,group,q}=comparisonRoute(),input=$("compare-search"),index=$("comparison-index");
    if(input.value!==q)input.value=q;
    const words=q.toLowerCase().trim().split(/\s+/);
    const matches=sections.map(([title,table])=>({
        title,table,group:category(title),key:keyByTitle.get(title)||title
    })).filter(item=>{
        const data=(item.title+" "+item.group+" "+item.table.replace(/<[^>]*>/g," ")).normalize("NFKC").toLowerCase();
        return words.every(word=>data.includes(word.normalize("NFKC")));
    });
    const filtered=matches.filter(item=>group===groups[0]||item.group===group);
    const chosen=key?filtered.find(item=>item.key===key):filtered[0];
    updateMarkup($("categories"),groups.map(g=>{
        const count=g===groups[0]?matches.length:matches.filter(item=>item.group===g).length;
        return `<button data-group="${g}" aria-pressed="${group===g}">${g} <span>${count}</span></button>`;
    }).join(""));
    updateMarkup(index,filtered.map(item=>`<option value="${e(item.key)}">${e(item.title)}</option>`).join("")||"<option>无匹配记录</option>");
    index.disabled=!chosen;
    index.value=chosen?.key||"";
    $("directory").hidden=!chosen;
    const target=$("comparison-content");
    if(!chosen){
        updateMarkup(target,`<div class="detail-section empty-panel">未找到匹配的实验　<a href="#comparisons">查看全部</a></div>`);
        return;
    }
    const pos=filtered.indexOf(chosen);
    const adjacent=(step,label)=>filtered[pos+step]?`<a href="${e(comparisonURL(filtered[pos+step].key,group,q))}" aria-label="${label}">${step===1?"›":"‹"}</a>`:`<span>${step===1?"›":"‹"}</span>`;
    const old=target.querySelector("section");
    const preserve=old?.dataset.key===chosen.key;
    const offsets=preserve?[...old.querySelectorAll(".table-wrap")].map(n=>n.scrollLeft):[];
    const markup=`<section class="detail-section comparison-section" data-key="${e(chosen.key)}">
        <div class="comparison-head"><h2>${e(chosen.title)}</h2><div class="pager">${adjacent(-1,"上一项")}${pos+1} / ${filtered.length}${adjacent(1,"下一项")}</div></div>
        ${ModelMap.shortcuts(chosen.key)}${chosen.table}</section>`;
    if(target._markup!==markup){
        updateMarkup(target,markup);
        target.querySelectorAll(".table-wrap").forEach((n,i)=>{n.scrollLeft=offsets[i]||0;});
    }
    $("directory").querySelector("span").textContent=filtered.length+" 项";
    updateMarkup($("catalog"),filtered.map((item,i)=>`<a href="${e(comparisonURL(item.key,group,q))}" ${chosen===item?'aria-current="true"':""}><small>${String(i+1).padStart(2,"0")}</small><span>${e(item.title)}</span>${icon("next")}</a>`).join(""));
}


function sonar2655Comparison(overview){
    const results=overview.sonar_2655_test||{};
    if(!Object.keys(results).length)return "";
    const fields=["mAP","AP50","AP75","AR1","AR10","AR100"];
    const rows=Object.entries({t:"T · 纯声呐教师 M",a:"A · 纯声呐学生 S",b:"B · 普通声呐 KD",c:"C · 相机到声呐 CMOLD"});
    const score=group=>results[group]?.pooled?.mAP;
    const differences=[["b","a"],["c","a"],["c","b"]].filter(([x,y])=>score(x)!=null&&score(y)!=null)
        .map(([x,y])=>`${x.toUpperCase()}−${y.toUpperCase()} ${(100*(score(x)-score(y))).toFixed(2)} pp`);
    return `<p class="result-note">四组固定原声呐 Test885、第 50 轮 actual raw 和 RTX 5090 D v2。学生主对照为 B−A、C−A、C−B。</p>
    <div class="table-wrap"><table><thead><tr><th>组别</th><th>mAP</th><th>AP50</th><th>AP75</th><th>AR@1</th><th>AR@10</th><th>AR@100</th></tr></thead><tbody>
    ${rows.map(([group,name])=>`<tr><td>${e(name)}</td>${fields.map(key=>`<td>${pct(results[group]?.pooled?.[key])}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div>${differences.length?`<p class="result-note">${e(differences.join(" · "))}</p>`:""}`;
}
function renderComparisons(){
    const target=$("comparison-content"),overview=S.overview;
    const loading=$("comparison-loading");
    if(!overview){
        if(!loading)target.innerHTML=`<div id="comparison-loading">${empty("正在读取对比数据","等待看板连接。")}</div>`;
        return;
    }
    loading?.remove();
    const find=id=>overview.current.find(run=>run.id===id);
    const sections=[
        [titlesByKey.rgbs50,c2kdComparison(overview.rgb_comparison,true)+teacherScaleTable(overview.rgb_comparison)],
        ["UXO C²KD · A0 / M1 / M3",c2kdComparison(overview.c2kd_comparison)],
        ...regimeSections(overview),
        ...(overview.research_comparisons||[]).map(block=>[block.title,researchTable(block)]),
        ["Train2655 组合队列 · Val885",sonar2655Combinations(overview)],
        ["Train2655 双端推理分数融合 · Val885",sonar2655PairedScores(overview)],
        ["Train2655 第一轮 · 冻结声呐 Test885",sonar2655Comparison(overview)],
        ["CMOLD 多候选 · 同卡 Val445",cmoldComparison(overview)],
        ...(overview.recent_comparisons||[]).map(block=>[block.title,recentTable(block)]),
        ["Train1936 与 Train3872 · Val1045",recordingHalfComparison(overview)],
        ["同 5090 A/B 续训 · Val1045",recordingResumeComparison(overview)],
        ["新划分 · 跨设备 A/B（Val1045）",recordingRepartitionComparison(overview)],
        ["新划分 · 冻结后 Test973",recordingTestComparison(overview)],
        ["相机 YOLOX-M 基线与论文",cameraTeacherComparison(find("camera_teacher")?.camera_teacher_baseline)],
        ["第 1 组 · 纯声呐基线与论文",sonarBaselineComparison(find("sonar_student"))],
        ["第 2 组 · 纯相机模型规模对比",cameraScaleComparison(overview)]
    ].filter(([,table])=>table);
    showComparisons(sections);
}

// Model diagrams. Read only known fields from literal, resolved configs. Never execute configs.
const ModelMap=(()=>{
    const motion=matchMedia("(prefers-reduced-motion: reduce)");
    const narrow=matchMedia("(max-width: 710px)");
    let paused=motion.matches,mode="training",activeNode="",current=null,signature="";
    const names={camera:"光学",sonar:"声呐"};
    const palette={sea:"#48ebd1",blue:"#63bcff",violet:"#bb9aff",amber:"#ffc478",pink:"#ff99b4"};
    function section(text,name){
        // Scope the lookup to the actual assignment, excluding _backbone templates.
        const start=text.match(new RegExp("^"+name+"\\s*=\\s*dict\\(","m"));
        return start?text.slice(start.index+start[0].length).split(/\n(?=[a-zA-Z_]\w*\s*=)/,1)[0]:"";
    }
    function field(block,name){
        const r=block.match(new RegExp("^    "+name+"=dict\\(","m"));
        return r?block.slice(r.index+r[0].length).split(/\n    (?=\w+=)/,1)[0]:"";
    }
    function stream(raw,side){
        const b=field(raw,side+"_backbone"),n=field(raw,side+"_neck");
        const h=field(raw,side==="camera"?"camera_head":"uncoupled_sonar_head");
        const channels=n.match(/in_channels=\[([\d,\s]+)\]/)?.[1].match(/\d+/g)?.map(Number);
        return {
            side,channels,width:b.match(/widen_factor=([\d.]+)/)?.[1],depth:b.match(/deepen_factor=([\d.]+)/)?.[1],
            out:n.match(/out_channels=(\d+)/)?.[1],blocks:n.match(/num_csp_blocks=(\d+)/)?.[1],
            ok:b.includes("CSPDarknet")&&n.includes("YOLOXPAFPN")&&h.includes("YOLOXHead")
        };
    }
    function architecture(d){
        const id=d.id,c=d.configuration||{},txt=d.config_text||"",raw=section(txt,"model"),meta=section(txt,"known_deviations");
        const mixed=field(raw,"fusion").includes("CrossAttnFusion")&&!!field(raw,"fused_sonar_head");
        const p={id,title:friendly(d),model:c.model||"未知",mixed,seed:c.seed,input:c.input_summary,
            side:field(raw,"camera_head")?"camera":field(raw,"uncoupled_sonar_head")?"sonar":null,
            source:"model",kind:"配置",aux:false,kd:"",teacher:"",arm:"",dual:false};
        const c2=id.match(/^(?:uxo_c2kd|rgbs50)_(teacher|a0|m1|m3|m4)(?:-[ml])?(?:-s\d+)?$/),a=id.match(/^aux_kd_(a[0-4])_s\d+$/);
        if(c2||a){
            p.arm=(c2||a)[1].toUpperCase();
            p.side=p.arm==="TEACHER"?"camera":"sonar";
            p.kind="实现";
            p.source=c2?"marine_debris_c2kd / model.py · train.py":"run_uxo_sonar_regime_{shift,aux_kd}.py";
            p.aux=!!a&&p.arm!=="A0";
            p.kd=({M1:"单向 KD",M3:"双向 KD",M4:"双代理 KD",A2:"主头 KD",A3:"辅助头 KD",A4:"错配 KD"})[p.arm]||"";
            p.dual=["M3","M4"].includes(p.arm);
            if(p.arm==="M4")p.source="rgbs50 / dual.py · train.py";
            if(p.kd)p.teacher=c2?"光学 "+(c.teacher_model||"YOLOX-S"):"光学 YOLOX-M";
            p.teacherNote=c2?(p.dual?"双端更新":"固定教师"):(p.arm==="A4"?"错配缓存":"固定缓存");
            const [out,depth,width,blocks]=({"YOLOX-M":[192,"0.67","0.75",2],"YOLOX-L":[256,"1.0","1.0",3]})[c.model]||[128,"0.33","0.5",1];
            p.branches=[{side:p.side,channels:[out,out*2,out*4],depth,width,out,blocks,ok:true}];
        }else if(raw&&p.side){
            p.branches=(mixed?["camera","sonar"]:[p.side]).map(side=>stream(raw,side));
            const note=meta.match(/\bdistillation=\s*['"]([^'"]*)/)?.[1]||"";
            const rank=section(txt,"rank_kd"),cmold=field(raw,"cmold"),kd=field(raw,"distillation");
            if(note||rank||cmold||kd||c.distillation===true){
                p.kd=note.includes("same-grid")?"同网格 KD":note.includes("Top-1")?"Top-1 KD":
                    meta.includes("kd_branch='obj'")?"CMOLD · Obj":(cmold||/CMOLD/.test(note))?"CMOLD":"蒸馏";
                const audio=note.includes("same-grid")||meta.includes("acoustic_rank_teacher=True")||/sonar_uncoupled='sonar_uncoupled'/.test(kd);
                p.teacher=mixed?"双路教师 L":audio?"声呐教师":/camera|CMOLD/.test(note)||cmold||rank?"光学教师":"教师分支";
                p.teacherNote=meta.includes("fusion_teacher=True")?"融合教师":"训练监督";
                p.supervisesAll=mixed&&/routes=dict\(camera='camera', sonar='sonar', sonar_uncoupled='sonar'\)/.test(kd);
                if(mixed&&!/widen_factor=1\.0/.test(kd))p.teacher="双路教师";
                p.source+=note?" · known_deviations":rank?" · rank_kd":"";
            }
        }else{
            // Only these six archived jobs have indirect evidence. Their modality fallback is unreliable.
            const fly=/^history:sonar-teacher-cmold-2655\/ap50-followup\/flyby\/seed-[01]\/c-obj$/.test(id);
            const photo=/^history:camera:camera-first-paired-(1800|reextracted)$/.test(id);
            const oldCamera=["history:recording-repartition-5890/camera-diagnostics/square-resize/failed-resource-sharer/square-resize",
                "history:sonar-teacher-cmold-2655/ap50-followup/rgbs2k-brass/camera-teacher"].includes(id);
            if(!fly&&!photo&&!oldCamera)return {...p,unknown:true};
            p.side=fly?"sonar":"camera";p.model=fly?"YOLOX-S":"YOLOX-M";p.input="";
            p.kind="示意";p.source=fly?"run_sonar_kd_followup.py · c-obj":photo?"camera-first-paired · 历史登记":"训练状态 · 历史任务名";
            if(fly){p.kd="CMOLD · Obj";p.teacher="光学教师";p.teacherNote="历史记录";}
            p.branches=[{side:p.side,ok:false}];
        }
        if(p.mixed)p.model=p.branches[0].width===p.branches[1].width?"双路 "+p.model:"双路 YOLOX";
        if(!p.branches.every(b=>b.ok))p.kind="示意";
        p.type=p.mixed?"双路融合":p.aux?"辅助分支":p.dual?"双向蒸馏":p.kd?"教师蒸馏":names[p.side]+"单路";
        return p;
    }
    const trans=(x,y)=>`translate(${x} ${y})`;
    const path=(d,props="")=>`<path d="${d}" ${props}/>`;
    const series=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join("");
    // Isometric glass tiles. Plate count is decorative, numbers come from the run.
    function plate(x,y,w,h,th=7,grid=false){
        const a=w/2,b=h/2;
        return `<g transform="${trans(x,y)}" stroke-width="1.15" stroke-linejoin="round">
          <path d="M${-a} 0v${th}L0 ${b+th}l${a} ${-b}V0L0 ${b}Z" fill="#102d46" stroke="currentColor" stroke-opacity=".8"/>
          <path d="M0 ${b}l${a} ${-b}v${th}L0 ${b+th}Z" fill="currentColor" fill-opacity=".32"/>
          <path d="M0 ${-b}L${a} 0 0 ${b} ${-a} 0Z" fill="#102a43"/>
          <path d="M0 ${-b}L${a} 0 0 ${b} ${-a} 0Z" fill="currentColor" fill-opacity=".28" stroke="currentColor"/>
          ${grid?series(5,i=>{const t=(i+1)/6;return path(`M${-a*t} ${-b+b*t}l${a} ${b}M${a*t} ${-b+b*t}l${-a} ${b}`,'stroke="currentColor" opacity=".48" stroke-width=".8"');}):""}
          <path d="M${-a} 0L0 ${b} ${a} 0" stroke="white" opacity=".6" fill="none"/></g>`;
    }
    function panel(x,y,size,opacity=1){
        return `<g transform="translate(${x} ${y}) skewY(-24)" opacity="${opacity}" stroke="currentColor">
        <rect x="${-size/2}" y="${-size/2}" width="${size}" height="${size}" rx="4" fill="#102d45"/>
        <rect x="${-size/2}" y="${-size/2}" width="${size}" height="${size}" rx="4" fill="currentColor" fill-opacity=".2"/>
        ${series(5,i=>{const a=(i-2)*size/6;return path(`M${-size/2} ${a}h${size}M${a} ${-size/2}v${size}`,'opacity=".44" stroke-width=".75"');})}</g>`;
    }
    function glyph(type){
        const line='stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"';
        switch(type){
        case "sonar":case "camera":
            return plate(0,25,100,43,6,true)+`<g transform="translate(0 -12)" ${line}>
            <rect x="-38" y="-31" width="76" height="62" rx="11" fill="#102f45"/>
            ${type==="sonar"?series(4,i=>{const r=6+i*7;return path(`M${-r} ${16-i*8} Q0 ${4-i*12} ${r} ${16-i*8}`);})+'<circle cy="21" r="2" fill="currentColor"/>':
            '<circle r="20"/><circle r="12" stroke-width="5" opacity=".55"/><circle cx="26" cy="-19" r="2" fill="currentColor"/><path d="M-7 0Q-6-7 1-7" />'}</g>`;
        case "back":return series(4,i=>panel(-30+i*21,-3+i*4,69-i*10,.72+i*.09));
        case "neck":return plate(0,21,116,52,8,true)+plate(0,-7,84,39,8,true)+plate(0,-32,52,25,8,true);
        case "teacher":return plate(0,18,102,47,7,true)+plate(0,-3,102,47,7,true)+plate(0,-24,102,47,7,true);
        case "head":case "aux":
            return `<g ${line}>${series(3,i=>{const y=i*32-32;return path(`M-40 0 C-14 0 -22 ${y} 8 ${y}h23`);})}</g>`+panel(-34,0,42)+series(3,i=>plate(25,i*32-35,48,22,6,true));
        case "fusion":return panel(-17,-7,59,.72)+`<g color="#62ceff">${panel(17,6,59,.86)}</g>`+plate(0,0,85,42,7,true);
        case "result":
            return `<g ${line}><rect x="-39" y="-39" width="78" height="78" rx="12" fill="#102d46"/>
            ${series(3,i=>`<g transform="translate(-24 ${i*18-18})"><circle r="3" fill="currentColor"/><path d="M11 0h35" opacity=".2" stroke-width="5"/>${path(`M11 0h${34-i*9}`,'stroke-width="5"')}</g>`)}</g>`;
        case "signal":return `<g ${line}>${series(7,i=>path(`M${-36+12*i} 26v-${[23,44,30,60,48,20,33][i]}`,'stroke-width="7"'))}</g>`;
        case "kd":return `<g ${line}><circle r="39" fill="#182a46"/><circle r="32" opacity=".45" stroke-dasharray="2 5"/>
           <text text-anchor="middle" y="8" stroke="none" fill="currentColor" font-size="23" font-weight="700">KD</text></g>`;
        }
    }


    function layout(p,training,vertical){
        const kd=training&&!!p.kd,aux=training&&p.aux,multi=kd||aux;
        const nodes=[],edges=[];
        const x=[103,322,540,758,977];
        const top=138,bottom=p.mixed?548:multi?380:178;
        function add(key,col,row,shape,name,sub,color,info){
            nodes.push({key,x:x[col],y:row,shape,name,sub,color:palette[color],info});
        }
        const connect=(a,b,color="sea",type="flow")=>edges.push({a,b,color:palette[color],type});
        function chain(b,i){
            const y=p.mixed&&!i?top:bottom,s=b.side,n=names[s],tone=s==="sonar"?"sea":"blue";
            const input=p.mixed?"输入图像":p.input?.match(/\d{3,4}×\d{3,4}/)?.[0]||(/640/.test(p.input)?"640 px":"输入图像");
            add("in"+i,0,y,s,n+"输入",input,tone,p.mixed?"双路模型中的"+n+"数据流。":(p.input||"该记录未保留完整的输入预处理设置。"));
            add("back"+i,1,y,"back",b.ok?"CSPDarknet":"特征主干",b.channels?.join(" · ")||"Backbone",tone,
                "从输入提取不同尺度的特征。"+(b.width&&b.depth?` 深度系数 ${b.depth}，宽度系数 ${b.width}。`:"")+(b.channels?" 各级通道数为 "+b.channels.join(" / ")+"。":""));
            add("neck"+i,2,y,"neck",b.ok?"YOLOXPAFPN":"特征融合",b.out&&b.channels?`${b.channels.length} 层 × ${b.out} 通道`:"Neck","blue",
                "在多个尺度之间传递和融合特征。"+(b.out?` 每层输出 ${b.out} 通道。`:"")+(b.blocks?` 配置中的 num_csp_blocks 为 ${b.blocks}。`:""));
            add("head"+i,3,y,"head",b.ok?"YOLOXHead":"检测头",p.mixed?n+"分支":"主检测头","violet","接收融合后的多尺度特征，输出各分支的预测。");
            add("out"+i,4,y,"result",p.mixed?n+"输出":"预测输出","Output","sea",p.mixed?"该配置单独声明了"+n+"检测头，保留其独立输出。":"这里表示主检测头的输出。图中没有加载样本，也没有执行模型推理。");
            connect("in"+i,"back"+i,tone);connect("back"+i,"neck"+i,tone,b.channels?.length===3?"bundle":"flow");
            connect("neck"+i,"head"+i,"blue",b.channels?.length===3?"bundle":"flow");connect("head"+i,"out"+i,"violet");
        }
        p.branches.forEach(chain);
        if(p.mixed){
            add("fusion",2,343,"fusion","CrossAttnFusion","跨模态融合","amber","配置中两路特征进入跨注意力融合模块，并保留各自独立的检测头。");
            add("fhead",3,343,"head","YOLOXHead","融合检测头","violet","第三个检测头接收融合分支特征。");
            add("fout",4,343,"result","融合输出","Output","amber","显示配置声明的融合输出。实际评测选择的分支以原记录为准。");
            connect("neck0","fusion","blue","down");connect("neck1","fusion","sea","up");
            connect("fusion","fhead","amber");connect("fhead","fout","violet");
            if(kd){
                add("teacher",0,343,"teacher",p.teacher,"训练期","amber","教师网络在训练时提供监督信息，图中将其折叠成一个模块。");
                add("kd",1,343,"kd",p.kd,"训练监督","amber",p.supervisesAll?"配置的 routes 指向光学、声呐和融合三路。与此处相同的金色 KD 标记表示监督关系。":"历史配置记录了教师监督，未确认的分支不展开。");
                connect("teacher","kd","amber","teach");
                if(p.supervisesAll)for(const node of nodes.filter(n=>n.shape==="head")){
                    node.supervised=true;
                    node.info+=" 金色 KD 标记表示该头在训练时接受教师监督。";
                }
            }
        }else{
            if(aux){
                add("aux",3,top,"aux","辅助分类头","仅训练","pink","从特征融合模块分出独立的辅助分类支路。主干与主检测头仍然保留，推理时移除辅助头。");
                connect("neck0","aux","pink","branch");
            }
            if(kd){
                const t=p.teacher.startsWith("声呐")?"sonar":p.teacher.startsWith("光学")?"camera":null;
                if(t){
                    add("tin",0,top,t,names[t]+"输入",p.teacherNote?.includes("缓存")?"离线阶段":"教师侧","amber","这是教师侧的数据通路。"+(p.teacherNote?.includes("缓存")?"该批次预先保存了教师输出。":""));
                    connect("tin","teacher","amber","teach");
                }
                add("teacher",1,top,"teacher",p.teacher,p.teacherNote||"训练期","amber",
                    p.dual?"教师与主模型在训练阶段共同更新。":p.arm==="M1"?"教师在训练阶段保持固定。":p.aux?"图中将生成教师缓存的独立步骤合并展示。":"教师网络以一个模块表示，避免将未核实的内部层级画入主网络。");
                add("signal",2,top,"signal",p.arm==="M4"?"声光代理头":p.dual?"双端信号":"教师信号",p.arm==="A4"?"错配对照":p.dual?"筛选 · NT":p.arm==="M1"?"全类别":"训练期","amber",
                    p.arm==="M4"?"两端各自用 RoIAlign 提取目标特征，经代理头输出七类分布。各端主头与代理互蒸馏，跨端仅对通过筛选的代理做非目标类蒸馏。":p.dual?"双向分支包含筛选与非目标类蒸馏。":p.arm==="A4"?"本组登记为错配对照。":"表示训练中传递的监督信息，虚线和光点用于区分训练关系。");
                add("kd",aux?4:3,top,"kd",p.kd,"仅训练","amber",p.dual?"两端在训练时交换监督信息，推理图只保留主网络。":
                    p.arm==="A2"?"蒸馏项关联主检测头，辅助分类头独立保留。":aux?"蒸馏项关联辅助分类头。":"监督关系连接教师与主网络。这里抽象为一个训练模块，未展开损失的计算过程。");
                connect("teacher","signal","amber",p.dual?"both":"teach");
                connect("signal","kd","amber",aux?"bridge":p.dual?"both":"teach");
                if(aux&&p.arm!=="A2")connect("aux","kd","pink","teach");
                else connect("head0","kd","violet",aux?"diagonal":p.dual?"reverse":"up");
            }else if(aux){
                add("label",1,top,"signal","标注监督","仅训练","amber","此分支由已有标注提供监督，没有教师网络。");
                connect("label","aux","amber","teach");
            }
        }
        const width=vertical?(p.mixed?688:multi?520:400):1080;
        const height=vertical?1100:p.mixed?690:multi?515:340;
        if(vertical)for(const n of nodes){
            const {x:cx,y:cy}=n;
            n.x=multi||p.mixed?cy:width/2;
            n.y=cx-4;
        }
        return {nodes,edges,width,height};
    }
    function isFusionEdge(a,b){return a.shape==="fusion"||b.shape==="fusion";}
    function wire(edge,nodes,vertical,i){
        const a=nodes.find(n=>n.key===edge.a),b=nodes.find(n=>n.key===edge.b);
        const {type,color}=edge,teaching=["teach","both","reverse","bridge","up","diagonal"].includes(type)&&!isFusionEdge(a,b);
        const dual=["both","reverse"].includes(type);
        const link=(d,delay=0)=>`<path class="wire" d="${d}" stroke="${color}" stroke-width="1.7" opacity=".68" ${teaching?'stroke-dasharray="5 6"':""} marker-end="url(#map-arrow)" ${dual?'marker-start="url(#map-arrow)"':""}/>
          ${dual?`<path class="pulse" d="${d}" pathLength="100" stroke="${color}" stroke-width="3" stroke-linecap="round" style="animation-direction:reverse;animation-delay:-${(i*.48+delay).toFixed(2)}s"/>`:""}
          <path class="pulse" pathLength="100" d="${d}" stroke="${color}" stroke-width="4" stroke-linecap="round" style="animation-delay:-${(i*.48+delay).toFixed(2)}s"/>`;
        const coord=(u,v)=>vertical?`${v} ${u}`:`${u} ${v}`;
        const u=vertical?a.y:a.x,v=vertical?a.x:a.y,U=vertical?b.y:b.x,V=vertical?b.x:b.y;
        const left=vertical?100:72,right=vertical?66:72;
        const gap=vertical?70:64;
        const bow=(start,end,d1,d2)=>`M${coord(start,d1)}C${coord((start+end)/2,d1)} ${coord((start+end)/2,d2)} ${coord(end,d2)}`;
        let html;
        if(type==="bridge"){
            html=link(`M${coord(u+(vertical?left:gap),v-25)} C${coord(u+125,v-112)} ${coord(U-125,V-112)} ${coord(U-gap,V-25)}`);
        }else if(type==="branch"||type==="diagonal"){
            const sx=u+(vertical?left:gap),sy=v-34,tx=U,ty=V+(vertical?76:106);
            html=link(`M${coord(sx,sy)} Q${coord(tx,sy)} ${coord(tx,ty)}`);
        }else if(u===U){
            const dir=V>v?1:-1;
            html=link(`M${coord(u,v+(vertical?74:dir===1?103:65)*dir)}L${coord(U,V-(vertical?74:dir===1?65:103)*dir)}`);
        }else if(type==="bundle"){
            html=[-1,0,1].map(j=>link(bow(u+left,U-right,v+j*16,V+j*25),j*.38)).join("");
        }else html=link(bow(u+left,U-right,v,V));
        return `<g fill="none" data-from="${a.key}" data-to="${b.key}">${html}</g>`;
    }
    function tile(n,vertical){
        const size=(n.name.length>13?16:18)+(vertical&&n.name.length<=10?3:0);
        return `<g transform="${trans(n.x,n.y)}" style="color:${n.color}" class="layer" data-node="${n.key}" role="button" tabindex="0" aria-label="${e(n.name+" · "+n.sub)}" aria-pressed="false">
          <title>${e(n.name+" · "+n.info)}</title>
          <rect x="-91" y="-65" width="182" height="167" rx="18" class="hit"/>
          <ellipse cy="24" rx="67" ry="35" fill="currentColor" opacity=".14" filter="url(#map-glow)"/>
          <g class="geometry">${glyph(n.shape)}</g>
          ${n.supervised?'<g transform="translate(61 -45)"><rect x="-18" y="-12" width="36" height="23" rx="7" fill="#ffc478"/><text y="5" fill="#102433" font-weight="700" font-size="14">KD</text></g>':""}
          <text y="70" fill="#f3f9ff" font-size="${size}" font-weight="600">${e(n.name)}</text>
          <text y="93" fill="#c0d5e6" font-size="${vertical?17:15}">${e(n.sub)}</text></g>`;
    }
    function diagram(p,vertical=narrow.matches,view=mode){
        const {nodes,edges,width,height}=layout(p,view==="training",vertical);
        const svg=`<svg class="network" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="${e(p.model)} 模块结构" text-anchor="middle" font-family="Segoe UI, Microsoft YaHei, sans-serif">
        <defs>
          <radialGradient id="map-deep" cx=".42" cy=".48" r=".78"><stop stop-color="#103650"/><stop offset="1" stop-color="#071729"/></radialGradient>
          <pattern id="map-grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="10" cy="10" r="1" fill="#8acbe4" opacity=".18"/></pattern>
          <filter id="map-glow" x="-100%" y="-150%" width="300%" height="400%"><feGaussianBlur stdDeviation="15"/></filter>
          <marker id="map-arrow" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto-start-reverse"><path d="M0 0L6 3 0 6Z" fill="#b4e8fa"/></marker>
        </defs>
        <style>
        .layer{cursor:pointer;outline:none}.layer .hit{fill:currentColor;fill-opacity:0;stroke:currentColor;stroke-opacity:0}
        .layer[aria-pressed="true"] .hit,.layer:hover .hit,.layer:focus-visible .hit{fill-opacity:.055;stroke-opacity:.55}
        .layer:focus-visible .hit{stroke-width:3}.geometry{transition:transform .22s ease}.layer:hover .geometry{transform:translateY(-4px)}
        .pulse{stroke-dasharray:8 92;animation:map-flow 2.6s linear infinite}
        @keyframes map-flow{to{stroke-dashoffset:-100}}
        @media(prefers-reduced-motion:reduce){.geometry{transition:none}}
        </style>
        <rect width="${width}" height="${height}" fill="url(#map-deep)"/><rect width="${width}" height="${height}" fill="url(#map-grid)"/>
        ${edges.map((edge,i)=>wire(edge,nodes,vertical,i)).join("")}
        ${nodes.map(n=>tile(n,vertical)).join("")}</svg>`;
        return {svg,nodes,height};
    }


    let visibleNodes=[];
    function inspect(key){
        const n=visibleNodes.find(x=>x.key===key)||visibleNodes[0];
        if(!n)return;
        activeNode=n.key;
        document.querySelectorAll("#net-stage .layer").forEach(el=>el.setAttribute("aria-pressed",String(el.dataset.node===activeNode)));
        $("net-info").innerHTML=`<div style="--node:${n.color}"><strong>${e(n.name)}</strong><small>${e(n.sub)}</small></div><p>${e(n.info)}</p>`;
    }
    function animate(){
        if(!$("net-stage"))return;
        $("net-stage").classList.toggle("still",paused);
        $("net-motion").innerHTML=paused?"▷　播放":"Ⅱ　暂停";
        $("net-motion").setAttribute("aria-label",paused?"播放动画":"暂停动画");
    }
    function draw(){
        if(!$("net-stage")||!current)return;
        const map=diagram(current);
        visibleNodes=map.nodes;
        $("net-stage").innerHTML=map.svg;
        $("net-stage").querySelectorAll("[data-node]").forEach(node=>{
            node.onclick=()=>{
                inspect(node.dataset.node);
                const info=$("net-info"),bounds=info.getBoundingClientRect();
                if(bounds.bottom>innerHeight&&node.getBoundingClientRect().top>bounds.bottom-innerHeight+70)
                    info.scrollIntoView({block:"nearest",behavior:motion.matches?"instant":"smooth"});
            };
            node.onkeydown=ev=>{if(["Enter"," "].includes(ev.key)){ev.preventDefault();inspect(node.dataset.node);}};
        });
        animate();
        inspect(activeNode);
        for(const button of document.querySelectorAll("[data-mode]"))button.setAttribute("aria-pressed",String(button.dataset.mode===mode));
        $("net-legend").textContent=mode==="training"&&(current.kd||current.aux)?(current.supervisesAll?"实线 · 特征流　 金色 KD · 训练监督":"实线 · 特征流　 虚线 · 训练监督"):"实线 · 特征流";
    }
    function svgFile(p,view){
        const {svg,height}=diagram(p,false,view);
        const header=`<rect x="0" y="-76" width="1080" height="${height+124}" fill="#081c30"/>
          <text x="30" y="-43" fill="#ecf7ff" font-size="21" text-anchor="start">${e(p.model+"  /  "+p.type+"  ·  "+(view==="training"?"训练":"推理"))}</text>
          <text x="30" y="-16" fill="#9dc4da" font-size="15" text-anchor="start">${e(p.title.length>86?p.title.slice(0,83)+"…":p.title)}</text>`;
        const caption=`<text x="30" y="${height+29}" fill="#b4d2e4" font-size="15" text-anchor="start">${e(sourceText(p))}</text>`;
        return svg.replace(`viewBox="0 0 1080 ${height}" width="1080" height="${height}"`,
                           `viewBox="0 -76 1080 ${height+124}" width="1080" height="${height+124}"`)
            .replace('role="group"','role="img"').replace(/<style>[\s\S]*?<\/style>/g,"")
            .replace(/<path class="pulse"[^>]*\/>|<rect [^>]*class="hit"\/>/g,"")
            .replace(/role="button" tabindex="0"|aria-pressed="false"/g,"")
            .replace("<defs>",()=>header+"<defs>").replace("</svg>",()=>caption+"</svg>");
    }
    function save(){
        const xml=svgFile(current,mode);
        const url=URL.createObjectURL(new Blob([xml],{type:"image/svg+xml;charset=utf-8"}));
        const panel=document.createElement("dialog");
        panel.id="net-export";
        panel.setAttribute("aria-label","导出结构图");
        panel.innerHTML=`<header><h2>导出结构图</h2><button aria-label="关闭预览">×</button></header>
            <img alt="静态矢量图预览"><footer><p>可右键或长按图片另存。</p><a class="action">下载 SVG</a></footer>`;
        const a=panel.querySelector("a");
        panel.querySelector("img").src=url;
        a.href=url;a.download=`${current.id.replace(/[^a-zA-Z0-9_-]/g,"_")}-${mode}.svg`;
        panel.querySelector("button").onclick=()=>panel.close();
        panel.onclose=()=>{panel.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);};
        document.body.append(panel);
        panel.showModal();
    }

    function sourceText(p){
        return (p.kind==="示意"?"按历史记录示意 · 缺少完整配置":p.kind==="配置"?"依据运行配置":"依据模型实现")+"　/　"+p.source;
    }
    function pickList(){
        if(!S.overview)return "";
        const {active,archived}=displayedRuns(S.overview);
        return [["当前与等待",active],["历史记录",archived]].map(([group,rows])=>`<optgroup label="${group}">${rows.map(r=>`<option value="${e(r.id)}" ${r.id===S.id?"selected":""}>${e((r.history_number!=null?"#"+r.history_number+"　":"")+friendly(r))}</option>`).join("")}</optgroup>`).join("");
    }
    function render(d){
        const next=JSON.stringify([d.id,d.config_text,d.configuration?.model,d.configuration?.input_summary,d.configuration?.distillation]);
        if(next===signature&&$("net-stage")){
            if(document.activeElement!==$("net-picker"))updateMarkup($("net-picker"),pickList());
            return;
        }
        signature=next;current=architecture(d);mode="training";activeNode="back0";
        if(current.unknown){
            $("detail-content").innerHTML=empty("没有可核实的结构信息","此记录缺少模型配置，无法绘制结构。");
            return;
        }
        const p=current,hasTraining=!!(p.kd||p.aux);
        $("detail-content").innerHTML=`<section class="net-view">
          <label class="net-pick">切换记录<select id="net-picker" aria-label="切换模型记录">${pickList()}</select></label>
          <div class="net-canvas" id="net-canvas">
            <div class="net-tools">
              <div class="net-identity"><small>${e(p.type)} · ${e(p.kind==="示意"?"历史示意":p.kind==="配置"?"配置记录":"模型实现")}</small>
              <h2>${e(p.model)}${p.arm?`<b>${e(p.arm==="TEACHER"?"光学教师":p.arm)}</b>`:""}</h2></div>
              <div class="net-actions">
                ${hasTraining?'<div class="net-modes"><button data-mode="training">训练</button><button data-mode="inference">推理</button></div>':""}
                <button id="net-motion"></button>
                <button id="net-save" title="导出静态 SVG" aria-label="导出静态 SVG"><svg viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/></svg>SVG</button>
                <button id="net-expand" title="放大结构图" aria-label="放大结构图"><svg viewBox="0 0 24 24"><path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/></svg></button>
              </div>
            </div>
            <div id="net-stage"></div>
            <div class="net-caption"><span id="net-legend"></span><span id="net-hint">点击模块查看说明</span></div>
            <div id="net-info" aria-live="polite"></div>
          </div>
          <p class="net-source">${e(sourceText(p))}</p>
          <p class="net-disclaimer">模块级示意，图形大小与光点速度不代表参数量或实际耗时。${p.mixed?"保留配置声明的三个检测头，评测分支以原记录为准。":""}</p>
          </section>`;
        $("net-picker")._markup=pickList();
        $("net-picker").onchange=ev=>select(ev.target.value,"structure");
        $("net-motion").onclick=()=>{paused=!paused;animate();};
        $("net-save").onclick=save;
        $("net-expand").onclick=expand;
        document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{
            if(b.dataset.mode===mode)return;
            mode=b.dataset.mode;draw();
        });
        draw();
    }
    function expand(){
        const full=$("net-canvas").classList.toggle("large");
        const b=$("net-expand");
        b.title=full?"退出放大":"放大结构图";b.setAttribute("aria-label",b.title);
        b.querySelector("path").setAttribute("d",full?"M5 5l14 14M19 5 5 19":"M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6");
    }
    document.addEventListener("keydown",ev=>{if(ev.key==="Escape"&&!$("net-export")&&$("net-canvas")?.classList.contains("large"))expand();});
    narrow.addEventListener("change",draw);
    motion.addEventListener("change",()=>{paused=motion.matches;animate();});
    function shortcuts(key){
        const links={
            rgbs50:[["光学教师","rgbs50_teacher"],...["a0","m1","m3","m4"].map(a=>[a.toUpperCase(),"rgbs50_"+a+"-s11"])],
            c2kd:[["光学教师","uxo_c2kd_teacher"],...["a0","m1","m3"].map(a=>[a.toUpperCase(),"uxo_c2kd_"+a+"-s11"])],
            aux:[0,1,2,3,4].map(i=>["A"+i,"aux_kd_a"+i+"_s8"]),
            train2655:["t","a","b","c"].map(a=>[a.toUpperCase(),"sonar_2655_"+a]),
            camera:[["S","camera_s"],["M","camera_teacher"],["L","camera_l"]],
            teacher:[["相机 M","camera_teacher"]],sonar:[["声呐 S","sonar_student"]]
        };
        for(const [k,prefix] of [["split","recording"],["resume","recording_resume"],["half","recording_half"],["cmold","cmold_topk"]]){
            links[k]=["a","b"].map(a=>[a.toUpperCase(),prefix+"_"+a]);
        }
        const set=(links[key]||[]).filter(([,id])=>S.overview.current.some(r=>r.id===id));
        if(!set.length)return "";
        const hint=["rgbs50","c2kd"].includes(key)?" · seed 11（教师除外）":key==="aux"?" · seed 8":"";
        return `<div class="net-links">${icon("layers")}<span>模型结构${hint}</span>${set.map(([label,id])=>`<a href="#${id}/structure">${e(label)} ↗</a>`).join("")}</div>`;
    }
    return {render,shortcuts};
})();


function renderDetail(){
    const comparing=S.id==="comparisons", comparisonView=$("comparison-view");
    const legacy=S.id==="legacy-results";
    $("monitor-view").hidden=comparing;
    comparisonView.hidden=!comparing;
    $("run-detail").hidden=false;
    for(const id of ["monitor-intro","current-cards","other-batches"])$(id).hidden=legacy||(id==="other-batches"&&!$(id).querySelector("section:not([hidden])"));
    document.querySelector("footer").hidden=legacy;
    $("monitor-view").classList.toggle("exploring",S.panel==="structure");
    const label=S.panel==="structure"?"模型结构":comparing?"实验对比":legacy?"旧工具实验结果":location.hash?"训练详情":"训练看板";
    $("page-label").textContent=label;
    document.title="UXO · "+label;
    if(comparing){renderComparisons();return;}
    if(S.id==="legacy-results"){renderLegacyCatalog();return;}
    document.querySelector(".tabs").hidden=false;
    heading();
    document.querySelectorAll(".tabs button").forEach(button=>{
        const active=button.dataset.panel===S.panel;
        button.classList.toggle("active",active);
        button.setAttribute("aria-selected",String(active));
    });
    const box=$("detail-content"),d=S.detail;
    if(!d){box.innerHTML=empty("正在读取训练记录",S.error||"连接建立后会自动显示。");return;}
    if(S.panel==="structure"){ModelMap.render(d);return;}
    const previousScroll=$("log-output")?.scrollTop||0;
    const panels={
        monitor:monitorPanel,
        validation:validationPanel,
        recipe:recipePanel,
        logs:logsPanel
    };
    if(waiting(d)&&S.panel==="monitor"){
        box.innerHTML=empty(STATUS[d.state],e(d.error||"暂时没有训练记录。"));
        return;
    }
    box.innerHTML=panels[S.panel](d);
    if(S.panel==="monitor")drawCharts();
    if(S.panel==="logs"){
        const log=$("log-output");
        log.scrollTop=S.follow?log.scrollHeight:previousScroll;
    }
}
async function loadDetail(){if(S.id==="comparisons"){renderDetail();return;}if(S.id==="legacy-results"){await loadLegacyCatalog();return;}const seq=++S.seq,id=S.id;try{const d=await get(`/api/run?id=${encodeURIComponent(id)}`);if(seq!==S.seq||id!==S.id)return;const before=S.detail;S.detail=d;if(S.panel!=="structure"&&$("focus-card"))updateMarkup($("focus-card"),overviewCard(d));if(before&&((S.panel==="recipe"&&before.config_text===d.config_text&&JSON.stringify(before.artifacts)===JSON.stringify(d.artifacts))||(S.panel==="validation"&&before.state===d.state&&JSON.stringify(before.results)===JSON.stringify(d.results)))){heading();return;}renderDetail();}catch(error){if(seq!==S.seq)return;S.error=error.message;syncLabel();if(!S.detail)$("detail-content").innerHTML=empty("暂时无法读取此记录",e(error.message));}}
async function refresh(){
    if(S.busy)return;
    S.busy=true;$("refresh").disabled=true;
    try{
        S.overview=await get("/api/overview");
        S.lastSync=Date.now()/1000;
        S.error=null;
        if(!location.hash||!S.id){
            const next=defaultRun();
            if(next!==S.id){S.id=next;S.detail=null;S.epoch="latest";S.configOpen=false;}
        }
        renderNav();renderCards();
        if(S.id)await loadDetail();
        else $("run-detail").hidden=true;
    }catch(error){S.error=error.message;}
    finally{S.busy=false;$("refresh").disabled=false;syncLabel();}
}
function routeChanged(){
    $("net-export")?.close();
    if($("net-canvas")?.classList.contains("large"))$("net-expand").click();
    const [id,panel]=route();
    const next=canLink(id)?id:S.overview?defaultRun():null;
    if(S.id!==next){
        S.seq++;S.detail=null;S.epoch="latest";S.configOpen=false;
    }
    S.id=next;S.panel=panel;
    renderNav();renderCards();renderDetail();
    if(next&&next!=="comparisons"&&!S.detail)loadDetail();
    window.scrollTo(0,0);
}
function navigate(hash){
    if(hash===location.hash){window.scrollTo(0,0);return;}
    history.pushState(null,"",hash||location.pathname+location.search);
    routeChanged();
}
function select(id,panel="monitor"){
    if(id==="regime_fusion_sweep"&&panel==="monitor")panel="logs";
    if(id.startsWith("comparisons/"))return navigate("#"+id);
    navigate(id?"#"+encodeURIComponent(id)+(panel==="monitor"?"":"/"+panel):"");
}
function menu(open){
    $("sidebar").classList.toggle("open",open);
    $("menu").setAttribute("aria-expanded",String(open));
    $("shade").hidden=!open;
    document.querySelector(".workspace").inert=open;
    if(open)$("sidebar").querySelector("a").focus();
    else $("menu").focus({preventScroll:true});
}
$("menu").onclick=()=>menu(true);
$("shade").onclick=()=>menu(false);
document.addEventListener("keydown",event=>{if(event.key==="Escape"&&!$("shade").hidden)menu(false);});
document.addEventListener("click",event=>{
    const run=event.target.closest("[data-id]"),tab=event.target.closest("[data-panel]");
    const filter=event.target.closest("[data-group]"),queue=event.target.closest("[data-queue]");
    if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
    const anchor=event.target.closest('a[href^="#"]');
    if(anchor&&!run){
        event.preventDefault();
        navigate(anchor.hash);
        return;
    }
    if(event.target.closest("#model-nav")){
        if(!$("shade").hidden)menu(false);
        const id=S.overview&&(!S.id||["comparisons","legacy-results"].includes(S.id)?defaultRun():S.id);
        if(id)select(id,"structure");
        return;
    }
    if(run){
        event.preventDefault();
        if(!$("shade").hidden)menu(false);
        const keepMap=S.panel==="structure"&&run.classList.contains("nav-run")&&run.dataset.id;
        select(run.dataset.id,keepMap?"structure":"monitor");return;
    }
    if(tab){
        if(tab.dataset.panel===S.panel||!S.id)return;
        history.pushState(null,"","#"+encodeURIComponent(S.id)+(tab.dataset.panel==="monitor"?"":"/"+tab.dataset.panel));
        const reset=tab.dataset.panel==="structure"||S.panel==="structure";
        S.panel=tab.dataset.panel;renderNav();renderCards();renderDetail();
        if(reset)window.scrollTo(0,0);
        return;
    }
    if(filter)navigate(comparisonURL("",filter.dataset.group,$("compare-search").value));
    if(queue){queueFilter=queue.dataset.queue;renderCards();}
});
$("compare-search").oninput=event=>{
    history.replaceState(null,"",comparisonURL("",comparisonRoute().group,event.target.value));
    renderComparisons();
};
$("comparison-index").onchange=event=>{
    const {group,q}=comparisonRoute();
    navigate(comparisonURL(event.target.value,group,q));
};
window.addEventListener("hashchange",routeChanged);
window.addEventListener("resize",()=>{
    if(innerWidth>900&&!$("shade").hidden)menu(false);
    if(S.panel==="monitor")drawCharts();
});

function drawChart(id,keys,colors,options={}){const canvas=$(id);if(!canvas)return;const rows=chartRows(),ctx=canvas.getContext("2d");const rect=canvas.getBoundingClientRect(),width=rect.width,height=rect.height;if(width<=0)return;const ratio=window.devicePixelRatio||1;canvas.width=width*ratio;canvas.height=height*ratio;ctx.scale(ratio,ratio);const pad={l:43,r:15,t:20,b:30};const w=width-pad.l-pad.r,h=height-pad.t-pad.b;ctx.clearRect(0,0,width,height);ctx.font='11px "Segoe UI",sans-serif';ctx.fillStyle="#687e92";if(!rows.length){ctx.textAlign="center";ctx.fillText("等待首条训练迭代记录",width/2,height/2);return;}const transform=v=>options.log?Math.log10(Math.max(v,1e-9)):v;const values=rows.flatMap(r=>keys.map(k=>r[k])).filter(v=>typeof v==="number"&&Number.isFinite(v)&&(!options.log||v>0));if(!values.length){ctx.textAlign="center";ctx.fillText("暂无可用采样",width/2,height/2);return;}let min=options.log?Math.min(...values.map(transform)):0,max=Math.max(...values.map(transform));if(max===min)max=min+1;const range=max-min;max+=range*.08;const first=rows[0].iter,last=rows.at(-1).iter;const x=v=>pad.l+(v-first)/Math.max(1,last-first)*w,y=v=>pad.t+h-(transform(v)-min)/(max-min)*h;for(let i=0;i<=4;i++){const value=min+(max-min)*i/4,yp=pad.t+h-h*i/4;ctx.beginPath();ctx.strokeStyle="#e8eef4";ctx.moveTo(pad.l,yp);ctx.lineTo(width-pad.r,yp);ctx.stroke();ctx.textAlign="right";const actual=options.log?10**value:value;ctx.fillText(actual>0&&actual<.01?actual.toExponential(0):actual>=1000?`${(actual/1000).toFixed(1)}k`:actual.toFixed(actual>=10?0:2),pad.l-9,yp+3);}for(let i=0;i<=4;i++){const value=first+(last-first)*i/4;ctx.textAlign=i===0?"left":i===4?"right":"center";ctx.fillText(Math.round(value).toLocaleString("en-US"),pad.l+w*i/4,height-8);}keys.forEach((key,j)=>{ctx.beginPath();ctx.strokeStyle=colors[j];ctx.lineWidth=key==="loss"?2:1.4;let pen=false;for(const row of rows){const value=row[key];if(typeof value!=="number"||!Number.isFinite(value)||(options.log&&value<=0)){pen=false;continue;}if(!pen){ctx.moveTo(x(row.iter),y(value));pen=true;}else ctx.lineTo(x(row.iter),y(value));}ctx.stroke();});if(id==="loss-chart"){canvas.onpointermove=event=>{const position=event.clientX-rect.left;const update=first+Math.max(0,Math.min(1,(position-pad.l)/w))*(last-first);const nearest=rows.reduce((a,b)=>Math.abs(b.iter-update)<Math.abs(a.iter-update)?b:a);const tip=$("chart-tip");tip.innerHTML=`更新 ${num(nearest.iter)} · epoch ${num(nearest.epoch)}<br>${keys.map((key,i)=>`<span style="color:${colors[i]}">●</span> ${e(key.startsWith("kd/")?key:key.split("/").at(-1))}: ${num(nearest[key],4)}`).join("<br>")}`;tip.hidden=false;tip.style.left=`${Math.max(0,Math.min(width-190,position+10))}px`;tip.style.top="30px";};canvas.onpointerleave=()=>{$("chart-tip").hidden=true;};}}
function chartRows(){const rows=S.detail?.series||[];if(S.range!=="recent"||!rows.length)return rows;const steps=S.detail?.progress?.steps_per_epoch;if(!steps)return rows;const threshold=rows.at(-1).iter-10*steps;return rows.filter(r=>r.iter>=threshold);}
function drawCharts(){const components=lossComponents(S.detail?.last);drawChart("loss-chart",components.map(([key])=>key),components.map(([, ,color])=>color),{log:S.logScale});drawChart("lr-chart",["lr"],["#4a8b76"]);drawChart("speed-chart",["time"],["#829eb1"]);}
document.addEventListener("change",event=>{if(event.target.id==="curve-range"){S.range=event.target.value;renderDetail();}if(event.target.id==="val-epoch"){S.epoch=event.target.value;renderDetail();}if(event.target.id==="log-scale"){S.logScale=event.target.checked;drawCharts();}if(event.target.id==="follow-log")S.follow=event.target.checked;});
document.addEventListener("toggle",event=>{if(event.target.id==="config-detail")S.configOpen=event.target.open;},true);
$("search").addEventListener("input",event=>{S.query=event.target.value;renderNav();if(S.id==="legacy-results")renderLegacyCatalog();});$("refresh").addEventListener("click",refresh);$("pause").addEventListener("click",()=>{S.paused=!S.paused;syncLabel();if(!S.paused)refresh();});
$("history-toggle").addEventListener("click",()=>{showAllHistory=!showAllHistory;renderNav();});
setInterval(()=>{if(!S.paused&&!document.hidden)refresh();},5000);
renderNav();renderDetail();
refresh();

