import {buildReplayIndex,replayPosition} from './replay-index.js';
import {plotMotion} from './motion.js';
import {updateConversation, resetConversation, setConversationTime} from './conversation.js';
const $=s=>document.querySelector(s);const archive=document.body.dataset.page==='history';const tx=(id,value)=>{if($(id))$(id).textContent=value};const on=(id,event,fn)=>{if($(id))$(id)[event]=fn};let follow=true,polling=false,rollout=null,rolloutStart=null,rolloutClosed=false,lastStateTime=-Infinity;let continuationChoice=null;let cursor=0,leased=false,replay=archive,state={},history=[],record=null,homePlan=null,selected='',planned={},playbackUrls=null,replayIndex=null;
const notice=(text,error=false)=>{$('#notice').textContent=text;$('#notice').classList.toggle('error',error)};
async function api(path,body){const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json','X-Station':'1'},body:body===undefined?undefined:JSON.stringify(body)});const v=await r.json();if(!r.ok){if(r.status===401){leased=false;$('#login').hidden=false;$('#workspace').hidden=true}throw Error(v.error||v.detail||r.status);}return v}
async function command(op,extra={}){if(replay&&op!=='stop')throw Error('历史回放中禁止动作；先返回 LIVE');const v=await api('/api/station/'+op,{command_id:crypto.randomUUID(),...extra});notice(op+' 请求已提交，等待控制器结果');return v}
function safe(fn){return async(...args)=>{try{await fn(...args)}catch(e){notice(e.message,true)}}}
on('#signin','onclick',safe(async()=>{await api('/api/login',{token:$('#token').value});$('#token').value='';await initialize()}));
on('#connect','onclick',safe(async()=>{await api('/api/station/lease',{});leased=true;notice('已获取控制权；页面失联超过 10 秒将停止任务并保持')}));
on('#stop','onclick',safe(()=>command('stop')));
document.querySelectorAll('[data-op]').forEach(b=>b.onclick=safe(async()=>{const op=b.dataset.op;if(['enable','disable'].includes(op)&&!confirm(op==='enable'?'使能双臂并保持当前位置。现场承托和实体急停是否就绪？':'失能将移除电机力矩。确认机械臂已可靠承托？'))return;await command(op,op==='start'?{task:$('#task').value,episode_name:$('#episodeName').value,model_profile:$('#modelProfile').value}:op==='resume'?{instruction:$('#task').value!==state.task?.metadata?.task?$('#task').value:null}:{});if(op==='disconnect')leased=false}));
on('#home','onclick',safe(async()=>{const operation=await command('home-preview',{side:$('#side').value,opens_grippers:$('#openGrippers').checked});let value;do{await new Promise(r=>setTimeout(r,300));value=await api('/api/operations/'+operation.id)}while(['queued','running'].includes(value.status));if(value.status!=='completed')throw Error(value.error);homePlan=value.result;$('#homePlan').textContent=JSON.stringify({side:homePlan.side,duration_s:homePlan.duration_s,opens_grippers:homePlan.opens_grippers,gripper_timing:homePlan.gripper_timing,steps:homePlan.steps,collision_checked:false,targets:homePlan.targets},null,2);drawJointPlan(homePlan);$('#homeDialog').showModal()}));
on('#cancelHome','onclick',safe(async()=>{await command('home-cancel');$('#homeDialog').close()}));
on('#confirmHome','onclick',safe(async()=>{await command('home-confirm',{plan_id:homePlan.plan_id});$('#homeDialog').close()}));
$('#homeDialog')?.addEventListener('cancel',safe(async()=>{await command('home-cancel')}));
on('#live','onclick',()=>{replay=false;record=null;history=[];planned={};$('#replayInfo').textContent='LIVE · 当前实测反馈';$('#events').replaceChildren();renderState(state)});
function renderState(s){const observed=s.observed_monotonic_s??0;if(observed<lastStateTime)return;lastStateTime=observed;state=s;if(!archive&&s.task?.rollout_started_monotonic_s!=null){beginRollout(s.task.id,s.task.rollout_started_monotonic_s);rolloutClosed=['finished','failed','aborted'].includes(s.task.status)}$('#mode').textContent=s.demo?'DEMO · 不连接硬件':replay?'历史回放':'LIVE';const h=s.hardware;$('#hardware').textContent=`${h.status||'UNKNOWN'}${h.stopped?' · 停止锁存':''}${h.feedback_stale?' · 反馈陈旧':''}`;if(!archive)$('#recording').textContent=s.media?.recording?'● 正在录像':s.media?.online?'相机在线':'相机未启动';tx('#taskStatus',s.task?.id?`${s.task.id}\n${s.task.status}${s.task.summary?' · 下发 '+s.task.summary.dispatched_commands+' 次':''}`:'暂无任务');if(!archive)$('#ages').textContent=Object.entries(s.media?.cameras||{}).map(([n,v])=>`${n}: ${(v.age_s*1000).toFixed(0)} ms`).join(' / ')||'等待相机帧';if(!replay&&(!rollout||(!rolloutClosed&&s.task?.id===rollout&&h.active_run_id===rollout))){history.push({state:h,monotonic_s:s.observed_monotonic_s||performance.now()/1000});history=history.slice(-1200);draw(history);joints(h)}document.querySelectorAll('[data-op],#home,#confirmHome').forEach(b=>b.disabled=!!s.demo||replay||!leased);const active=['starting','running','pausing','paused','resuming','finishing'].includes(s.task?.status);if(leased&&!replay&&!s.demo){document.querySelectorAll('[data-op]').forEach(b=>{const op=b.dataset.op;if(op==='pause'){b.disabled=s.task?.status!=='running'||s.task?.rollout_started_monotonic_s==null;b.hidden=s.task?.status==='paused'}if(op==='resume'){b.disabled=s.task?.status!=='paused';b.hidden=s.task?.status!=='paused'}if(op==='finish')b.disabled=!active;if(op==='enable')b.disabled=h.status!=='OFF';if(['start'].includes(op))b.disabled=active||h.status!=='READY'||h.stopped||h.feedback_stale||s.media?.recording;if(['disable','reset-stop'].includes(op))b.disabled=active||['OFF','UNKNOWN'].includes(h.status);if(op==='cameras')b.disabled=s.media?.online;if(op==='cameras-disconnect')b.disabled=active||s.media?.recording||(!s.media?.online&&!s.media?.error);if(op==='record-start')b.disabled=active||s.media?.recording;if(op==='record-stop')b.disabled=active||!s.media?.recording});if($('#home'))$('#home').disabled=active||h.status!=='READY'||h.stopped||h.feedback_stale}renderTask(s);if(s.errors?.length)notice(s.errors.join(' · '),true)}
function joints(h){$('#joints').textContent=Object.entries(h.arms||{}).map(([n,a])=>`${n}: q [${a.position.slice(0,6).map(v=>v.toFixed(3)).join(', ')}] rad · gripper ${a.position[6].toFixed(3)}`).join(' | ')}
function draw(points){plotMotion(points,planned)}
function drawJointPlan(p){const c=$('#homeCanvas'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);const points=p.segments.flatMap(s=>s.positions);for(const arm of (p.active_sides||[p.side]))for(let j=0;j<6;j++){ctx.setLineDash(arm==='right'?[4,3]:[]);ctx.strokeStyle=['#94dfc8','#e8b678','#9dbcf0','#dd9cea','#ed8b8b','#b9d983'][j];ctx.beginPath();points.forEach((v,i)=>{const x=i/(points.length-1||1)*600,y=85-v[(arm==='left'?0:7)+j]*25;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()}ctx.setLineDash([])}
function addEvent(item){if(item.kind==='state')return;const row=item.record||item;if(!archive&&rollout){const id=item.run_id||row.run_id;if(id!==rollout)return;if(item.kind==='control'&&(row.monotonic_s||0)<rolloutStart)return;}if(row.planned_tcp)planned=row.planned_tcp;const allowed=['ToolCall','ToolResult','ToolExecution','AssistantText','ModelRequest','ErrorEvent','SessionEnd'];if(item.kind==='model'&&!allowed.includes(row.type))return;const el=document.createElement('article');el.className='event'+(row.success===false||row.error||item.status==='failed'?' failed':'');const title=document.createElement('h3');title.textContent=[row.tool_name||row.event||row.type||item.kind,row.phase||item.status||''].join(' · ');const clock=document.createElement('time');clock.textContent=new Date((row.timestamp||item.time||Date.now()/1000)*1000).toLocaleTimeString();const details=document.createElement('details'),label=document.createElement('summary'),pre=document.createElement('pre');label.textContent=row.text?row.text.slice(0,160):'参数与回执';pre.textContent=JSON.stringify(row,null,2).slice(0,12000);details.append(label,pre);el.append(clock,title);if(row.text){const text=document.createElement('p');text.textContent=row.text;el.append(text)}el.append(details);const list=$('#events');list.querySelector('.empty-events')?.remove();list.append(el);while(list.children.length>300){const first=list.firstChild;const height=first.getBoundingClientRect().height;first.remove();list.scrollTop=Math.max(0,list.scrollTop-height)}if(follow)list.scrollTop=list.scrollHeight}
async function refresh(){if(!$('#runs'))return;const list=await api('/api/runs');$('#runs').replaceChildren(new Option('选择运行',''));for(const run of list){const note=run.summary?(run.summary.agent_error||run.summary.supervisor_error?'失败 / 可查看原因':run.summary.execution_blocked?'执行受阻':run.summary.task_success===true?'成功':'结果待查看'):'运行中';$('#runs').add(new Option(`${run.metadata?.display_name||run.id} · attempt ${run.metadata?.attempt||1} · ${note}`,run.id))}if(selected)$('#runs').value=selected}
on('#refresh','onclick',safe(refresh));
on('#replay','onclick',safe(async()=>{selected=$('#runs').value;if(!selected)return;playbackUrls=null;replayIndex=null;notice('正在读取录像索引与轨迹…');record=await api(`/api/runs/${selected}/data`);replayIndex=buildReplayIndex(record);replay=true;loadPlayback(selected);history=[];planned={};$('#recording').textContent=record.frames.length?'历史录像':'无连续录像';$('#ages').textContent='历史帧索引 · '+record.frames.length+' 帧';$('#events').replaceChildren();record.model.forEach(row=>addEvent({kind:'model',record:row}));record.control.forEach(row=>addEvent({kind:'control',record:row}));const list=await api('/api/runs');const r=list.find(r=>r.id===selected);if($('#continueSelected'))$('#continueSelected').hidden=!r?.can_continue;if(r?.metadata){$('#editName').value=r.metadata.name;$('#editDescription').value=r.metadata.task;$('#editPreview').textContent=r.metadata.display_name}resetConversation();await updateConversation(selected,api);$('#summary').textContent=r.summary?JSON.stringify(r.summary,null,2):'尚无总结';if($('#modelHealth')){const e=r.summary?.agent_error||r.summary?.supervisor_error;$('#modelHealth').hidden=!e;$('#modelHealth').textContent=e?'此任务已退出 · '+briefFailure(e):'';$('#modelHealth').className='model-health error'}$('#downloads').replaceChildren();for(const x of record.exports||[]){const a=document.createElement('a');a.href=x.url;a.textContent=x.name;a.target='_blank';$('#downloads').append(a)}for(const n of ['head','left_wrist','right_wrist'])if(record.frames.length){const a=document.createElement('a');a.href=`/api/runs/${selected}/file/video/${n}.mp4`;a.textContent=n+' MP4';a.target='_blank';$('#downloads').append(a)}$('#snapshots').replaceChildren();for(const path of record.snapshots.slice(0,20)){const img=document.createElement('img');img.src=`/api/runs/${selected}/file/${path}`;img.alt='模型观察快照';$('#snapshots').append(img)}await seek();renderState(state);notice('运行记录已加载；视频按需缓冲')}));
function seekVideo(video,seconds){
 video.dataset.seekSeconds=String(seconds);
 if(video.readyState>=1){
  const limit=Number.isFinite(video.duration)?Math.max(0,video.duration-1/30):seconds;
  video.currentTime=Math.max(0,Math.min(seconds,limit));
 }
}
async function seek(){
 if(!record||!replayIndex)return;
 const ratio=Number($('#cursor').value)/1000,points=replayIndex.telemetry;
 const position=replayPosition(replayIndex,ratio),time=position.time,end=position.telemetryIndex;
 draw(points.slice(0,end+1));if(end>=0)joints(points[end].state);
 $('#replayInfo').textContent=`历史回放 ${selected} · ${Math.round(ratio*100)}% · ${points.length} 条反馈记录。视频使用帧时间索引。`;
 if(record.model.length&&record.frames.length){
  const f=record.frames[0],wall=time+f.received_unix_s-f.received_monotonic_s;
  setConversationTime(wall);$('#events').replaceChildren();
  record.model.filter(r=>r.timestamp<=wall).slice(-150).forEach(row=>addEvent({kind:'model',record:row}));
 }
 if(record.frames.length&&playbackUrls)for(const name of ['head','left_wrist','right_wrist']){
  let video=document.querySelector('video[data-camera="'+name+'"]');
  if(!video){
   video=document.createElement('video');video.dataset.camera=name;video.muted=true;video.controls=true;video.preload='metadata';
   video.addEventListener('loadedmetadata',()=>seekVideo(video,Number(video.dataset.seekSeconds||0)));
   video.addEventListener('error',()=>notice('录像解码或加载失败：'+name+'；请检查浏览器视频支持及连接',true));
   $('#'+name).replaceWith(video);video.id=name;
  }
  if(video.dataset.run!==selected){video.dataset.run=selected;video.src=playbackUrls[name]}
  const frame=position.frames[name];if(frame)seekVideo(video,frame.video_frame_index/30);
 }
}
on('#cursor','oninput',safe(seek));
on('#export','onclick',safe(async()=>{const run=$('#runs').value;if(!run)throw Error('先选择已结束的运行');const body={mode:$('#exportMode').value};for(const [id,key] of [['from','start'],['to','end']])if($('#'+id).value)body[key]=Number($('#'+id).value);await api(`/api/runs/${run}/exports`,body);notice('后台合成已开始，可关闭浏览器')}));
async function poll(){try{const data=await api('/api/events?after='+cursor);if(data.gap)notice('实时事件缓存存在缺口，可从运行记录查看完整证据',true);cursor=data.cursor;for(const event of data.events){if(event.kind==='state'){renderState(event.state)}else{if(!archive&&event.kind==='rollout_started')beginRollout(event.run_id,event.started_monotonic_s);if(!replay)addEvent(event);if(event.kind==='operation'&&event.status==='failed')notice(event.error,true);if(event.kind==='operation'&&event.status==='completed')notice(event.operation+' 已完成；以当前反馈状态为准');if(event.kind==='export'&&event.status==='failed')notice('导出失败：'+event.error,true);if(event.kind==='export'&&event.status==='completed'){const a=document.createElement('a');a.href=event.url;a.textContent='下载合成视频';$('#downloads')?.append(a)}}}}catch(e){notice('连接中断：'+e.message,true)}setTimeout(poll,250)}
async function initialize(){$('#login').hidden=true;$('#workspace').hidden=false;renderState(await api('/api/station/state'));if(state.default_task&&$('#task'))$('#task').value=state.default_task;await refresh();const resumeId=new URLSearchParams(location.search).get('continue');if(resumeId&&!archive){continuationChoice=(await api('/api/runs')).find(r=>r.id===resumeId&&r.can_continue)||null;renderTask(state)}if(!polling){polling=true;poll()}}
setInterval(async()=>{if(leased)try{await api('/api/station/lease',{})}catch(e){leased=false;notice('控制权失效：'+e.message,true)}},2000);
setInterval(()=>{if(replay)return;if(!state.media?.online){for(const n of ['head','left_wrist','right_wrist'])$('#'+n)?.removeAttribute('src');return;}for(const n of ['head','left_wrist','right_wrist']){let img=$('#'+n);if(img.tagName==='VIDEO'){const replacement=document.createElement('img');replacement.id=n;replacement.alt=n;img.replaceWith(replacement);img=replacement}img.src='/api/cameras/'+n+'.jpg?t='+Date.now()}},100);
api('/api/station/state').then(()=>initialize()).catch(()=>{});

on('#follow','onclick',()=>{follow=!follow;$('#follow').setAttribute('aria-pressed',String(follow));$('#follow').textContent=follow?'跟随最新':'恢复跟随';if(follow)$('#events').scrollTop=$('#events').scrollHeight});
$('#events').addEventListener('scroll',()=>{const e=$('#events');follow=e.scrollHeight-e.scrollTop-e.clientHeight<35;if($('#follow')){$('#follow').setAttribute('aria-pressed',String(follow));$('#follow').textContent=follow?'跟随最新':'恢复跟随'}});
document.querySelector('[data-nav="'+(archive?'history':'live')+'"]')?.classList.add('active');


function beginRollout(id,start){if(rollout===id||(rolloutStart!==null&&start<rolloutStart))return;rollout=id;resetConversation();rolloutStart=start;rolloutClosed=false;history=[];planned={};$('#events').replaceChildren();tx('#joints','');follow=true;tx('#viewScope','Rollout · '+id);draw(history)}

function renderTask(s){
 renderModelHealth(s);
 const status=s.task?.status, active=['starting','running','pausing','paused','resuming','finishing'].includes(status);
 const labels={starting:'启动中',running:'运行中',pausing:'暂停中 · 等待已接收的模型请求 / 当前动作结束，后续动作已阻断',paused:'已暂停 · 电机保持；继续前重新观察。暂停计入任务时限，超时将结束。',resuming:'恢复中 · 正在确认调度门控',finishing:'结束中',finished:'已结束',failed:'失败',aborted:'已中止'};
 if($('#taskStatus'))$('#taskStatus').textContent=(s.task?.metadata?.display_name||s.task?.id||'暂无任务')+'\n'+(labels[status]||'');
 if($('#pauseStatus')){$('#pauseStatus').hidden=!['pausing','paused','resuming'].includes(status);$('#pauseStatus').textContent=labels[status]||''}
 if($('#modelProfile')){if(!$('#modelProfile').options.length)for(const m of s.models||[])$('#modelProfile').add(new Option(m.label+(!m.configured?' · 未配置凭据':''),m.id));$('#modelProfile').disabled=active;$('#episodeName').disabled=active;$('#task').readOnly=active&&status!=='paused';namePreview()}
}
function namePreview(){if(!$('#namePreview'))return;const m=state.models?.find(m=>m.id===$('#modelProfile').value);const d=new Date(),pad=n=>String(n).padStart(2,'0');const t=d.getFullYear()+pad(d.getMonth()+1)+pad(d.getDate())+'-'+pad(d.getHours())+pad(d.getMinutes())+pad(d.getSeconds());$('#namePreview').textContent=[t,$('#episodeName').value,m?.model||'',state.agent_backend||'codex'].join('--')}
on('#episodeName','oninput',namePreview);on('#modelProfile','onchange',namePreview);
on('#saveMetadata','onclick',safe(async()=>{if(!selected)throw Error('先打开一个 episode');const meta=await api(`/api/runs/${selected}/metadata`,{name:$('#editName').value,description:$('#editDescription').value});$('#editPreview').textContent=meta.display_name;await refresh();notice('名称与说明已保存；原始模型输入保持可追溯')}));
setInterval(()=>{const run=archive?selected:state.task?.id;if(run&&!$('#workspace').hidden)updateConversation(run,api).catch(e=>notice('对话读取失败：'+e.message,true))},2000);

setInterval(async()=>{if(!archive||$('#workspace').hidden)return;try{const jobs=await api('/api/exports');const running=jobs.find(j=>j.status==='running');if(running)notice('视频导出 '+running.mode+' · '+running.percent+'%')}catch{}},2000);

async function loadPlayback(run){try{const p=await api(`/api/runs/${run}/playback`);if(selected!==run)return;if(p.status==='ready'){playbackUrls=p.urls;await seek();notice('浏览器录像已就绪')}else if(['queued','encoding','waiting_for_finalization'].includes(p.status)){notice('后台正在转换三路 H.264 回放副本（首次打开可能需要几分钟）；完成后自动显示，原始录像保留');setTimeout(()=>loadPlayback(run),2000)}else notice('录像：'+(p.error||p.status),true)}catch(e){notice(e.message,true)}}

function renderModelHealth(s){
 if(archive)return;
 const task=s.task||{},p=task.provider,h=$('#modelHealth');
 const terminal=['failed','aborted'].includes(task.status),error=task.summary?.agent_error||task.summary?.supervisor_error;
 let text='',severity='';
 if(terminal){text='任务已退出 · '+briefFailure(error||task.summary?.termination_reason||task.status)+'。原始记录已保留；可创建关联续接，不会自动重新执行旧动作。';severity='error'}
 else if(p?.status==='waiting_retry'){text=`上游请求失败 · ${p.http_status?'HTTP '+p.http_status:p.error} · 第 ${p.attempt} 次尝试。会话保留，等待人工重试；当前无新动作。等待计入任务总时限。`;severity='error'}
 else if(p?.status==='requesting'){text=`等待模型响应 · 已等待 ${Math.floor(p.elapsed_s)} 秒 · 第 ${p.attempt} 次尝试`+(p.slow?'。响应较慢；尚不能判定为上游故障。':'');severity=p.slow?'warning':''}
 else if(task.activity?.status==='tool_running'){text='工具执行中 · '+(task.activity.name||'native tool')+' · 已等待 '+Math.max(0,Math.floor(Date.now()/1000-task.activity.started_at))+' 秒'}
 else if(p?.status==='failed'||p?.status==='disconnected'){text='模型连接异常 · '+p.error+'。等待会话收尾，完成后可续接。';severity='error'}
 if(h){h.hidden=!text;h.textContent=text;h.className='model-health '+severity}
 const retry=$('#retryProvider');retry.hidden=p?.status!=='waiting_retry'||terminal;retry.disabled=!leased||s.demo||task.status!=='running'||p?.age_s>3||s.hardware?.stopped;
 const source=continuationChoice||(task.can_continue?task:null),active=['starting','running','pausing','paused','resuming','finishing'].includes(task.status);
 const cont=$('#continueTask');cont.hidden=!source;cont.disabled=!leased||s.demo||active||s.hardware?.status!=='READY'||s.hardware?.stopped||s.hardware?.feedback_stale||!s.media?.online;
 $('#continuationSource').textContent=source?'续接来源：'+(source.metadata?.display_name||source.id)+'。保留历史，先重新观察；不自动 Home。'+(s.hardware?.stopped?' 请核对现场后先复位停止。':''):'';
}
on('#retryProvider','onclick',safe(async()=>{const p=state.task.provider;await command('retry-provider',{request_id:p.request_id,attempt:p.attempt})}));
on('#continueTask','onclick',safe(async()=>{const source=continuationChoice||state.task;await command('continue-task',{run_id:source.id});continuationChoice=null}));
on('#continueSelected','onclick',()=>{if(selected)window.open('/?continue='+encodeURIComponent(selected),'_blank','noopener')});

function briefFailure(error){
 const text=String(error||'未知原因');
 if(/503|overloaded/i.test(text))return 'HTTP 503 · 上游模型服务过载或不可用';
 if(/429/.test(text))return 'HTTP 429 · 上游请求限流';
 if(/401|403/.test(text))return '模型服务认证或权限失败 · 请检查配置';
 if(/timeout|timed out/i.test(text))return '等待超时 · 会话已退出';
 return text.length>240?text.slice(0,240)+'…（完整原因见运行总结）':text;
}
