import {conversationTab} from '/static/trace/views-conversation.js';
const $=s=>document.querySelector(s);
let data=null,role='all',revision=null,current=null,busy=false,follow=true,raw='',atTime=null;
export function resetConversation(){atTime=null;revision=null;data=null;current=null;$('#conversation').replaceChildren()}
function render(){
 const host=$('#conversation'),top=host.scrollTop;
 const opened=[...host.querySelectorAll('details[open]')].map(d=>[d.closest('[data-message-index]')?.dataset.messageIndex,d.querySelector('summary')?.textContent]);
 const holder=document.createElement('div');holder.innerHTML=conversationTab(atTime==null?data:{...data,conversation:{...data.conversation,messages:data.conversation.messages.filter(m=>m.recorded_at!=null&&m.recorded_at<=atTime)}},role);
 // Keep the shared message renderer; station supplies its own compact toolbar/scroll container.
 holder.querySelector('.reader-toolbar-main')?.remove();holder.querySelector('.conversation-index')?.remove();
 holder.querySelectorAll('[data-action="copy-message-link"]').forEach(b=>b.remove());
 host.replaceChildren(...holder.childNodes);
 for(const d of host.querySelectorAll('details'))if(opened.some(([idx,text])=>idx===d.closest('[data-message-index]')?.dataset.messageIndex&&text===d.querySelector('summary')?.textContent))d.open=true;
 host.scrollTop=follow?host.scrollHeight:top;
}
export async function updateConversation(run,api){
 if(busy)return;busy=true;
 try{const next=await api(`/api/runs/${run}/conversation${current===run&&revision?"?revision="+revision:""}`);if(next.unchanged)return;if(current!==run){revision=null;follow=true}current=run;if(next.revision===revision)return;revision=next.revision;data=next;
 const list=$('#requestList'),selected=list.value;list.replaceChildren();for(const ex of next.exchanges||[])list.add(new Option(ex.id+(ex.complete?' · 已返回':' · '+ex.status),ex.id));if([...list.options].some(o=>o.value===selected))list.value=selected;else if(list.options.length)list.selectedIndex=list.options.length-1;
 render();
 }finally{busy=false}
}
$('#conversation').addEventListener('scroll',()=>{const h=$('#conversation');follow=h.scrollHeight-h.scrollTop-h.clientHeight<40});
$('#conversation').addEventListener('click',e=>{const b=e.target.closest('[data-action]');if(b){if(b.dataset.action==='conversation-frame'){const f=data.frames.find(f=>f.index===Number(b.dataset.frame));const gallery=$('#imageGallery');gallery.replaceChildren();const m=data.conversation.messages.find(m=>m.index===Number(b.closest('[data-message-index]')?.dataset.messageIndex));for(const im of m?.images?.length?m.images:f?.cameras||[]){const img=document.createElement('img');img.src=im.url;img.alt=im.label||im.name||'历史图像';gallery.append(img)}$('#imageDialog').showModal()}if(b.dataset.action==='conversation-filter'){role=b.dataset.role;render()}if(b.dataset.action==='expand-messages'||b.dataset.action==='collapse-messages')$('#conversation').querySelectorAll('details').forEach(d=>d.open=b.dataset.action==='expand-messages')}
 const img=e.target.closest('img');if(img&&!b)window.open(img.src,'_blank','noopener');});
$('#showConversation').onclick=()=>{$('#conversation').hidden=false;$('#events').hidden=true};
$('#showEvents').onclick=()=>{$('#conversation').hidden=true;$('#events').hidden=false};
$('#requestDetail').onclick=async()=>{if(!current||!$('#requestList').value)return;$('#requestDialog').showModal();$('#requestContent').textContent='读取中…';try{const r=await fetch(`/api/runs/${current}/conversation/requests/${$('#requestList').value}`);const v=await r.json();if(!r.ok)throw Error(v.detail||v.error);raw=JSON.stringify(v,null,2);$('#requestContent').textContent=raw}catch(e){$('#requestContent').textContent=e.message}};
$('#closeRequest').onclick=()=>$('#requestDialog').close();$('#copyRequest').onclick=()=>navigator.clipboard.writeText(raw);
$('#follow').addEventListener('click',()=>{follow=true;$('#conversation').scrollTop=$('#conversation').scrollHeight});

export function setConversationTime(time){atTime=time;if(data)render()}

$('#closeImages').onclick=()=>$('#imageDialog').close();
