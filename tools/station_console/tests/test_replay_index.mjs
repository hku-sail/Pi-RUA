import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
const source=readFileSync(new URL('../station_console/static/replay-index.js',import.meta.url),'utf8');
const {buildReplayIndex,replayPosition,indexAtOrBefore}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
// Reproduce the older browser environment rather than relying on a recent Node API.
Array.prototype.findLastIndex=undefined;
Array.prototype.at=undefined;
assert.equal(indexAtOrBefore([],1),-1);
assert.equal(indexAtOrBefore([{monotonic_s:2},{monotonic_s:2},{monotonic_s:4}],2),1);
const empty=buildReplayIndex({});assert.equal(replayPosition(empty,1).telemetryIndex,-1);
const unordered=buildReplayIndex({telemetry:[{monotonic_s:4},{monotonic_s:2}],frames:[]});
assert.equal(replayPosition(unordered,0).telemetryIndex,0);
const frames=Array.from({length:152471},(_,i)=>({camera:['head','left_wrist','right_wrist'][i%3],received_monotonic_s:100+Math.floor(i/3)/30,video_frame_index:Math.floor(i/3)}));
const telemetry=Array.from({length:15438},(_,i)=>({monotonic_s:100+i*.1,state:{}}));
const t=performance.now(),index=buildReplayIndex({frames,telemetry});
for(let i=0;i<=1000;i++){
 const pos=replayPosition(index,i/1000);
 assert.ok(pos.telemetryIndex>=0);
 for(const frame of Object.values(pos.frames))if(frame)assert.ok(frame.received_monotonic_s<=pos.time);
}
assert.equal(replayPosition(index,1).telemetryIndex,telemetry.length-1);
let reads=0;const rows=new Proxy(index.cameras.head,{get(target,key){if(/^\d+$/.test(String(key)))reads++;return target[key]}});
indexAtOrBefore(rows,200,'received_monotonic_s');assert.ok(reads<=17);
console.log(JSON.stringify({passed:true,legacy_array_methods_absent:true,frames:frames.length,telemetry:telemetry.length,seek_checks:1001,binary_search_reads:reads,elapsed_ms:Math.round(performance.now()-t)}));
