// Sorted timestamp lookup; deliberately avoids newer Array.findLastIndex / Array.at.
export function indexAtOrBefore(rows, time, key='monotonic_s') {
 let lo=0,hi=rows.length;
 while(lo<hi){const mid=lo+Math.floor((hi-lo)/2);if(rows[mid][key]<=time)lo=mid+1;else hi=mid}
 return lo-1;
}
function ordered(rows,key){
 const result=rows.filter(r=>Number.isFinite(r[key]));
 for(let i=1;i<result.length;i++)if(result[i][key]<result[i-1][key])return result.sort((a,b)=>a[key]-b[key]);
 return result;
}
export function buildReplayIndex(record){
 const telemetry=ordered(Array.isArray(record.telemetry)?record.telemetry:[],'monotonic_s');
 const cameras={head:[],left_wrist:[],right_wrist:[]};let first=Infinity,last=-Infinity;
 for(const frame of (Array.isArray(record.frames)?record.frames:[])){
  if(!Number.isFinite(frame.received_monotonic_s))continue;
  first=Math.min(first,frame.received_monotonic_s);last=Math.max(last,frame.received_monotonic_s);
  if(cameras[frame.camera])cameras[frame.camera].push(frame);
 }
 for(const name of Object.keys(cameras))cameras[name]=ordered(cameras[name],'received_monotonic_s');
 const start=telemetry.length?telemetry[0].monotonic_s:Number.isFinite(first)?first:0;
 const end=telemetry.length?telemetry[telemetry.length-1].monotonic_s:Number.isFinite(last)?last:start;
 return {telemetry,cameras,start,end};
}
export function replayPosition(index,ratio){
 const time=index.start+Math.max(0,Math.min(1,ratio))*(index.end-index.start);
 const telemetryIndex=indexAtOrBefore(index.telemetry,time);
 const frames={};
 for(const name of Object.keys(index.cameras)){
  const rows=index.cameras[name],i=indexAtOrBefore(rows,time,'received_monotonic_s');
  frames[name]=i>=0?rows[i]:null;
 }
 return {time,telemetryIndex,frames};
}
