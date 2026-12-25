import {afterEach,describe,expect,it,vi} from 'vitest';
import {describeWarmStatus,getWarmRunGate,getWarmSessionStatus,stopWarmSession,KAGGLE_NOTEBOOK_URL,type WarmSessionStatus} from '../core/warmSession';
const id='a'.repeat(32);
const now=Date.UTC(2027,0,1);const expiresAt=new Date(now+60000).toISOString();
const warm:WarmSessionStatus={enabled:true,status:'ready',ready:true,sessionId:id,expiresAt,loadedModelId:'do-student',prefetchedModelIds:['so-student'],residentModels:{'do-student':'cuda:1','so-student':'cuda:0'}};
afterEach(()=>vi.unstubAllGlobals());
describe('automatically discovered manually started Kaggle warm session',()=>{
 it('requires ready, fresh, non-stopped session and verified model',()=>{
   expect(getWarmRunGate(warm,'so-student',now)).toMatchObject({ready:true,sessionId:id});
   expect(getWarmRunGate(warm,'do-student-lcg',now).ready).toBe(false);
   expect(getWarmRunGate({...warm,status:'loading',ready:false},'so-student',now).ready).toBe(false);
   expect(getWarmRunGate({...warm,status:'stale'},'so-student',now).ready).toBe(false);
   expect(getWarmRunGate({...warm,stopRequested:true},'so-student',now).ready).toBe(false);
   expect(getWarmRunGate(warm,'so-student',now+61000).ready).toBe(false);
   expect(getWarmRunGate(null,'so-student',now).ready).toBe(false);
 });
 it('polls status until manually started notebook is discovered, never POSTs a prepare request',async()=>{
   const waiting={enabled:true,available:true,status:'discovering',ready:false};
   const loading={...warm,status:'loading',ready:false};
   const mock=vi.fn().mockResolvedValueOnce(new Response(JSON.stringify(waiting))).mockResolvedValueOnce(new Response(JSON.stringify(loading))).mockResolvedValueOnce(new Response(JSON.stringify(warm)));
   vi.stubGlobal('fetch',mock);
   const before=await getWarmSessionStatus(); const mid=await getWarmSessionStatus(); const ready=await getWarmSessionStatus();
   expect(describeWarmStatus(before)).toBe('Đang tìm phiên GPU');
   expect(getWarmRunGate(before,'do-student',now).ready).toBe(false);
   expect(getWarmRunGate(mid,'do-student',now).ready).toBe(false);
   expect(getWarmRunGate(ready,'do-student',now)).toMatchObject({ready:true,sessionId:id});
   expect(mock.mock.calls.map(c=>c[0])).toEqual(['/api/inference/warm/status','/api/inference/warm/status','/api/inference/warm/status']);
   expect(mock.mock.calls.every(c=>!c[1].method||c[1].method==='GET')).toBe(true);
   expect(KAGGLE_NOTEBOOK_URL).toBe('https://www.kaggle.com/code/laimochuy/08-lunglens');
 });
 it('requests stop only on explicit call; stale/expired session no longer ready',async()=>{
   const mock=vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({sessionId:id,stopRequested:true}))).mockResolvedValueOnce(new Response(JSON.stringify({...warm,status:'stopped',ready:false})));
   vi.stubGlobal('fetch',mock);
   await stopWarmSession(); const stopped=await getWarmSessionStatus();
   expect(mock.mock.calls[0][0]).toBe('/api/inference/warm/stop');
   expect(mock.mock.calls[0][1].headers['X-LungLens-Consent']).toBe('stop-private-warm-session');
   expect(describeWarmStatus(stopped)).toBe('Đã dừng');
   expect(getWarmRunGate(stopped,'do-student',now).ready).toBe(false);
   expect(describeWarmStatus({...warm,status:'expired'})).toBe('Hết hạn');
 });
});
