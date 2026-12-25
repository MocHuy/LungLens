import { afterEach, describe, expect, it, vi } from 'vitest';
import { getInferenceInput, getInferenceModels, getKaggleAvailability, getKaggleCaseIdentity, getCustomCtIdentity, getCustomCachedJob, inferCustomKaggleMask, inferKaggleMask, inferMask } from '../core/inference';
import { serializeNifti1, parseCtNiftiBuffer, parseMaskNiftiBuffer } from '../core/nifti';
import { checkGeometryCompatibility } from '../core/geometry';
import type { Affine4x4 } from '../types';
import pako from 'pako';

const shape: [number, number, number] = [2, 2, 2];
const affine: Affine4x4 = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
const bytes = serializeNifti1(new Float32Array([-1000,-500,10,10,-300,12,50,200]), shape, affine);
const ct = parseCtNiftiBuffer(bytes, 'test.nii');
const model = { id: 'do-student', label: 'DO Student', available: true };

afterEach(() => vi.unstubAllGlobals());
describe('local inference transport', () => {
  it('prefers original CT file without serializing it', () => {
    const file = new File([bytes], 'test.nii');
    expect(getInferenceInput({...ct, rawFile: file})).toBe(file);
  });
  it('retains honest model availability from catalog', async () => {
    const models = [{ ...model, available: false, reason: 'No checkpoint' }];
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ models }))));
    expect((await getInferenceModels()).models).toEqual(models);
    await expect(inferMask(ct, models[0])).rejects.toThrow('No checkpoint');
    expect(fetch).toHaveBeenCalledTimes(1);
  });
  it('posts only CT bytes and yields a valid same-grid mask file', async () => {
    const raw = serializeNifti1(new Uint8Array([0,1,0,0,1,0,0,0]), shape, affine);
    const gz = pako.gzip(new Uint8Array(raw));
    const mock = vi.fn().mockResolvedValue(new Response(gz, { headers: { 'Content-Type':'application/gzip' } }));
    vi.stubGlobal('fetch', mock);
    const result = await inferMask(ct, model);
    expect(result.name).toBe('do-student-test.nii.gz');
    const [url, init] = mock.mock.calls[0];
    expect(url).toBe('/api/inference/do-student');
    expect(init.method).toBe('POST');
    const uploaded = parseCtNiftiBuffer(await init.body.arrayBuffer(), 'uploaded.nii');
    expect(uploaded.header.shape).toEqual(shape);
    const mask = parseMaskNiftiBuffer(await result.arrayBuffer(), result.name, 'prediction', 'pred');
    expect(mask.classification.kind).toBe('binary');
    expect(checkGeometryCompatibility(ct.header, mask.header, ct.fileName, result.name).valid).toBe(true);
  });
  it('does not mistake a model failure for a mask', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({error:'CUDA unavailable'}), {status:503})));
    await expect(inferMask(ct, model)).rejects.toThrow('CUDA unavailable');
  });
});


describe('registered Kaggle inference', () => {
  const namedCt = parseCtNiftiBuffer(bytes, 'lung_016.nii');
  const remoteModel = { ...model, mode: 'kaggle' as const };
  async function registration() {
    const buf = await crypto.subtle.digest('SHA-256', bytes);
    return {caseId:'lung_016', ctSha256:Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('')};
  }
  it('rejects an unknown or same-named altered CT without fetching anything', async () => {
    const known = await registration();
    const mock = vi.fn(); vi.stubGlobal('fetch', mock);
    await expect(getKaggleCaseIdentity(ct, [known])).rejects.toThrow('đăng ký');
    const altered = bytes.slice(0); new Uint8Array(altered)[altered.byteLength-1] ^= 1;
    const renamed = parseCtNiftiBuffer(altered, 'lung_016.nii');
    await expect(getKaggleCaseIdentity(renamed, [known])).rejects.toThrow('SHA-256');
    expect(mock).not.toHaveBeenCalled();
  });
  it('accepts gzip or raw NIfTI for identical registered native bytes', async () => {
    const known = await registration();
    expect(await getKaggleCaseIdentity(namedCt, [known])).toEqual(known);
    const gz = pako.gzip(new Uint8Array(bytes));
    const zipped = parseCtNiftiBuffer(gz.buffer, 'lung_016.nii.gz');
    expect(await getKaggleCaseIdentity(zipped, [known])).toEqual(known);
    const released = {...zipped, niftiBuffer:undefined, rawFile:new File([gz], 'lung_016.nii.gz')};
    expect(await getKaggleCaseIdentity(released, [known])).toEqual(known);
    const rawOnly = {...namedCt, niftiBuffer:undefined, rawFile:new File([bytes], 'lung_016.nii')};
    expect(await getKaggleCaseIdentity(rawOnly, [known])).toEqual(known);
  });
  it('submits only approved identity, polls and fetches a verified result from fixed route', async () => {
    const known = await registration();
    const mask = pako.gzip(new Uint8Array(serializeNifti1(new Uint8Array(8), shape, affine)));
    const mock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({jobId:'job_1',status:'queued'})))
      .mockResolvedValueOnce(new Response(JSON.stringify({jobId:'job_1',status:'running'})))
      .mockResolvedValueOnce(new Response(JSON.stringify({jobId:'job_1',status:'succeeded',...known,maskUrl:'https://untrusted.example.com'})))
      .mockResolvedValueOnce(new Response(mask));
    vi.stubGlobal('fetch', mock);
    const onStatus = vi.fn();
    const warmSessionId = 'a'.repeat(32);
    const file = await inferKaggleMask(namedCt, remoteModel, known, {onStatus, pollIntervalMs:0,warmSessionId});
    expect(mock.mock.calls[0][0]).toBe('/api/inference/do-student/jobs');
    expect(JSON.parse(mock.mock.calls[0][1].body)).toEqual({...known, executionMode:'warm',sessionId:warmSessionId,geometry:{shape,affine}});
    expect(mock.mock.calls[3][0]).toBe('/api/inference/jobs/job_1/mask');
    expect(onStatus.mock.calls.map(call => call[0].status)).toEqual(['queued','running','succeeded']);
    expect(file.name).toBe('do-student-lung_016.nii.gz');
  });
  it('refuses bytes that do not match the audited prediction digest', async () => {
    const known = await registration();
    const mask = pako.gzip(new Uint8Array(serializeNifti1(new Uint8Array(8), shape, affine)));
    const mock = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({jobId:'j',status:'succeeded',...known,modelId:remoteModel.id,predictionSha256:'a'.repeat(64)})))
      .mockResolvedValueOnce(new Response(mask));
    vi.stubGlobal('fetch',mock);
    await expect(inferKaggleMask(namedCt,remoteModel,known)).rejects.toThrow('Checksum mask');
  });
  it('refuses successful status with incorrect provenance and never downloads it', async () => {
    const known = await registration();
    const mock = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({jobId:'job_1',status:'succeeded',caseId:'lung_015',ctSha256:known.ctSha256})));
    vi.stubGlobal('fetch', mock);
    await expect(inferKaggleMask(namedCt, remoteModel, known)).rejects.toThrow('đúng ca');
    expect(mock).toHaveBeenCalledTimes(1);
  });
});


describe('Kaggle variant-specific verified cache', () => {
  const namedCt = parseCtNiftiBuffer(bytes, 'lung_016.nii');
  const remote = { ...model, mode: 'kaggle' as const, gpuAvailable: false, family: 'DO', variant:'Base' };
  const lcg = { ...remote, id: 'do-student-lcg', label: 'DO Student + LCG', variant: 'LCG' };
  async function registration() {
    const buf = await crypto.subtle.digest('SHA-256', bytes);
    return {caseId:'lung_016', ctSha256:Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join(''), cachedModels:['do-student']};
  }
  it('permits only a registered cached model when remote GPU is unavailable', async () => {
    const known = await registration();
    expect(getKaggleAvailability(remote, known)).toMatchObject({enabled:true,cached:true});
    expect(getKaggleAvailability(lcg, known)).toMatchObject({enabled:false,cached:false});
    expect(getKaggleAvailability({...lcg, gpuAvailable:true}, known)).toMatchObject({enabled:true,cached:false});
    const legacy = {...known, cachedModels:undefined, cached:true};
    expect(getKaggleAvailability(remote, legacy)).toMatchObject({enabled:true,cached:true});
    expect(getKaggleAvailability(lcg, legacy)).toMatchObject({enabled:false,cached:false});
    const mock = vi.fn(); vi.stubGlobal('fetch', mock);
    await expect(inferKaggleMask(namedCt, lcg, known)).rejects.toThrow('GPU chưa sẵn sàng');
    expect(mock).not.toHaveBeenCalled();
  });
  it('cache-only requests obtain existing result without polling or launching another GPU job', async () => {
    const known = await registration();
    const mask = pako.gzip(new Uint8Array(serializeNifti1(new Uint8Array(8), shape, affine)));
    const mock = vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({jobId:'cached_1', status:'succeeded', modelId:remote.id, cached:true, caseId:known.caseId, ctSha256:known.ctSha256}))).mockResolvedValueOnce(new Response(mask));
    vi.stubGlobal('fetch', mock);
    const file = await inferKaggleMask(namedCt, remote, known);
    expect(mock.mock.calls[0][0]).toBe('/api/inference/do-student/jobs');
    expect(JSON.parse(mock.mock.calls[0][1].body)).toEqual({caseId:known.caseId,ctSha256:known.ctSha256,cacheOnly:true,geometry:{shape,affine}});
    expect(mock).toHaveBeenCalledTimes(2);
    expect(mock.mock.calls[1][0]).toBe('/api/inference/jobs/cached_1/mask');
    expect(file.name).toBe('do-student-lung_016.nii.gz');
  });
  it('refuses stale cache and wrong-model provenance without retrieving a mask', async () => {
    const known = await registration();
    const queued = vi.fn().mockResolvedValue(new Response(JSON.stringify({jobId:'unexpected',status:'queued'})));
    vi.stubGlobal('fetch', queued);
    await expect(inferKaggleMask(namedCt, remote, known)).rejects.toThrow('Mask đã lưu');
    expect(queued).toHaveBeenCalledTimes(1);
    const wrong = vi.fn().mockResolvedValue(new Response(JSON.stringify({jobId:'cached_1',status:'succeeded',modelId:lcg.id,cached:true,caseId:known.caseId,ctSha256:known.ctSha256})));
    vi.stubGlobal('fetch', wrong);
    await expect(inferKaggleMask(namedCt, remote, known)).rejects.toThrow('đúng ca');
    expect(wrong).toHaveBeenCalledTimes(1);
  });
});


describe('consented private custom CT inference', () => {
  const ctFile = new File([bytes], 'my-volume.nii');
  const localCt = {...parseCtNiftiBuffer(bytes, ctFile.name), rawFile:ctFile};
  const custom = {available:true,cacheAvailable:true,maxBytes:1024*1024};
  const model = {id:'do-student',label:'DO Student',mode:'kaggle' as const,available:true,gpuAvailable:true};
  const mask = pako.gzip(new Uint8Array(serializeNifti1(new Uint8Array(8), shape, affine)));
  it('hashes local CT with exact gzip identity, blocks unsupported/oversize input', async () => {
    const id = await getCustomCtIdentity(localCt, custom);
    expect(id.caseId).toBe(`custom-${id.ctSha256.slice(0,24)}`);
    expect(id.encoding).toBe('nii');
    const gz = pako.gzip(new Uint8Array(bytes));
    const zippedFile = new File([gz], 'my-volume.nii.gz');
    const zippedCt = {...parseCtNiftiBuffer(gz.buffer,zippedFile.name),rawFile:zippedFile};
    const zipped = await getCustomCtIdentity(zippedCt,custom);
    expect(zipped.ctSha256).toBe(id.ctSha256);
    expect(zipped.encoding).toBe('nii.gz');
    await expect(getCustomCtIdentity(localCt,{available:false,reason:'Chưa kết nối Drive'})).rejects.toThrow('Chưa kết nối Drive');
    await expect(getCustomCtIdentity(localCt,{...custom,maxBytes:12})).rejects.toThrow('dung lượng');
  });
  it('requires exact per-file/model consent and configured GPU before uploading', async () => {
    const id = await getCustomCtIdentity(localCt,custom);
    const mock = vi.fn();vi.stubGlobal('fetch',mock);
    await expect(inferCustomKaggleMask(localCt,model,custom,id)).rejects.toThrow('xác nhận');
    await expect(inferCustomKaggleMask(localCt,model,custom,id,{consent:{ctSha256:id.ctSha256,modelId:'so-student'}})).rejects.toThrow('xác nhận');
    await expect(inferCustomKaggleMask(localCt,{...model,gpuAvailable:false},custom,id,{consent:{ctSha256:id.ctSha256,modelId:model.id}})).rejects.toThrow('chưa sẵn sàng');
    expect(mock).not.toHaveBeenCalled();
  });
  it('uploads exactly CT file after consent, polls and fetches matching mask from fixed route', async () => {
    const id = await getCustomCtIdentity(localCt,custom);
    const provenance = {jobId:'custom-job',caseId:id.caseId,modelId:model.id,ctSha256:id.ctSha256};
    const mock=vi.fn().mockResolvedValueOnce(new Response(JSON.stringify({...provenance,status:'queued'}))).mockResolvedValueOnce(new Response(JSON.stringify({...provenance,status:'running'}))).mockResolvedValueOnce(new Response(JSON.stringify({...provenance,status:'succeeded'}))).mockResolvedValueOnce(new Response(mask));
    vi.stubGlobal('fetch',mock);
    const onStage=vi.fn();const onStatus=vi.fn();
    const file=await inferCustomKaggleMask(localCt,model,custom,id,{consent:{ctSha256:id.ctSha256,modelId:model.id},pollIntervalMs:0,onStage,onStatus,warmSessionId:'a'.repeat(32)});
    expect(mock.mock.calls[0][0]).toBe('/api/inference/do-student/custom-jobs');
    expect(mock.mock.calls[0][1].body).toBe(ctFile);
    expect(mock.mock.calls[0][1].headers).toEqual({'Content-Type':'application/octet-stream','X-LungLens-Consent':'private-drive-kaggle','X-CT-Encoding':'nii','X-CT-SHA256':id.ctSha256,'X-Inference-Mode':'warm','X-Warm-Session-ID':'a'.repeat(32)});
    expect(mock.mock.calls[3][0]).toBe('/api/inference/jobs/custom-job/mask');
    expect(onStage.mock.calls).toEqual([['uploading'],['retrieving']]);
    expect(onStatus.mock.calls.map(c=>c[0].status)).toEqual(['queued','running','succeeded']);
    expect(file.name).toBe(`${model.id}-${id.caseId}.nii.gz`);
  });
  it('cache lookup and retrieval use only hash/geometry, work without GPU, no model upload', async () => {
    const id=await getCustomCtIdentity(localCt,custom);
    const job={jobId:'cached-custom',caseId:id.caseId,modelId:model.id,ctSha256:id.ctSha256,status:'succeeded',cached:true};
    const mock=vi.fn().mockResolvedValueOnce(new Response(JSON.stringify(job))).mockResolvedValueOnce(new Response(JSON.stringify(job))).mockResolvedValueOnce(new Response(mask));
    vi.stubGlobal('fetch',mock);
    const hit=await getCustomCachedJob(localCt,model,id);
    expect(hit).toEqual(job);
    expect(JSON.parse(mock.mock.calls[0][1].body)).toEqual({ctSha256:id.ctSha256,geometry:{shape,affine}});
    await inferCustomKaggleMask(localCt,{...model,gpuAvailable:false,available:false},{...custom,available:false},id,{existingJobId:job.jobId});
    expect(mock.mock.calls.map(c=>c[0])).toEqual(['/api/inference/do-student/custom-cache','/api/inference/jobs/cached-custom','/api/inference/jobs/cached-custom/mask']);
  });
  it('rejects mismatched custom provenance before downloading mask', async () => {
    const id=await getCustomCtIdentity(localCt,custom);
    const mock=vi.fn().mockResolvedValue(new Response(JSON.stringify({jobId:'wrong',caseId:id.caseId,modelId:'so-student',ctSha256:id.ctSha256,status:'succeeded'})));
    vi.stubGlobal('fetch',mock);
    await expect(inferCustomKaggleMask(localCt,model,custom,id,{existingJobId:'wrong'})).rejects.toThrow('không khớp');
    expect(mock).toHaveBeenCalledTimes(1);
  });
});
