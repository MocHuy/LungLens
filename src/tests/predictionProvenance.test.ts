import { describe, it, expect } from 'vitest';
import { createSyntheticDemoCase } from '../core/syntheticFixtures';
import type { PredictionLayer, PredictionProvenance } from '../types';
import { getResultProvenance, type InferenceModel } from '../core/inference';
import { getVerifiedStudent, groupComparablePredictions, mergePredictionLayer, predictionSourceLabel } from '../core/predictionProvenance';

const fixture = createSyntheticDemoCase().predictions[0];
const sha = (digit: string) => digit.repeat(64);
function pred(id: string, modelId: string, cache: string): PredictionLayer {
  return { ...fixture, id, label: modelId, labelSource: 'metadata', isSynthetic: false,
    provenance: {source:'verified-kaggle', modelId, jobId:'job-'+id, caseId:'lung_014',
      ctSha256:sha('a'), cacheKey:sha(cache), predictionSha256:sha('b')} };
}
describe('verified prediction provenance and comparison', () => {
  it('keeps exactly one layer for the same pinned CT/model/cache identity', () => {
    const original = pred('old', 'do-student', '1');
    const reloaded = pred('new', 'do-student', '1');
    const merged = mergePredictionLayer([original], reloaded);
    expect(merged.predictions).toHaveLength(1);
    expect(merged.predictionId).toBe('old');
    expect(merged.predictions[0].provenance).toEqual(reloaded.provenance);
  });
  it('does not merge different checkpoint identities or a manually renamed file', () => {
    const original = pred('old', 'do-student', '1');
    const newer = pred('new', 'do-student', '2');
    const manual: PredictionLayer = {...newer,id:'manual',label:'06 DO · Base',labelSource:'user',provenance:undefined};
    expect(mergePredictionLayer([original],newer).predictions).toHaveLength(2);
    expect(mergePredictionLayer([original],manual).predictions).toHaveLength(2);
    expect(getVerifiedStudent(manual)).toBeNull();
    expect(predictionSourceLabel(manual)).toContain('Nạp file');
  });
  it('groups only trusted model IDs and only assigns an unambiguous Base per family', () => {
    const list = [pred('do-tri','do-student-triplanar','3'), pred('so-base','so-student','5'), pred('do-base','do-student','1'), pred('do-lcg','do-student-lcg','2'), fixture];
    const {groups, other} = groupComparablePredictions(list);
    expect(groups[0].base?.id).toBe('so-base');
    expect(groups[1].rows.map(p=>p.id)).toEqual(['do-base','do-lcg','do-tri']);
    expect(groups[1].base?.id).toBe('do-base');
    expect(other).toEqual([fixture]);
    expect(groupComparablePredictions([list[0],list[1]]).groups[1].base).toBeNull();
    expect(groupComparablePredictions([...list,pred('do-new','do-student','6')]).groups[1].base).toBeNull();
    expect(groupComparablePredictions([...list,pred('do-new','do-student','6')]).groups[1].ambiguousBase).toBe(true);
  });
  it('requires full canonical status for verified provenance and preserves fallback without inventing checkpoint', () => {
    const model: InferenceModel = {id:'do-student',label:'DO',available:true,mode:'kaggle'};
    const complete = {jobId:'job',status:'succeeded' as const,modelId:model.id,caseId:'lung_014',ctSha256:sha('a'),cacheKey:sha('1'),predictionSha256:sha('b')};
    const verified = getResultProvenance(model,complete);
    expect(verified.source).toBe('verified-kaggle');
    expect(getResultProvenance(model,{...complete,cacheKey:undefined})).toEqual({source:'service',modelId:model.id});
    expect(getResultProvenance(model,{...complete,status:'running'}).source).toBe('service');
    expect(getResultProvenance(model,{...complete,modelId:'other'}).source).toBe('service');
    const layer: PredictionLayer = {...fixture,isSynthetic:false,labelSource:'metadata',provenance:verified as PredictionProvenance};
    expect(predictionSourceLabel(layer)).toBe('Kaggle · Đã xác minh');
    expect(predictionSourceLabel(fixture)).toBe('Dữ liệu tổng hợp');
  });
});
