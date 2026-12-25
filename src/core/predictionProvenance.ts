import type { PredictionLayer } from '../types';

/** Notebook identity comes only from the verified model ID, never a file name or manual label. */
export const VERIFIED_STUDENT_MODELS = {
  'so-student': { family: 'SO', variant: 'Base', notebook: '05', label: '05 SO · Base' },
  'so-student-lcg': { family: 'SO', variant: 'LCG', notebook: '05.1', label: '05.1 SO · LCG' },
  'so-student-triplanar': { family: 'SO', variant: 'Tri-Planar', notebook: '05.2', label: '05.2 SO · Tri-Planar' },
  'do-student': { family: 'DO', variant: 'Base', notebook: '06', label: '06 DO · Base' },
  'do-student-lcg': { family: 'DO', variant: 'LCG', notebook: '06.1', label: '06.1 DO · LCG' },
  'do-student-triplanar': { family: 'DO', variant: 'Tri-Planar', notebook: '06.2', label: '06.2 DO · Tri-Planar' },
} as const;
type ModelId = keyof typeof VERIFIED_STUDENT_MODELS;
type ModelIdentity = typeof VERIFIED_STUDENT_MODELS[ModelId];

export function getVerifiedStudent(pred: PredictionLayer): ModelIdentity | null {
  if (pred.isSynthetic || pred.provenance?.source !== 'verified-kaggle') return null;
  const id = pred.provenance.modelId as ModelId;
  return Object.hasOwn(VERIFIED_STUDENT_MODELS, id) ? VERIFIED_STUDENT_MODELS[id] : null;
}

export function predictionSourceLabel(pred: PredictionLayer): string {
  if (pred.isSynthetic || pred.labelSource === 'synthetic') return 'Dữ liệu tổng hợp';
  if (pred.provenance?.source === 'verified-kaggle') return 'Kaggle · Đã xác minh';
  if (pred.provenance?.source === 'service') return 'Dịch vụ · Chưa rõ checkpoint';
  return 'Nạp file · Chưa rõ checkpoint';
}

/** Same cache key means same pinned CT, exact checkpoint, and inference pipeline.
 * Keep a single visible layer, stable selection ID, and replace only that identity. */
export function mergePredictionLayer(predictions: PredictionLayer[], candidate: PredictionLayer) {
  const provenance = candidate.provenance;
  const existing = provenance?.source === 'verified-kaggle'
    ? predictions.find(p => p.provenance?.source === 'verified-kaggle' &&
      p.provenance.cacheKey === provenance.cacheKey &&
      p.provenance.ctSha256 === provenance.ctSha256 &&
      p.provenance.modelId === provenance.modelId &&
      p.provenance.caseId === provenance.caseId)
    : undefined;
  if (!existing) return { predictions: [...predictions, candidate], predictionId: candidate.id };
  return { predictions: predictions.map(p => p.id === existing.id ? { ...candidate, id: existing.id } : p), predictionId: existing.id };
}

/** Separate verified SO/DO comparisons and unverified inputs. If multiple
 * checkpoints of a family's Base are loaded, Δ is ambiguous; require one Base. */
export function groupComparablePredictions(predictions: PredictionLayer[]) {
  const comparable = predictions.filter(p => p.metrics !== null);
  const groups = (['SO', 'DO'] as const).map(family => {
    const rows = comparable.filter(p => getVerifiedStudent(p)?.family === family).sort((a, b) =>
      Number(getVerifiedStudent(a)?.notebook) - Number(getVerifiedStudent(b)?.notebook));
    const bases = rows.filter(p => getVerifiedStudent(p)?.variant === 'Base');
    return { family, rows, base: bases.length === 1 ? bases[0] : null, ambiguousBase: bases.length > 1 };
  });
  return { groups, other: comparable.filter(p => !getVerifiedStudent(p)) };
}
