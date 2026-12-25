import React from 'react';
import type { ActiveCase, PredictionLayer } from '../types';
import { formatDelta, formatMetric } from '../core/metrics';
import { groupComparablePredictions, predictionSourceLabel } from '../core/predictionProvenance';

interface MetricsPanelProps {
  activeCase: ActiveCase;
  onSelectPrediction: (id: string) => void;
  onSelectReference: (id: string) => void;
}

export const MetricsPanel: React.FC<MetricsPanelProps> = ({
  activeCase,
  onSelectPrediction,
  onSelectReference,
}) => {
  const activePred = activeCase.predictions.find((p) => p.id === activeCase.activePredictionId) ?? null;
  const { groups, other } = groupComparablePredictions(activeCase.predictions);
  const unverified = other.filter(p => !p.isSynthetic);
  const synthetic = other.filter(p => p.isSynthetic);
  const hasComparison = activeCase.predictions.filter(p => p.metrics !== null).length >= 2;
  const renderTable = (rows: PredictionLayer[], reference: PredictionLayer | null, referenceLabel: string, showOrigin: boolean) => (
    <table className="compare-table" aria-label="So mô hình trên ca hiện tại">
      <thead><tr><th scope="col">Mô hình</th><th scope="col">Dice</th><th scope="col" title="Chênh lệch Dice so với mask tham chiếu">Δ Dice</th><th scope="col">IoU</th></tr></thead>
      <tbody>{rows.map(p => {
        const isRef = p.id === reference?.id;
        const delta = p.metrics?.dice != null && reference?.metrics?.dice != null ? p.metrics.dice - reference.metrics.dice : null;
        const deltaCls = isRef || delta === null || Math.abs(delta) < 1e-6 ? 'delta-zero' : delta > 0 ? 'delta-pos' : 'delta-neg';
        return <tr key={p.id} className={p.id === activeCase.activePredictionId ? 'active-row' : ''}>
          <td className="name-cell">
            <button type="button" className="comparison-model-select" aria-pressed={p.id === activeCase.activePredictionId} onClick={() => onSelectPrediction(p.id)} title={p.label}>{p.label}</button>
            {showOrigin && <span className="comparison-origin">{predictionSourceLabel(p)}</span>}
          </td>
          <td>{formatMetric(p.metrics?.dice ?? null)}</td>
          <td className={deltaCls}>{isRef ? referenceLabel : formatDelta(p.metrics?.dice ?? null, reference?.metrics?.dice ?? null)}</td>
          <td>{formatMetric(p.metrics?.iou ?? null)}</td>
        </tr>;
      })}</tbody>
    </table>
  );
  const renderOtherGroup = (rows: PredictionLayer[], title: string) => {
    if (!rows.length) return null;
    const reference = rows.find(p => p.id === activeCase.referenceModelId) ?? rows[0];
    return (
      <div className="comparison-family" key={title}>
        <div className="comparison-group-title">{title}</div>
        {rows.length > 1 && <label className="comparison-reference">
          <span>Tham chiếu</span>
          <select className="select-input" aria-label={`Chọn mask tham chiếu: ${title}`} value={reference.id} onChange={e => onSelectReference(e.target.value)}>
            {rows.map(p => <option value={p.id} key={p.id}>{p.label}</option>)}
          </select>
        </label>}
        {renderTable(rows, reference, 'TC', true)}
      </div>
    );
  };

  return (
    <section className="panel-section" style={{ borderBottom: 'none', flex: '1 1 auto' }}>
      <div className="panel-header">
        <span className="panel-title">Chỉ số ca hiện tại</span>
        {(activeCase.isSynthetic || activePred?.isSynthetic) && (
          <span className="chip chip-synthetic" style={{ height: 19, fontSize: 10 }}>
            Dữ liệu tổng hợp
          </span>
        )}
      </div>

      {!activeCase.gt || !activePred ? (
        <div className="muted-box">
          {!activeCase.gt && !activePred
            ? 'Cần cả mask thật và mask dự đoán để tính Dice và IoU.'
            : !activePred
              ? 'Nạp thêm mask dự đoán để so TP/FP/FN và tính Dice/IoU.'
              : 'Nạp thêm mask thật để tính Dice/IoU.'}
        </div>
      ) : !activePred.metrics ? (
        <div className="note-inline note-inline-danger">
          Chưa tính Dice/IoU vì lưới hình học chưa khớp. Mở <strong>Chi tiết lưới</strong> để xem nguyên nhân.
        </div>
      ) : (
        <>
          <div className="kpi-row">
            <div className="kpi-card">
              <div className="kpi-label">Dice</div>
              <div className="kpi-value">{formatMetric(activePred.metrics.dice)}</div>
              <div className="kpi-sub">
                {activePred.metrics.emptyStatus === 'both_empty'
                  ? 'Cả hai mask rỗng: không xác định'
                  : activePred.metrics.emptyStatus === 'gt_empty'
                    ? 'Mask thật rỗng'
                    : activePred.metrics.emptyStatus === 'pred_empty'
                      ? 'Mask dự đoán rỗng'
                      : `P ${formatMetric(activePred.metrics.voxelPrecision)} · R ${formatMetric(activePred.metrics.voxelRecall)}`}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">IoU</div>
              <div className="kpi-value">{formatMetric(activePred.metrics.iou)}</div>
              <div className="kpi-sub">
                GT {activePred.metrics.gtVolumeCm3.toFixed(1)} · Pred {activePred.metrics.predVolumeCm3.toFixed(1)} cm³
              </div>
            </div>
          </div>

          {(() => {
            const m = activePred.metrics;
            const total = m.tp + m.fn + m.fp;
            const pTp = total > 0 ? (m.tp / total) * 100 : 0;
            const pFn = total > 0 ? (m.fn / total) * 100 : 0;
            const pFp = total > 0 ? (m.fp / total) * 100 : 0;
            return (
              <>
                <div className="stacked-bar">
                  <div className="bar-tp" style={{ width: `${pTp}%` }} />
                  <div className="bar-fn" style={{ width: `${pFn}%` }} />
                  <div className="bar-fp" style={{ width: `${pFp}%` }} />
                </div>
                <div className="breakdown-grid">
                  <div className="breakdown-cell">
                    <div style={{ color: 'var(--ok)', fontWeight: 600 }}>TP Trùng</div>
                    <div className="num">{m.tp.toLocaleString('vi-VN')}</div>
                    <div className="cm3">{m.tpVolumeCm3.toFixed(2)} cm³</div>
                  </div>
                  <div className="breakdown-cell">
                    <div style={{ color: 'var(--warn)', fontWeight: 600 }}>FN Sót</div>
                    <div className="num">{m.fn.toLocaleString('vi-VN')}</div>
                    <div className="cm3">{m.fnVolumeCm3.toFixed(2)} cm³</div>
                  </div>
                  <div className="breakdown-cell">
                    <div style={{ color: 'var(--danger)', fontWeight: 600 }}>FP Dư</div>
                    <div className="num">{m.fp.toLocaleString('vi-VN')}</div>
                    <div className="cm3">{m.fpVolumeCm3.toFixed(2)} cm³</div>
                  </div>
                </div>
              </>
            );
          })()}
        </>
      )}

      {activePred?.metrics && <div className="muted-box metric-caveat">{predictionSourceLabel(activePred)} · Dice/IoU trên ca này, không phải điểm toàn tập test.</div>}
      {hasComparison && (
        <div className="comparison-groups">
          {groups.filter(group => group.rows.length > 0).map(group => (
            <div className="comparison-family" key={group.family}>
              <div className="comparison-group-title">{group.family === 'SO' ? 'SO Student · 05' : 'DO Student · 06'}</div>
              {!group.base && <span className="comparison-origin">{group.ambiguousBase ? 'Có nhiều checkpoint Base — chưa tính Δ Dice.' : `Thiếu ${group.family === 'SO' ? '05' : '06'} Base — chưa tính Δ Dice.`}</span>}
              {renderTable(group.rows, group.base, 'Base', false)}
            </div>
          ))}
          {renderOtherGroup(unverified, 'Mask nhập hoặc chưa rõ checkpoint')}
          {renderOtherGroup(synthetic, 'Dữ liệu tổng hợp')}
          <p className="comparison-origin">Δ Dice của mô hình đã xác minh chỉ so với Base cùng nhóm. TC là mask tham chiếu tự chọn.</p>
        </div>
      )}

    </section>
  );
};
