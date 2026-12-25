import React from 'react';
import { X } from 'lucide-react';
import type { ActiveCase, Affine4x4, GeometryReport } from '../types';
import { useModalAccessibility } from '../hooks/useModalAccessibility';

function formatMatrix(m: Affine4x4): string {
  return m
    .map((row) => row.map((v) => (v >= 0 ? ` ${v.toFixed(3)}` : v.toFixed(3)).padStart(9, ' ')).join(' '))
    .join('\n');
}

interface CaseGeometryCardProps {
  activeCase: ActiveCase;
  onOpenGeoDetails: () => void;
}

export const CaseGeometryCard: React.FC<CaseGeometryCardProps> = ({ activeCase, onOpenGeoDetails }) => {
  const { ct, gt, gtGeometry, xmlBoxes } = activeCase;
  const activePred = activeCase.predictions.find((p) => p.id === activeCase.activePredictionId) ?? null;

  const reports: GeometryReport[] = [];
  if (gtGeometry) reports.push(gtGeometry);
  if (activePred) {
    reports.push(activePred.geometryVsCt);
    if (activePred.geometryVsGt) reports.push(activePred.geometryVsGt);
  }
  const hasMismatch = reports.some((r) => !r.valid);

  return (
    <section className="panel-section">
      <div className="panel-header">
        <span className="panel-title">Thông tin ca</span>
        {reports.length > 0 && (
          <button type="button" className="link-btn" onClick={onOpenGeoDetails}>
            Chi tiết lưới
          </button>
        )}
      </div>

      <div className="info-line">
        <span>{ct.header.shape.join('×')}</span>
        <span>·</span>
        <span>{ct.header.spacing.map((v) => v.toFixed(2)).join('×')} mm</span>
        <span>·</span>
        <span>
          {ct.orientationCodes.join('')} ({ct.hu.isLikelyHu ? 'HU' : 'Phi-HU'})
        </span>
      </div>

      {hasMismatch && (
        <div className="note-inline note-inline-danger">
          <strong>Lệch lưới không gian!</strong> Đã khóa TP/FP/FN và Dice/IoU (không tự căn lại).
        </div>
      )}

      {!hasMismatch && (gt || activePred) && (
        <div style={{ fontSize: 11.5, color: 'var(--ok)' }}>Lưới khớp trong ±0,001 mm</div>
      )}

      {xmlBoxes && (
        <div className="note-inline note-inline-warn" title={activeCase.warnings.join(' ')}>
          <strong>Box gợi ý XML · Không phải mask thật.</strong> Khớp {xmlBoxes.matchedXmlCount}/
          {xmlBoxes.totalXmlInCase} XML trong series CT này
          {xmlBoxes.unmatchedXmlCount > 0 ? ` (${xmlBoxes.unmatchedXmlCount} XML thuộc series khác).` : '.'}
        </div>
      )}

      {!xmlBoxes && activeCase.warnings.length > 0 && (
        <div className="note-inline">{activeCase.warnings[0]}</div>
      )}
    </section>
  );
};

interface GeometryDetailsModalProps {
  activeCase: ActiveCase;
  onClose: () => void;
}

export const GeometryDetailsModal: React.FC<GeometryDetailsModalProps> = ({ activeCase, onClose }) => {
  const { dialogRef, titleId } = useModalAccessibility(onClose);
  const activePred = activeCase.predictions.find((p) => p.id === activeCase.activePredictionId) ?? null;
  const reports: Array<{ title: string; report: GeometryReport; targetAffine: Affine4x4 }> = [];
  if (activeCase.gt && activeCase.gtGeometry) {
    reports.push({
      title: `CT vs Mask thật (${activeCase.gt.fileName})`,
      report: activeCase.gtGeometry,
      targetAffine: activeCase.gt.header.affine,
    });
  }
  if (activePred) {
    reports.push({
      title: `CT vs Dự đoán (${activePred.label})`,
      report: activePred.geometryVsCt,
      targetAffine: activePred.mask.header.affine,
    });
    if (activePred.geometryVsGt) {
      reports.push({
        title: `Mask thật vs Dự đoán (${activePred.label})`,
        report: activePred.geometryVsGt,
        targetAffine: activePred.mask.header.affine,
      });
    }
  }
  reports.sort((a, b) => Number(a.report.valid) - Number(b.report.valid));

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} data-lunglens-modal onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2 id={titleId}>Kiểm định hình học &amp; Affine (RAS+ mm)</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Đóng chi tiết lưới" title="Đóng">
            <X size={13} />
          </button>
        </div>
        <div className="modal-body">
          <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            Kiểm tra kích thước voxel, sform/qform, spacing, origin, dấu định thức (trái/phải) và hướng trục trước khi
            so mask. Không tự căn lại hay kéo giãn âm thầm.
          </div>

          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 4 }}>
              Affine CT gốc ({activeCase.ct.fileName}) — {activeCase.ct.header.spatialSource}
            </div>
            <div className="affine-matrix">{formatMatrix(activeCase.ct.header.affine)}</div>
          </div>

          {reports.map((item, idx) => (
            <div
              key={idx}
              style={{ display: 'flex', flexDirection: 'column', gap: 7, paddingTop: 8, borderTop: '1px solid var(--border)' }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <strong style={{ fontSize: 12.5 }}>{item.title}</strong>
                <span className={`chip ${item.report.valid ? 'chip-ok' : 'chip-danger'}`}>
                  {item.report.valid ? 'Hợp lệ' : 'Không khớp'}
                </span>
              </div>
              <div className="geo-check-list">
                {item.report.checks.map((chk) => (
                  <div key={chk.id} className="geo-check-item">
                    <div>
                      <div style={{ fontWeight: 600, color: chk.passed ? 'var(--ok)' : 'var(--danger)' }}>
                        {chk.passed ? '✓' : '✕'} {chk.label}
                      </div>
                      <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 1 }}>{chk.message}</div>
                    </div>
                    {chk.deltaValue && (
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                        Δ {chk.deltaValue}
                      </span>
                    )}
                  </div>
                ))}
              </div>
              <div>
                <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 4 }}>
                  Affine đối tượng so sánh
                </div>
                <div className="affine-matrix">{formatMatrix(item.targetAffine)}</div>
              </div>
            </div>
          ))}
        </div>
        <div className="modal-footer">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Đóng
          </button>
        </div>
      </div>
    </div>
  );
};
