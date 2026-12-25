import React, { useEffect, useRef, useState } from 'react';
import { Eye, EyeOff, Plus, Trash2, Pencil, Check, X } from 'lucide-react';
import type { ActiveCase, DiffLayerVisibility } from '../types';
import { MODEL_PRESETS } from '../core/modelPresets';
import { formatMetric } from '../core/metrics';
import { predictionSourceLabel } from '../core/predictionProvenance';
import { ModelInferenceControl } from './ModelInferenceControl';
import type { PredictionAttachOptions } from '../core/inference';

interface LayerModelPanelProps {
  activeCase: ActiveCase;
  addMaskRequest: number;
  showGt: boolean;
  onToggleGt: () => void;
  showPred: boolean;
  onTogglePred: () => void;
  diffMode: boolean;
  onToggleDiffMode: (val: boolean) => void;
  diffVisibility: DiffLayerVisibility;
  onToggleDiffLayer: (key: keyof DiffLayerVisibility) => void;
  overlayOpacity: number;
  onOpacityChange: (val: number) => void;
  showXmlBoxes: boolean;
  onToggleXmlBoxes: () => void;
  onSelectPrediction: (id: string) => void;
  onRenamePrediction: (id: string, newLabel: string) => void;
  onRemovePrediction: (id: string) => void;
  onAddPredictionFile: (file: File, userLabel?: string, options?: PredictionAttachOptions) => Promise<boolean>;
  onAttachGtFile: (file: File) => void;
}

export const LayerModelPanel: React.FC<LayerModelPanelProps> = ({
  activeCase,
  addMaskRequest,
  showGt,
  onToggleGt,
  showPred,
  onTogglePred,
  diffMode,
  onToggleDiffMode,
  diffVisibility,
  onToggleDiffLayer,
  overlayOpacity,
  onOpacityChange,
  showXmlBoxes,
  onToggleXmlBoxes,
  onSelectPrediction,
  onRenamePrediction,
  onRemovePrediction,
  onAddPredictionFile,
  onAttachGtFile,
}) => {
  const predFileRef = useRef<HTMLInputElement | null>(null);
  const gtFileRef = useRef<HTMLInputElement | null>(null);
  const [newPredLabel, setNewPredLabel] = useState('');
  const [showAddForm, setShowAddForm] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  useEffect(() => { if (addMaskRequest) setShowAddForm(true); }, [addMaskRequest]);

  const activePred = activeCase.predictions.find((p) => p.id === activeCase.activePredictionId) ?? null;
  const canDiff = Boolean(
    activeCase.gt &&
      activePred &&
      activeCase.gtGeometry?.valid &&
      activePred.geometryVsCt.valid &&
      activePred.geometryVsGt?.valid,
  );

  const handlePredPicked = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onAddPredictionFile(file, newPredLabel.trim() || undefined);
      setNewPredLabel('');
      setShowAddForm(false);
    }
    e.target.value = '';
  };

  const handleGtPicked = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) { onAttachGtFile(file); setShowAddForm(false); }
    e.target.value = '';
  };

  return (
    <section className="panel-section">
      <div className="panel-header">
        <span className="panel-title">Mask phân đoạn</span>
        <button type="button" className="link-btn" onClick={() => setShowAddForm((v) => !v)}>
          <Plus size={12} /> Nạp file
        </button>
      </div>

      <input ref={predFileRef} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={handlePredPicked} />
      <input ref={gtFileRef} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={handleGtPicked} />

      {showAddForm && (
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: 6,
            padding: 8,
            background: 'var(--bg-subtle)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <button className="btn-secondary" type="button" onClick={() => gtFileRef.current?.click()}><Plus size={13}/> Nạp mask thật (GT)</button>
          <span className="layer-sub">Hoặc nạp mask dự đoán từ file</span>
          <input
            type="text"
            className="text-input"
            style={{ height: 28, fontSize: 12 }}
            placeholder="Tên mô hình (vd: 05.2 SO + Tri-Planar)"
            value={newPredLabel}
            onChange={(e) => setNewPredLabel(e.target.value)}
          />
          <div className="preset-chips">
            {MODEL_PRESETS.slice(0, 7).map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`preset-chip ${newPredLabel === preset.label ? 'selected' : ''}`}
                onClick={() => setNewPredLabel(preset.label)}
              >
                {preset.label}
              </button>
            ))}
          </div>
          <div style={{ display: 'flex', gap: 6, justifyContent: 'flex-end' }}>
            <button type="button" className="btn-secondary" style={{ height: 25, fontSize: 11.5 }} onClick={() => setShowAddForm(false)}>
              Hủy
            </button>
            <button type="button" className="btn-primary" style={{ height: 25, fontSize: 11.5 }} onClick={() => predFileRef.current?.click()}>
              Chọn file
            </button>
          </div>
        </div>
      )}

      {/* Ground Truth */}
      <div className="layer-item">
        <div style={{ minWidth: 0 }}>
          <div className="layer-label">
            <span className="swatch" style={{ background: 'var(--color-gt)' }} />
            <span className="name" title={activeCase.gt?.fileName}>
              {activeCase.gt ? 'Mask thật (GT)' : 'Mask thật: Chưa có'}
            </span>
          </div>
          {activeCase.gt && (
            <div className="layer-sub">
              {activeCase.gt.positiveVoxels.toLocaleString('vi-VN')} voxel u
              {activeCase.gt.isSynthetic ? ' · Tổng hợp' : ''}{!activeCase.gtGeometry?.valid ? ' · Lệch lưới' : ''}
            </div>
          )}
        </div>
        {activeCase.gt ? (
          <button type="button" className="icon-btn" style={{ height: 24, padding: '0 6px' }} onClick={onToggleGt} disabled={!!(canDiff && diffMode)} aria-label="Hiện/ẩn mask thật" title={canDiff && diffMode ? 'Đổi sang Mask đơn để hiện/ẩn GT' : 'Hiện/ẩn mask thật'}>
            {showGt ? <Eye size={13} /> : <EyeOff size={13} />}
          </button>
        ) : (
          <button type="button" className="link-btn" onClick={() => gtFileRef.current?.click()}>
            + Nạp GT
          </button>
        )}
      </div>

      {/* Verified XML Box Layer */}
      {activeCase.xmlBoxes && (
        <div className="layer-item">
          <div>
            <div className="layer-label">
              <span className="swatch swatch-dashed" />
              <span className="name">Box XML ({activeCase.xmlBoxes.totalBoxes} box)</span>
            </div>
            <div className="layer-sub">Nhãn gợi ý · Không phải mask GT</div>
          </div>
          <button
            type="button"
            className="icon-btn"
            style={{ height: 24, padding: '0 6px' }}
            disabled={!activeCase.xmlBoxes.verified}
            onClick={onToggleXmlBoxes}
          >
            {showXmlBoxes && activeCase.xmlBoxes.verified ? <Eye size={13} /> : <EyeOff size={13} />}
          </button>
        </div>
      )}

      <div className="inference-section"><ModelInferenceControl key={activeCase.id} activeCase={activeCase} onAttach={onAddPredictionFile} /></div>

      {/* Diff Mode Controls */}
      {canDiff && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)' }}>Chế độ lớp phủ</span>
            <div className="seg-group">
              <button
                type="button"
                className={`seg-btn ${diffMode ? 'active' : ''}`}
                style={{ height: 20, fontSize: 10.5 }}
                onClick={() => onToggleDiffMode(true)}
              >
                TP/FN/FP
              </button>
              <button
                type="button"
                className={`seg-btn ${!diffMode ? 'active' : ''}`}
                style={{ height: 20, fontSize: 10.5 }}
                onClick={() => onToggleDiffMode(false)}
              >
                Mask đơn
              </button>
            </div>
          </div>

          {diffMode ? (
            <div className="diff-toggles">
              <button
                type="button"
                className={`diff-pill ${diffVisibility.tp ? 'on-tp' : ''}`} title="TP · Vùng trùng" aria-pressed={diffVisibility.tp}
                onClick={() => onToggleDiffLayer('tp')}
              >
                <span className="swatch" style={{ width: 7, height: 7, background: 'var(--color-tp)' }} />
                Trùng (TP)
              </button>
              <button
                type="button"
                className={`diff-pill ${diffVisibility.fn ? 'on-fn' : ''}`} title="FN · Bỏ sót" aria-pressed={diffVisibility.fn}
                onClick={() => onToggleDiffLayer('fn')}
              >
                <span className="swatch" style={{ width: 7, height: 7, background: 'var(--color-fn)' }} />
                Sót (FN)
              </button>
              <button
                type="button"
                className={`diff-pill ${diffVisibility.fp ? 'on-fp' : ''}`} title="FP · Dự đoán dư" aria-pressed={diffVisibility.fp}
                onClick={() => onToggleDiffLayer('fp')}
              >
                <span className="swatch" style={{ width: 7, height: 7, background: 'var(--color-fp)' }} />
                Dư (FP)
              </button>
            </div>
          ) : (
            <div style={{ display: 'flex', gap: 6 }}>
              <button type="button" className={`icon-btn ${showGt ? 'active' : ''}`} style={{ flex: 1, justifyContent: 'center', height: 25 }} onClick={onToggleGt}>
                Mask thật
              </button>
              <button type="button" className={`icon-btn ${showPred ? 'active' : ''}`} style={{ flex: 1, justifyContent: 'center', height: 25 }} onClick={onTogglePred}>
                Dự đoán
              </button>
            </div>
          )}
        </div>
      )}

      {(activeCase.gt || activePred) && (
        <div className="slider-row">
          <span style={{ whiteSpace: 'nowrap' }}>Độ đậm mask</span>
          <input
            type="range" aria-label="Độ đậm mask"
            min={0}
            max={100}
            value={Math.round(overlayOpacity * 100)}
            onChange={(e) => onOpacityChange(Number(e.target.value) / 100)}
          />
          <span className="val">{Math.round(overlayOpacity * 100)}%</span>
        </div>
      )}
      {!diffMode && activePred && <div className="layer-label"><span className="swatch" style={{background:'var(--color-pred)'}}/> Mask dự đoán</div>}
      {/* Predictions List */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-muted)' }}>
            Mask dự đoán ({activeCase.predictions.length})
          </span>
          {activePred && !canDiff && (
            <button type="button" className="icon-btn" style={{ height: 22, padding: '0 5px' }} onClick={onTogglePred}>
              {showPred ? <Eye size={12} /> : <EyeOff size={12} />}
            </button>
          )}
        </div>

        {activeCase.predictions.length === 0 ? (
          <div className="muted-box" style={{ fontSize: 11.5 }}>
            Chưa có dự đoán. Chạy mô hình hoặc nạp file mask.
          </div>
        ) : (
          <div className="model-list">
            {activeCase.predictions.map((pred) => {
              const isActive = pred.id === activeCase.activePredictionId;
              const isEditing = editingId === pred.id;
              return (
                <div
                  key={pred.id}
                  className={`model-item ${isActive ? 'active' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => !isEditing && onSelectPrediction(pred.id)}
                  onKeyDown={(e) => {
                    if (!isEditing && e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onSelectPrediction(pred.id); }
                  }}
                >
                  <div className="model-item-main">
                    {isEditing ? (
                      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }} onClick={(e) => e.stopPropagation()}>
                        <input
                          type="text"
                          className="text-input"
                          style={{ height: 24, fontSize: 11.5, padding: '0 6px' }}
                          value={editText}
                          onChange={(e) => setEditText(e.target.value)}
                          autoFocus
                        />
                        <button
                          type="button"
                          className="icon-btn"
                          style={{ height: 24, padding: '0 5px' }}
                          onClick={() => {
                            onRenamePrediction(pred.id, editText);
                            setEditingId(null);
                          }}
                        >
                          <Check size={12} />
                        </button>
                        <button
                          type="button"
                          className="icon-btn"
                          style={{ height: 24, padding: '0 5px' }}
                          onClick={() => setEditingId(null)}
                        >
                          <X size={12} />
                        </button>
                      </div>
                    ) : (
                      <>
                        <span className="model-name" title={pred.label}>
                          {pred.label}
                        </span>
                        <span className="model-sub prediction-origin">
                          <span title={pred.provenance?.source === 'verified-kaggle' ? `Cache: ${pred.provenance.cacheKey}` : undefined}>{predictionSourceLabel(pred)}</span>
                          {!pred.geometryVsCt.valid || (pred.geometryVsGt && !pred.geometryVsGt.valid) ? (
                            <span style={{ color: 'var(--danger)' }}>Lệch lưới</span>
                          ) : (
                            <span className="prediction-voxels">{pred.mask.positiveVoxels.toLocaleString('vi-VN')} vx</span>
                          )}
                        </span>
                      </>
                    )}
                  </div>

                  {!isEditing && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4 }} onClick={(e) => e.stopPropagation()}>
                      {pred.metrics && <span className="model-dice-badge">{formatMetric(pred.metrics.dice)}</span>}
                      {pred.provenance?.source !== 'verified-kaggle' && <button
                        type="button"
                        className="icon-btn model-action"
                        title="Đổi tên" aria-label={`Đổi tên ${pred.label}`}
                        onClick={() => {
                          setEditingId(pred.id);
                          setEditText(pred.label);
                        }}
                      >
                        <Pencil size={12} />
                      </button>}
                      <button
                        type="button"
                        className="icon-btn model-action"
                        title="Gỡ dự đoán" aria-label={`Gỡ dự đoán ${pred.label}`}
                        onClick={() => onRemovePrediction(pred.id)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
};
