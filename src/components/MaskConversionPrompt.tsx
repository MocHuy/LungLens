import React, { useMemo, useState } from 'react';
import { AlertCircle, X } from 'lucide-react';
import type { MaskConversionChoice, PendingMaskInput } from '../types';
import { MODEL_PRESETS } from '../core/modelPresets';
import { useModalAccessibility } from '../hooks/useModalAccessibility';

interface MaskConversionPromptProps {
  pending: PendingMaskInput;
  onConfirm: (id: string, choice: MaskConversionChoice, userLabel?: string) => void;
  onDismiss: (id: string) => void;
}

export const MaskConversionPrompt: React.FC<MaskConversionPromptProps> = ({ pending, onConfirm, onDismiss }) => {
  const { dialogRef, titleId } = useModalAccessibility(() => onDismiss(pending.id));
  const isProb = pending.classification.kind === 'probability';
  const nonZeroLabels = useMemo(
    () => pending.classification.uniqueLabels.filter((v) => v !== 0),
    [pending.classification.uniqueLabels],
  );

  const [threshold, setThreshold] = useState(0.5);
  const [multiMode, setMultiMode] = useState<'all_nonzero' | 'single_label'>('all_nonzero');
  const [selectedLabel, setSelectedLabel] = useState<number>(nonZeroLabels[0] ?? 1);
  const [labelName, setLabelName] = useState(pending.suggestedLabel ?? '');

  const handleConfirm = () => {
    const choice: MaskConversionChoice = isProb
      ? { mode: 'threshold', threshold }
      : multiMode === 'all_nonzero'
        ? { mode: 'all_nonzero' }
        : { mode: 'single_label', label: selectedLabel };
    onConfirm(pending.id, choice, pending.role === 'prediction' ? labelName.trim() || undefined : undefined);
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-dialog modal-dialog-sm" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} data-lunglens-modal onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2 id={titleId}>
            <AlertCircle size={16} color="#b45309" />
            Xác nhận chuyển đổi sang mask nhị phân
          </h2>
          <button type="button" className="icon-btn" onClick={() => onDismiss(pending.id)} aria-label="Bỏ qua file mask và đóng" title="Bỏ qua file">
            <X size={14} />
          </button>
        </div>

        <div className="modal-body">
          <div className="note-inline note-inline-warn">
            File <strong>{pending.fileName}</strong> ({pending.role === 'gt' ? 'Mask thật' : 'Mask dự đoán'}) là{' '}
            <strong>{isProb ? 'bản đồ xác suất (probability map)' : 'mask đa nhãn (multilabel)'}</strong>.
            <br />
            Dải giá trị: <code>{pending.classification.min.toFixed(3)}</code> đến{' '}
            <code>{pending.classification.max.toFixed(3)}</code>
            {!isProb && (
              <>
                {' '}· Các nhãn:{' '}
                <code>
                  {'{'}
                  {pending.classification.uniqueLabels.join(', ')}
                  {pending.classification.truncatedLabels ? ', ...' : ''}
                  {'}'}
                </code>
              </>
            )}
          </div>

          {isProb ? (
            <div className="form-field">
              <label>Chọn ngưỡng cắt nhị phân (mặc định Notebook 07: 0.50)</label>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <input
                  type="range"
                  min={0.01}
                  max={0.99}
                  step={0.01}
                  style={{ flex: 1, accentColor: 'var(--accent)' }}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                />
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.01}
                  className="text-input"
                  style={{ width: 78, fontFamily: 'var(--font-mono)' }}
                  value={threshold}
                  onChange={(e) => setThreshold(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
                />
              </div>
              <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                Voxel có giá trị ≥ {threshold.toFixed(2)} sẽ được chuyển thành 1 (u), nhỏ hơn thành 0 (nền).
              </span>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                <input
                  type="radio"
                  checked={multiMode === 'all_nonzero'}
                  onChange={() => setMultiMode('all_nonzero')}
                />
                <span>Gộp tất cả nhãn &gt; 0 thành u (mask nhị phân)</span>
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                <input
                  type="radio"
                  checked={multiMode === 'single_label'}
                  onChange={() => setMultiMode('single_label')}
                  disabled={nonZeroLabels.length === 0}
                />
                <span>Chỉ lấy 1 nhãn cụ thể:</span>
              </label>
              {multiMode === 'single_label' && nonZeroLabels.length > 0 && (
                <select
                  className="select-input"
                  value={selectedLabel}
                  onChange={(e) => setSelectedLabel(Number(e.target.value))}
                >
                  {nonZeroLabels.map((lbl) => (
                    <option key={lbl} value={lbl}>
                      Nhãn {lbl}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}

          {pending.role === 'prediction' && (
            <div className="form-field">
              <label>Tên mô hình hiển thị (tùy chọn)</label>
              <input
                type="text"
                className="text-input"
                placeholder="Để trống sẽ giữ nguyên tên file"
                value={labelName}
                onChange={(e) => setLabelName(e.target.value)}
              />
              <div className="preset-chips">
                {MODEL_PRESETS.slice(0, 6).map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-chip ${labelName === preset.label ? 'selected' : ''}`}
                    onClick={() => setLabelName(preset.label)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn-secondary" onClick={() => onDismiss(pending.id)}>
            Bỏ qua file này
          </button>
          <button type="button" className="btn-primary" onClick={handleConfirm}>
            Xác nhận chuyển đổi
          </button>
        </div>
      </div>
    </div>
  );
};
