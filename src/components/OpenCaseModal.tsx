import React, { useEffect, useRef, useState } from 'react';
import { Database, FlaskConical, FolderOpen, Upload, X } from 'lucide-react';
import type { ActiveCase, DatasetSource, DerivedCaseMeta } from '../types';
import { MODEL_PRESETS } from '../core/modelPresets';
import type { LoadNiftiCasePayload } from '../state/useCaseStore';
import { useModalAccessibility } from '../hooks/useModalAccessibility';

type ModalTab = 'nifti' | 'derived' | 'synthetic';

interface OpenCaseModalProps {
  initialTab?: ModalTab;
  activeCase: ActiveCase | null;
  onClose: () => void;
  onOpenNifti: (payload: LoadNiftiCasePayload) => void;
  onOpenDerived: (meta: DerivedCaseMeta) => void;
  onOpenSyntheticDemo: () => void;
  onOpenSyntheticBothEmpty: () => void;
  onInjectSyntheticMask: (kind: 'probability' | 'multilabel' | 'affine_shift' | 'lr_flip' | 'empty' | 'identical') => void;
}

export const OpenCaseModal: React.FC<OpenCaseModalProps> = ({
  initialTab = 'nifti',
  activeCase,
  onClose,
  onOpenNifti,
  onOpenDerived,
  onOpenSyntheticDemo,
  onOpenSyntheticBothEmpty,
  onInjectSyntheticMask,
}) => {
  const { dialogRef, titleId } = useModalAccessibility(onClose);
  const [tab, setTab] = useState<ModalTab>(initialTab);
  const [ctFile, setCtFile] = useState<File | null>(null);
  const [gtFile, setGtFile] = useState<File | null>(null);
  const [predFile, setPredFile] = useState<File | null>(null);
  const [predLabel, setPredLabel] = useState('');
  const [source, setSource] = useState<DatasetSource>('msd');

  const [derivedCases, setDerivedCases] = useState<DerivedCaseMeta[]>([]);
  const [derivedStatus, setDerivedStatus] = useState<'loading' | 'ready' | 'empty' | 'error'>('loading');

  const ctRef = useRef<HTMLInputElement | null>(null);
  const gtRef = useRef<HTMLInputElement | null>(null);
  const predRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (tab !== 'derived') return;
    let cancelled = false;
    setDerivedStatus('loading');
    fetch('/api/derived')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<{ cases?: DerivedCaseMeta[] }>;
      })
      .then((data) => {
        if (cancelled) return;
        const list = Array.isArray(data.cases) ? data.cases : [];
        setDerivedCases(list);
        setDerivedStatus(list.length > 0 ? 'ready' : 'empty');
      })
      .catch(() => {
        if (!cancelled) setDerivedStatus('error');
      });
    return () => {
      cancelled = true;
    };
  }, [tab]);

  const handleOpenNiftiSubmit = () => {
    if (!ctFile) return;
    onOpenNifti({
      ctFile,
      gtFile,
      predFiles: predFile ? [{ file: predFile, userLabel: predLabel.trim() || undefined }] : [],
      source,
    });
    onClose();
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} data-lunglens-modal onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2 id={titleId}>
            <FolderOpen size={16} color="var(--text-primary)" /> Mở ca CT / Nạp dữ liệu
          </h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Đóng hộp thoại mở CT" title="Đóng">
            <X size={14} />
          </button>
        </div>

        <div className="modal-body">
          <div className="tabs">
            <button type="button" className={`tab-btn ${tab === 'nifti' ? 'active' : ''}`} onClick={() => setTab('nifti')}>
              <Upload size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
              Mở NIfTI từ máy
            </button>
            <button type="button" className={`tab-btn ${tab === 'derived' ? 'active' : ''}`} onClick={() => setTab('derived')}>
              <Database size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
              Ca DICOM đã chuyển
            </button>
            <button type="button" className={`tab-btn ${tab === 'synthetic' ? 'active' : ''}`} onClick={() => setTab('synthetic')}>
              <FlaskConical size={13} style={{ marginRight: 5, verticalAlign: -2 }} />
              Kiểm thử tổng hợp
            </button>
          </div>

          {tab === 'nifti' && (
            <>
              <div className="form-field">
                <label>Nguồn dữ liệu (tùy chọn gắn nhãn)</label>
                <select className="select-input" value={source} onChange={(e) => setSource(e.target.value as DatasetSource)}>
                  <option value="msd">MSD-Lung (NIfTI CT + mask thật)</option>
                  <option value="nsclc">NSCLC-Radiomics (NIfTI đã chuyển từ DICOM/RTSTRUCT)</option>
                  <option value="lungdx">Lung-PET-CT-Dx (CT NIfTI đã chuyển)</option>
                  <option value="local">NIfTI local khác</option>
                </select>
              </div>

              <div className="file-drop-row">
                <div className="file-drop-info">
                  <span className="file-name">{ctFile ? ctFile.name : 'Chưa chọn ảnh CT (.nii / .nii.gz) *'}</span>
                  <span className="file-hint">Bắt buộc · Ví dụ: lunglens-samples/msd-lung/imagesTr/imagesTr/lung_016.nii</span>
                </div>
                <button type="button" className="btn-primary" onClick={() => ctRef.current?.click()}>
                  Chọn CT
                </button>
                <input ref={ctRef} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={(e) => setCtFile(e.target.files?.[0] ?? null)} />
              </div>

              <div className="file-drop-row">
                <div className="file-drop-info">
                  <span className="file-name">{gtFile ? gtFile.name : 'Mask thật Ground Truth (tùy chọn)'}</span>
                  <span className="file-hint">Ví dụ: lunglens-samples/msd-lung/labelsTr/labelsTr/lung_016.nii</span>
                </div>
                <button type="button" className="btn-secondary" onClick={() => gtRef.current?.click()}>
                  Chọn GT
                </button>
                <input ref={gtRef} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={(e) => setGtFile(e.target.files?.[0] ?? null)} />
              </div>

              <div className="file-drop-row">
                <div className="file-drop-info">
                  <span className="file-name">{predFile ? predFile.name : 'Mask dự đoán (tùy chọn, có thể nạp thêm sau)'}</span>
                  <span className="file-hint">Hỗ trợ binary mask, probability map (hỏi ngưỡng 0.5) hoặc mask đa nhãn</span>
                </div>
                <button type="button" className="btn-secondary" onClick={() => predRef.current?.click()}>
                  Chọn Pred
                </button>
                <input ref={predRef} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={(e) => setPredFile(e.target.files?.[0] ?? null)} />
              </div>

              {predFile && (
                <div className="form-field">
                  <label>Tên mô hình dự đoán (không tự đoán từ tên file)</label>
                  <input
                    type="text"
                    className="text-input"
                    placeholder="Ví dụ: 05 SO Student"
                    value={predLabel}
                    onChange={(e) => setPredLabel(e.target.value)}
                  />
                  <div className="preset-chips">
                    {MODEL_PRESETS.slice(0, 7).map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        className={`preset-chip ${predLabel === preset.label ? 'selected' : ''}`}
                        onClick={() => setPredLabel(preset.label)}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          {tab === 'derived' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Danh sách các ca DICOM thật (NSCLC-Radiomics / Lung-PET-CT-Dx) đã được chuyển sang NIfTI bằng CLI
                local <code>converter/convert_case.py</code> vào thư mục <code>derived/</code> (đã gitignore).
              </div>

              {derivedStatus === 'loading' && <div className="muted-box">Đang kiểm tra thư mục derived/...</div>}
              {derivedStatus === 'error' && (
                <div className="note-inline note-inline-warn">
                  Endpoint dev <code>/api/derived</code> không khả dụng. Bạn vẫn có thể mở trực tiếp file{' '}
                  <code>ct.nii.gz</code> / <code>gt.nii.gz</code> ở tab <strong>Mở NIfTI từ máy</strong>.
                </div>
              )}
              {derivedStatus === 'empty' && (
                <div className="note-inline">
                  Chưa có ca nào trong <code>derived/</code>. Chạy lệnh chuyển đổi mẫu:
                  <pre style={{ margin: '6px 0 0', fontSize: 11, whiteSpace: 'pre-wrap' }}>
                    converter/.venv/bin/python converter/convert_case.py nsclc LUNG1-001{'\n'}
                    converter/.venv/bin/python converter/convert_case.py lungdx A0001
                  </pre>
                </div>
              )}
              {derivedStatus === 'ready' &&
                derivedCases.map((item) => (
                  <div key={item.dirName || item.caseId} className="derived-case-card">
                    <div className="derived-case-meta">
                      <div className="derived-case-title">
                        <span>{item.displayName || item.caseId}</span>
                        <span className={`chip ${item.dataset === 'nsclc' ? 'chip-accent' : 'chip-warn'}`} style={{ height: 20, fontSize: 10 }}>
                          {item.dataset === 'nsclc' ? 'NSCLC' : 'Lung-PET-CT-Dx'}
                        </span>
                      </div>
                      <div className="derived-case-sub">
                        {item.shape.join('×')} · {item.spacingMm.map((v) => v.toFixed(2)).join('×')} mm
                        {item.convolutionKernel ? ` · Kernel ${item.convolutionKernel}` : ''}
                      </div>
                      {item.rtstructStatus && <div className="derived-case-sub" style={{ color: 'var(--ok)' }}>{item.rtstructStatus}</div>}
                      {item.xmlStatus && <div className="derived-case-sub" style={{ color: 'var(--warn)' }}>{item.xmlStatus}</div>}
                    </div>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => {
                        onOpenDerived(item);
                        onClose();
                      }}
                    >
                      Mở ca
                    </button>
                  </div>
                ))}
            </div>
          )}

          {tab === 'synthetic' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="note-inline note-inline-warn">
                <strong>Lưu ý:</strong> Các fixture dưới đây đều là <strong>Dữ liệu tổng hợp</strong> chỉ để kiểm thử
                TP/FP/FN, Dice/IoU và trạng thái bảo vệ — không phải kết quả mô hình tác giả.
              </div>

              <div className="action-grid">
                <button
                  type="button"
                  className="action-tile"
                  onClick={() => {
                    onOpenSyntheticDemo();
                    onClose();
                  }}
                >
                  <strong>Ca demo 3 mô hình (TP/FP/FN)</strong>
                  <span>CT phổi tổng hợp 96×96×64 + mask thật + 3 dự đoán với mức Dice tăng dần để test chuyển mô hình giữ lát cắt.</span>
                </button>
                <button
                  type="button"
                  className="action-tile"
                  onClick={() => {
                    onOpenSyntheticBothEmpty();
                    onClose();
                  }}
                >
                  <strong>Ca cả hai mask rỗng</strong>
                  <span>Kiểm thử quy ước hiển thị Dice = “—” và IoU = “—” khi không có voxel u nào ở cả GT lẫn dự đoán.</span>
                </button>
              </div>

              {activeCase && (
                <>
                  <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', marginTop: 4 }}>
                    Tiêm nhanh mask kiểm thử vào ca đang mở ({activeCase.name}):
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {(
                      [
                        ['identical', 'Mask trùng GT (1.000)'],
                        ['empty', 'Mask dự đoán rỗng (0.000)'],
                        ['affine_shift', 'Cùng shape lệch origin +12mm'],
                        ['lr_flip', 'Cùng shape lật trái/phải'],
                        ['probability', 'Probability map (hỏi ngưỡng)'],
                        ['multilabel', 'Mask đa nhãn {0,1,2}'],
                      ] as const
                    ).map(([kind, label]) => (
                      <button
                        key={kind}
                        type="button"
                        className="btn-secondary"
                        style={{ height: 28, fontSize: 11.5 }}
                        onClick={() => {
                          onInjectSyntheticMask(kind);
                          onClose();
                        }}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Đóng
          </button>
          {tab === 'nifti' && (
            <button type="button" className="btn-primary" disabled={!ctFile} onClick={handleOpenNiftiSubmit}>
              Mở trong LungLens
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
