import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Database, FlaskConical, Upload, X } from 'lucide-react';
import { useCaseStore } from './state/useCaseStore';
import { TopBar, type WindowPresetId } from './components/TopBar';
import { StatusBar } from './components/StatusBar';
import { SidePanel } from './components/SidePanel';
import { OpenCaseModal } from './components/OpenCaseModal';
import { MaskConversionPrompt } from './components/MaskConversionPrompt';
import { GeometryDetailsModal } from './components/CaseGeometryCard';
import { NiivueViewport, type ViewLayout } from './viewer/NiivueViewport';
import { HU_PRESETS, wlToMinMax } from './viewer/overlayBridge';
import { WarmSessionProvider } from './components/WarmSessionControl';

const AppWorkspace: React.FC = () => {
  const store = useCaseStore();
  const [layout, setLayout] = useState<ViewLayout>('quad');
  const [show3dRender, setShow3dRender] = useState(false);
  const [showCrosshair, setShowCrosshair] = useState(true);
  const [windowPreset, setWindowPreset] = useState<WindowPresetId>('lung');
  const [customWidth, setCustomWidth] = useState(1500);
  const [customLevel, setCustomLevel] = useState(-600);
  const [showCustomWl, setShowCustomWl] = useState(false);
  const [resetCounter, setResetCounter] = useState(0);

  const [modalOpen, setModalOpen] = useState(false);
  const [modalTab, setModalTab] = useState<'nifti' | 'derived' | 'synthetic'>('nifti');
  const [geoModalOpen, setGeoModalOpen] = useState(false);
  const [panelOpen, setPanelOpen] = useState(() => window.innerWidth >= 1000);
  const [addMaskRequest, setAddMaskRequest] = useState(0);

  useEffect(() => {
    if (!store.activeCase) return;
    if (store.activeCase.ct.hu.isLikelyHu) {
      setWindowPreset('lung');
      setShowCustomWl(false);
    } else {
      setWindowPreset('custom');
      const mn = store.activeCase.ct.hu.min;
      const mx = store.activeCase.ct.hu.max;
      setCustomWidth(Math.max(1, Math.round(mx - mn)));
      setCustomLevel(Math.round((mx + mn) / 2));
      setShowCustomWl(false);
    }
  }, [store.activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const activeWindowMinMax = useMemo(() => store.activeCase
    ? windowPreset === 'lung' && store.activeCase.ct.hu.isLikelyHu
      ? { min: HU_PRESETS.lung.min, max: HU_PRESETS.lung.max }
      : windowPreset === 'soft_tissue' && store.activeCase.ct.hu.isLikelyHu
        ? { min: HU_PRESETS.soft_tissue.min, max: HU_PRESETS.soft_tissue.max }
        : wlToMinMax(customWidth, customLevel)
    : null, [store.activeCase?.ct, windowPreset, customWidth, customLevel]);

  const handleSelectWindowPreset = (preset: WindowPresetId) => {
    setWindowPreset(preset);
    if (preset === 'custom') {
      setShowCustomWl((v) => !v);
    } else {
      const p = HU_PRESETS[preset];
      setCustomWidth(p.windowWidth);
      setCustomLevel(p.windowLevel);
      setShowCustomWl(false);
    }
  };

  const openModalWithTab = useCallback((tab: 'nifti' | 'derived' | 'synthetic') => {
    setModalTab(tab);
    setModalOpen(true);
  }, []);

  const activePending = store.pendingMasks[0] ?? null;

  return (
    <div className="app-shell">
      <TopBar
        activeCase={store.activeCase}
        layout={layout}
        onLayoutChange={setLayout}
        windowPreset={windowPreset}
        onSelectWindowPreset={handleSelectWindowPreset}
        showCrosshair={showCrosshair}
        onToggleCrosshair={() => setShowCrosshair((v) => !v)}
        onResetView={() => setResetCounter((c) => c + 1)}
        onOpenModal={() => openModalWithTab('nifti')}
        onOpenGeoDetails={() => setGeoModalOpen(true)}
        onAddMask={() => { setPanelOpen(true); setAddMaskRequest(v => v+1); }}
        panelOpen={panelOpen}
        onTogglePanel={() => setPanelOpen(v => !v)}
        show3dRender={show3dRender}
        onToggle3dRender={() => { setLayout('quad'); setShow3dRender(v => !v); }}
      />

      {showCustomWl && store.activeCase && (
        <div className="wl-popover">
          <div className="wl-field">
            <label>Width</label>
            <input
              type="number"
              value={customWidth}
              onChange={(e) => setCustomWidth(Math.max(1, Number(e.target.value) || 1))}
            />
          </div>
          <div className="wl-field">
            <label>Level</label>
            <input
              type="number"
              value={customLevel}
              onChange={(e) => setCustomLevel(Number(e.target.value) || 0)}
            />
          </div>
          <button type="button" className="btn-secondary" style={{ height: 28 }} onClick={() => setShowCustomWl(false)}>
            Đóng
          </button>
        </div>
      )}

      {store.error && (
        <div className="alert-banner alert-banner-danger" style={{ borderRadius: 0, borderLeft: 'none', borderRight: 'none' }}>
          <div className="alert-banner-main">
            <AlertTriangle size={14} />
            <span>{store.error}</span>
          </div>
          <button type="button" className="slice-tile-expand" style={{ color: 'var(--danger)' }} onClick={store.clearError} aria-label="Đóng thông báo lỗi">
            <X size={14} />
          </button>
        </div>
      )}

      <div className={`workspace ${panelOpen ? 'panel-open' : 'panel-closed'}`}>
        <div className="viewport-column" style={{ position: 'relative' }}>
          {store.activeCase ? (
            <NiivueViewport
              activeCase={store.activeCase}
              layout={layout}
              onLayoutChange={setLayout}
              show3dRender={show3dRender}
              onToggle3dRender={() => setShow3dRender((v) => !v)}
              showCrosshair={showCrosshair}
              windowMinMax={activeWindowMinMax}
              showGt={store.showGt}
              showPred={store.showPred}
              diffMode={store.diffMode}
              diffVisibility={store.diffVisibility}
              overlayOpacity={store.overlayOpacity}
              showXmlBoxes={store.showXmlBoxes}
              resetCounter={resetCounter}
            />
          ) : (
            <>
              <div className="empty-state">
                <div className="empty-card">
                  <div className="empty-heading"><h1>Chưa mở ca CT</h1><p>Chọn ảnh NIfTI để xem mặt cắt và đối chiếu mask.</p></div>
                  <button type="button" className="btn-primary empty-primary" onClick={() => openModalWithTab('nifti')}><Upload size={15}/> Mở CT (.nii / .nii.gz)</button>
                  <div className="empty-secondary">
                    <button type="button" className="link-btn" onClick={() => openModalWithTab('derived')}><Database size={14}/> Ca DICOM đã chuyển đổi</button>
                    <button type="button" className="link-btn" onClick={store.openSyntheticDemo}><FlaskConical size={14}/> Ca kiểm thử tổng hợp</button>
                  </div>
                </div>
              </div>
              <StatusBar />
            </>
          )}

          {store.isLoading && (
            <div className="loading-overlay" role="status" aria-live="polite">
              <div className="spinner" />
              <span>{store.loadingMessage || 'Đang nạp volume...'}</span>
            </div>
          )}
        </div>

        <SidePanel
          activeCase={store.activeCase}
          addMaskRequest={addMaskRequest}
          panelOpen={panelOpen}
          showGt={store.showGt}
          onToggleGt={() => store.setShowGt((v) => !v)}
          showPred={store.showPred}
          onTogglePred={() => store.setShowPred((v) => !v)}
          diffMode={store.diffMode}
          onToggleDiffMode={store.setDiffMode}
          diffVisibility={store.diffVisibility}
          onToggleDiffLayer={store.toggleDiffLayer}
          overlayOpacity={store.overlayOpacity}
          onOpacityChange={store.setOverlayOpacity}
          showXmlBoxes={store.showXmlBoxes}
          onToggleXmlBoxes={() => store.setShowXmlBoxes((v) => !v)}
          onSelectPrediction={store.selectActivePrediction}
          onSelectReference={store.selectReferenceModel}
          onRenamePrediction={store.renamePrediction}
          onRemovePrediction={store.removePrediction}
          onAddPredictionFile={store.attachPredictionFile}
          onAttachGtFile={store.attachGtFile}
          onOpenGeoDetails={() => setGeoModalOpen(true)}
        />
      </div>

      {modalOpen && (
        <OpenCaseModal
          initialTab={modalTab}
          activeCase={store.activeCase}
          onClose={() => setModalOpen(false)}
          onOpenNifti={store.openNiftiCase}
          onOpenDerived={store.openDerivedCase}
          onOpenSyntheticDemo={store.openSyntheticDemo}
          onOpenSyntheticBothEmpty={store.openSyntheticBothEmpty}
          onInjectSyntheticMask={store.injectSyntheticTestMask}
        />
      )}

      {activePending && (
        <MaskConversionPrompt
          pending={activePending}
          onConfirm={store.confirmPendingMask}
          onDismiss={store.dismissPendingMask}
        />
      )}

      {geoModalOpen && store.activeCase && (
        <GeometryDetailsModal activeCase={store.activeCase} onClose={() => setGeoModalOpen(false)} />
      )}
    </div>
  );
};

export const App:React.FC=()=> <WarmSessionProvider><AppWorkspace/></WarmSessionProvider>;
export default App;
