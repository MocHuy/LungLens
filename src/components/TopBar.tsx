import React from 'react';
import { AlertTriangle, CheckCircle2, Crosshair, FolderOpen, Grid2x2, PanelRightClose, PanelRightOpen, Plus, RotateCcw, SlidersHorizontal, Box } from 'lucide-react';
import type { ActiveCase, DatasetSource } from '../types';
import type { ViewLayout } from '../viewer/NiivueViewport';
import {WarmSessionControl} from './WarmSessionControl';
export type WindowPresetId = 'lung' | 'soft_tissue' | 'custom';
const SOURCE_LABELS: Record<DatasetSource, string> = { msd:'MSD-Lung', nsclc:'NSCLC', lungdx:'Lung-PET-CT-Dx', local:'NIfTI', synthetic:'Dữ liệu tổng hợp' };
interface TopBarProps {
  activeCase: ActiveCase | null; layout: ViewLayout; onLayoutChange: (l: ViewLayout) => void;
  windowPreset: WindowPresetId; onSelectWindowPreset: (preset: WindowPresetId) => void;
  showCrosshair: boolean; onToggleCrosshair: () => void; onResetView: () => void;
  onOpenModal: () => void; onOpenGeoDetails: () => void;
  onAddMask: () => void; panelOpen: boolean; onTogglePanel: () => void;
  show3dRender: boolean; onToggle3dRender: () => void;
}
export const TopBar: React.FC<TopBarProps> = ({activeCase, layout, onLayoutChange, windowPreset, onSelectWindowPreset, showCrosshair, onToggleCrosshair, onResetView, onOpenModal, onOpenGeoDetails, onAddMask, panelOpen, onTogglePanel, show3dRender, onToggle3dRender}) => {
  const huEnabled = Boolean(activeCase?.ct.hu.isLikelyHu);
  const activePred = activeCase?.predictions.find(p => p.id === activeCase.activePredictionId);
  const mismatch = activeCase && ((activeCase.gtGeometry && !activeCase.gtGeometry.valid) || (activePred && (!activePred.geometryVsCt.valid || (activePred.geometryVsGt && !activePred.geometryVsGt.valid))));
  const verified = activeCase && !mismatch && (activeCase.gtGeometry?.valid || activePred?.geometryVsCt.valid);
  return <>
    <header className="topbar">
      <div className="topbar-group topbar-identity">
        <span className="brand"><img className="brand-mark" src={new URL('../assets/lunglens-mark.svg', import.meta.url).href} alt=""/>LungLens</span>
        <span className="divider-v" />
        <span className="case-title-pill" title={activeCase?.name}>{activeCase?.name || 'Chưa mở ca'}</span>
        {!!activeCase && <span className={`case-source ${activeCase.isSynthetic ? 'synthetic-source' : ''}`}>{SOURCE_LABELS[activeCase.source]}{activeCase.isSynthetic && activeCase.source !== 'synthetic' ? ' · Tổng hợp' : ''}</span>}
        {mismatch ? <button className="chip chip-danger chip-btn" onClick={onOpenGeoDetails} title="Chi tiết lưới"><AlertTriangle size={12}/> Lệch lưới</button> : verified ? <button className="chip chip-ok chip-btn" onClick={onOpenGeoDetails} title="Chi tiết lưới"><CheckCircle2 size={12}/> Lưới khớp</button> : null}
      </div>
      <div className="topbar-group topbar-actions">
        <WarmSessionControl/>
        <button type="button" className="btn-secondary" onClick={onAddMask} disabled={!activeCase} title="Nạp mask thật hoặc mask dự đoán"><Plus size={14}/> Thêm mask</button>
        <button type="button" className="btn-primary" onClick={onOpenModal}><FolderOpen size={14}/> Mở CT</button>
        <button type="button" className="icon-btn" onClick={onTogglePanel} disabled={!activeCase} aria-label={panelOpen ? 'Thu gọn bảng bên phải' : 'Mở bảng bên phải'} title={panelOpen ? 'Thu gọn bảng bên phải' : 'Mở bảng bên phải'} aria-expanded={panelOpen}>{panelOpen ? <PanelRightClose size={17}/> : <PanelRightOpen size={17}/>}</button>
      </div>
    </header>
    {activeCase && <nav className="viewer-toolbar" aria-label="Công cụ xem CT">
      <div className="topbar-group">
        <span className="toolbar-label">Cửa sổ</span>
        <div className="seg-group" title={huEnabled ? 'Cửa sổ HU' : activeCase.ct.hu.reason}>
          <button className={`seg-btn ${windowPreset === 'lung' ? 'active' : ''}`} disabled={!huEnabled} onClick={()=>onSelectWindowPreset('lung')}>Phổi</button>
          <button className={`seg-btn ${windowPreset === 'soft_tissue' ? 'active' : ''}`} disabled={!huEnabled} onClick={()=>onSelectWindowPreset('soft_tissue')}>Mô mềm</button>
          <button className={`seg-btn ${windowPreset === 'custom' ? 'active' : ''}`} onClick={()=>onSelectWindowPreset('custom')} title="Chỉnh Window/Level"><SlidersHorizontal size={12}/> W/L</button>
        </div>
        <span className="divider-v"/>
        <div className="seg-group" aria-label="Bố cục mặt cắt">
          {([{id:'quad',label:'3 mặt cắt'}, {id:'axial',label:'Axial'}, {id:'coronal',label:'Coronal'}, {id:'sagittal',label:'Sagittal'}] as const).map(item=><button key={item.id} type="button" aria-pressed={layout===item.id} className={`seg-btn ${layout===item.id?'active':''}`} onClick={()=>onLayoutChange(item.id)}>{item.id==='quad' && <Grid2x2 size={12}/>}{item.label}</button>)}
        </div>
        <button type="button" className={`icon-btn ${showCrosshair?'active':''}`} onClick={onToggleCrosshair} title="Bật/tắt crosshair đồng bộ" aria-label="Bật/tắt crosshair" aria-pressed={showCrosshair}><Crosshair size={15}/></button>
        <button type="button" className={`icon-btn ${show3dRender?'active':''}`} onClick={onToggle3dRender} title="Bật/tắt hình ảnh 3D" aria-label="Bật/tắt hình ảnh 3D" aria-pressed={show3dRender}><Box size={14}/> 3D</button>
        <button type="button" className="icon-btn" onClick={onResetView} title="Đặt lại zoom và vị trí" aria-label="Đặt lại zoom và vị trí"><RotateCcw size={14}/></button>
      </div>
      <span className="toolbar-hint">Cuộn để đổi lát · Bấm để định vị</span>
    </nav>}
  </>;
};
