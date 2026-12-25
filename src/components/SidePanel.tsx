import React, {useEffect, useState} from 'react';
import {Layers3, ChartNoAxesColumnIncreasing, ChevronRight} from 'lucide-react';
import {formatMetric} from '../core/metrics';
import type { ActiveCase, DiffLayerVisibility } from '../types';
import { CaseGeometryCard } from './CaseGeometryCard';
import { LayerModelPanel } from './LayerModelPanel';
import { MetricsPanel } from './MetricsPanel';
import type { PredictionAttachOptions } from '../core/inference';

interface SidePanelProps {
  activeCase: ActiveCase | null;
  panelOpen: boolean;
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
  onSelectReference: (id: string) => void;
  onRenamePrediction: (id: string, newLabel: string) => void;
  onRemovePrediction: (id: string) => void;
  onAddPredictionFile: (file: File, userLabel?: string, options?: PredictionAttachOptions) => Promise<boolean>;
  onAttachGtFile: (file: File) => void;
  onOpenGeoDetails: () => void;
}

export const SidePanel: React.FC<SidePanelProps> = (props) => {
  const { activeCase, panelOpen, addMaskRequest } = props;
  const [tab, setTab] = useState<'layers'|'compare'>('layers');
  useEffect(() => { if (addMaskRequest) setTab('layers'); }, [addMaskRequest]);
  const activePred = activeCase?.predictions.find(p => p.id === activeCase.activePredictionId);
  if (!activeCase) return null;
  return (
    <aside className="sidepanel" hidden={!panelOpen} aria-label="Bảng điều khiển ảnh và mô hình">
      <div className="panel-sticky">
        <CaseGeometryCard activeCase={activeCase} onOpenGeoDetails={props.onOpenGeoDetails} />
        <button className="active-metric-summary" type="button" onClick={()=>setTab('compare')} title="Xem chi tiết đối chiếu ca hiện tại">
          <div className="active-metric-label"><strong title={activePred?.label}>{activePred?.label || 'Chưa có dự đoán'}</strong><span>Chỉ số ca này</span></div>
          <div className="active-metric-values"><div><span>Dice</span><strong>{formatMetric(activePred?.metrics?.dice ?? null)}</strong></div><div><span>IoU</span><strong>{formatMetric(activePred?.metrics?.iou ?? null)}</strong></div><ChevronRight size={13} className="metric-detail-arrow"/></div>
        </button>
        <div className="panel-tabs" role="group" aria-label="Chọn bảng điều khiển">
          <button type="button" aria-pressed={tab==='layers'} className={tab==='layers'?'active':''} onClick={()=>setTab('layers')}><Layers3 size={14}/> Lớp ảnh</button>
          <button type="button" aria-pressed={tab==='compare'} className={tab==='compare'?'active':''} onClick={()=>setTab('compare')}><ChartNoAxesColumnIncreasing size={14}/> Đối chiếu</button>
        </div>
      </div>
      <div className="panel-tab-content" hidden={tab !== 'layers'}>
      <LayerModelPanel
        activeCase={activeCase}
        addMaskRequest={addMaskRequest}
        showGt={props.showGt}
        onToggleGt={props.onToggleGt}
        showPred={props.showPred}
        onTogglePred={props.onTogglePred}
        diffMode={props.diffMode}
        onToggleDiffMode={props.onToggleDiffMode}
        diffVisibility={props.diffVisibility}
        onToggleDiffLayer={props.onToggleDiffLayer}
        overlayOpacity={props.overlayOpacity}
        onOpacityChange={props.onOpacityChange}
        showXmlBoxes={props.showXmlBoxes}
        onToggleXmlBoxes={props.onToggleXmlBoxes}
        onSelectPrediction={props.onSelectPrediction}
        onRenamePrediction={props.onRenamePrediction}
        onRemovePrediction={props.onRemovePrediction}
        onAddPredictionFile={props.onAddPredictionFile}
        onAttachGtFile={props.onAttachGtFile}
      />
      </div>
      <div className="panel-tab-content" hidden={tab !== 'compare'}>
      <MetricsPanel
        activeCase={activeCase}
        onSelectPrediction={props.onSelectPrediction}
        onSelectReference={props.onSelectReference}
      />
      </div>
      </aside>
  );
};
