import React, { useCallback, useEffect, useRef, useState } from 'react';
import { MULTIPLANAR_TYPE, Niivue, NVImage, SHOW_RENDER, SLICE_TYPE } from '@niivue/niivue';
import { Maximize2, Minimize2 } from 'lucide-react';
import type { ActiveCase, DiffLayerVisibility } from '../types';
import { serializeNifti1 } from '../core/nifti';
import { invertAffine4x4, transformPoint } from '../core/geometry';
import {
  buildOverlayDrawLut,
  buildPermRasLookup,
  writeOrientedOverlayBitmap,
  type PermRasLookup,
} from './overlayBridge';
import { XmlBoxOverlay, type ScreenSliceRect } from './xmlBoxOverlay';
import { findInitialFocusVoxel, buildMprLayout, getMprOrientation } from './viewportGeometry';

export type ViewLayout = 'quad' | 'axial' | 'coronal' | 'sagittal';

interface NiivueViewportProps {
  activeCase: ActiveCase;
  layout: ViewLayout;
  onLayoutChange: (layout: ViewLayout) => void;
  show3dRender: boolean;
  onToggle3dRender: () => void;
  showCrosshair: boolean;
  windowMinMax: { min: number; max: number } | null;
  showGt: boolean;
  showPred: boolean;
  diffMode: boolean;
  diffVisibility: DiffLayerVisibility;
  overlayOpacity: number;
  showXmlBoxes: boolean;
  resetCounter: number;
}

const SLICE_TYPE_MAP: Record<ViewLayout, SLICE_TYPE> = {
  quad: SLICE_TYPE.MULTIPLANAR,
  axial: SLICE_TYPE.AXIAL,
  coronal: SLICE_TYPE.CORONAL,
  sagittal: SLICE_TYPE.SAGITTAL,
};

const SLICE_LABELS: Record<number, { vi: string; axis: string }> = {
  0: { vi: 'Axial', axis: 'Z' },
  1: { vi: 'Coronal', axis: 'Y' },
  2: { vi: 'Sagittal', axis: 'X' },
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function slicesEqual(a: ScreenSliceRect[], b: ScreenSliceRect[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].axCorSag !== b[i].axCorSag) return false;
    for (let k = 0; k < 4; k++) {
      if (Math.abs(a[i].leftTopWidthHeight[k] - b[i].leftTopWidthHeight[k]) > 0.5) return false;
    }
    for (let k = 0; k < 2; k++) {
      if (Math.abs(a[i].leftTopMM[k] - b[i].leftTopMM[k]) > 0.05) return false;
      if (Math.abs(a[i].fovMM[k] - b[i].fovMM[k]) > 0.05) return false;
    }
  }
  return true;
}

export const NiivueViewport: React.FC<NiivueViewportProps> = ({
  activeCase,
  layout,
  onLayoutChange,
  show3dRender,
  showCrosshair,
  windowMinMax,
  showGt,
  showPred,
  diffMode,
  diffVisibility,
  overlayOpacity,
  showXmlBoxes,
  resetCounter,
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const nvRef = useRef<Niivue | null>(null);
  const loadedCaseIdRef = useRef<string | null>(null);
  const permLookupRef = useRef<PermRasLookup | null>(null);
  const invAffineRef = useRef<ReturnType<typeof invertAffine4x4>>(null);
  const activeCaseRef = useRef<ActiveCase>(activeCase);
  activeCaseRef.current = activeCase;
  // Read the latest options from asynchronous volume-loading/resize callbacks.
  const settingsRef = useRef({ layout, show3dRender, windowMinMax, showCrosshair, showGt, showPred, diffMode, diffVisibility, overlayOpacity, showXmlBoxes });
  settingsRef.current = { layout, show3dRender, windowMinMax, showCrosshair, showGt, showPred, diffMode, diffVisibility, overlayOpacity, showXmlBoxes };
  const mprOrientationRef = useRef<'wide' | 'portrait' | null>(null);
  const lutKeyRef = useRef<string | null>(null);
  const [nvReady, setNvReady] = useState(false);
  const [loadedCaseId, setLoadedCaseId] = useState<string | null>(null);

  // Direct DOM refs for 60 FPS scroll/drag updates (ZERO React re-renders on mouse move/wheel!)
  const voxRef = useRef<[number, number, number]>([0, 0, 0]);
  const sliderAxRef = useRef<HTMLInputElement | null>(null);
  const sliderCorRef = useRef<HTMLInputElement | null>(null);
  const sliderSagRef = useRef<HTMLInputElement | null>(null);
  const valAxRef = useRef<HTMLSpanElement | null>(null);
  const valCorRef = useRef<HTMLSpanElement | null>(null);
  const valSagRef = useRef<HTMLSpanElement | null>(null);
  const tileValAxRef = useRef<HTMLSpanElement | null>(null);
  const tileValCorRef = useRef<HTMLSpanElement | null>(null);
  const tileValSagRef = useRef<HTMLSpanElement | null>(null);
  const statusVoxRef = useRef<HTMLElement | null>(null);
  const statusMmRef = useRef<HTMLElement | null>(null);
  const statusHuRef = useRef<HTMLElement | null>(null);
  const rafHudIdRef = useRef<number | null>(null);
  const screenSlicesRef = useRef<ScreenSliceRect[]>([]);

  // Minimal React state: only updated when tile layout changes or XML boxes need slice redraw
  const [xmlVoxelPos, setXmlVoxelPos] = useState<[number, number, number]>([0, 0, 0]);
  const [screenSlices, setScreenSlices] = useState<ScreenSliceRect[]>([]);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  const [dpr, setDpr] = useState(() => (typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1));
  const [loadErr, setLoadErr] = useState<string | null>(null);


  const shape = activeCase.ct.header.shape;
  const activePred = activeCase.predictions.find((p) => p.id === activeCase.activePredictionId) ?? null;
  const total = shape[0] * shape[1] * shape[2];
  // Depend on actual mask data (not labels, metadata objects or array identity).
  // Geometry must be validated before using a native-grid mask for drawing.
  const gtData = activeCase.gtGeometry?.valid && activeCase.gt?.data.length === total ? activeCase.gt.data : null;
  const predData = activePred?.geometryVsCt.valid && activePred.mask.data.length === total ? activePred.mask.data : null;
  const canDiff = Boolean(gtData && predData && activePred?.geometryVsGt?.valid);
  const [nx, ny, nz] = shape;
  const loaded = loadedCaseId === activeCase.id;
  const min = windowMinMax?.min;
  const max = windowMinMax?.max;
  const { tp, fp, fn } = diffVisibility;

  const syncTileGeometry = useCallback(() => {
    const nv = nvRef.current;
    const canvas = canvasRef.current;
    if (!nv || !canvas) return;
    // NiiVue owns the resize observer/GPU resize. Here only synchronize the HUD,
    // rebuilding the MPR tile plan if the viewport crosses the portrait breakpoint.
    const orientation = getMprOrientation(canvas.clientWidth, canvas.clientHeight);
    const settings = settingsRef.current;
    if (nv.volumes.length && settings.layout === 'quad' && !settings.show3dRender &&
        orientation !== mprOrientationRef.current) {
      mprOrientationRef.current = orientation;
      nv.setCustomLayout(buildMprLayout(canvas.clientWidth, canvas.clientHeight));
    }
    const currentDpr = canvas.width / Math.max(1, canvas.clientWidth) || 1;
    setDpr((prev) => (prev === currentDpr ? prev : currentDpr));
    setCanvasSize((prev) =>
      prev.width === canvas.clientWidth && prev.height === canvas.clientHeight
        ? prev
        : { width: canvas.clientWidth, height: canvas.clientHeight },
    );

    const nextSlices: ScreenSliceRect[] = (nv.screenSlices ?? []).map((s) => ({
      leftTopWidthHeight: [...s.leftTopWidthHeight],
      axCorSag: s.axCorSag,
      sliceFrac: s.sliceFrac,
      AxyzMxy: [...s.AxyzMxy],
      leftTopMM: [...s.leftTopMM],
      fovMM: [...s.fovMM],
    }));

    if (!slicesEqual(screenSlicesRef.current, nextSlices)) {
      screenSlicesRef.current = nextSlices;
      setScreenSlices(nextSlices);
    }
  }, []);

  const scheduleTileSync = useCallback(() => {
    if (rafHudIdRef.current !== null) return;
    rafHudIdRef.current = requestAnimationFrame(() => {
      rafHudIdRef.current = null;
      syncTileGeometry();
    });
  }, [syncTileGeometry]);

  const updateCursorDom = useCallback(
    (locData?: unknown) => {
      const nv = nvRef.current;
      const curCase = activeCaseRef.current;
      if (!nv || nv.volumes.length === 0 || loadedCaseIdRef.current !== curCase.id) return;

      const d = locData as { mm?: number[]; vox?: number[]; values?: Array<{ value?: number }> } | undefined;
      const frac = nv.scene.crosshairPos;
      const mmVec = d?.mm && d.mm.length >= 3 ? d.mm : nv.frac2mm(frac, 0);
      const mm: [number, number, number] = [mmVec[0], mmVec[1], mmVec[2]];

      const inv = invAffineRef.current;
      const [nx, ny, nz] = curCase.ct.header.shape;
      let vox: [number, number, number];
      if (inv) {
        const tv = transformPoint(inv, mm);
        vox = [
          clamp(Math.round(tv[0]), 0, nx - 1),
          clamp(Math.round(tv[1]), 0, ny - 1),
          clamp(Math.round(tv[2]), 0, nz - 1),
        ];
      } else if (d?.vox && d.vox.length >= 3) {
        vox = [
          clamp(Math.round(d.vox[0]), 0, nx - 1),
          clamp(Math.round(d.vox[1]), 0, ny - 1),
          clamp(Math.round(d.vox[2]), 0, nz - 1),
        ];
      } else {
        vox = [
          clamp(Math.round(frac[0] * (nx - 1)), 0, nx - 1),
          clamp(Math.round(frac[1] * (ny - 1)), 0, ny - 1),
          clamp(Math.round(frac[2] * (nz - 1)), 0, nz - 1),
        ];
      }

      voxRef.current = vox;

      // Read HU directly from NiiVue location value or volume getValue (zero duplicate CT buffer in RAM!)
      let huVal: number | null = null;
      if (d?.values && d.values.length > 0 && typeof d.values[0]?.value === 'number' && Number.isFinite(d.values[0].value)) {
        huVal = d.values[0].value;
      } else if (typeof nv.volumes[0]?.getValue === 'function') {
        const v = nv.volumes[0].getValue(vox[0], vox[1], vox[2]);
        if (typeof v === 'number' && Number.isFinite(v)) huVal = v;
      } else if (curCase.ct.data) {
        const v = curCase.ct.data[vox[0] + nx * (vox[1] + ny * vox[2])];
        if (Number.isFinite(v)) huVal = v;
      }

      // Direct DOM mutation — ZERO React reconciliation cost while scrolling!
      if (sliderAxRef.current) sliderAxRef.current.value = String(vox[2]);
      if (sliderCorRef.current) sliderCorRef.current.value = String(vox[1]);
      if (sliderSagRef.current) sliderSagRef.current.value = String(vox[0]);

      const axTxt = `${vox[2] + 1}/${nz}`;
      const corTxt = `${vox[1] + 1}/${ny}`;
      const sagTxt = `${vox[0] + 1}/${nx}`;
      if (valAxRef.current) valAxRef.current.textContent = axTxt;
      if (valCorRef.current) valCorRef.current.textContent = corTxt;
      if (valSagRef.current) valSagRef.current.textContent = sagTxt;
      if (tileValAxRef.current) tileValAxRef.current.textContent = `Axial · ${axTxt}`;
      if (tileValCorRef.current) tileValCorRef.current.textContent = `Coronal · ${corTxt}`;
      if (tileValSagRef.current) tileValSagRef.current.textContent = `Sagittal · ${sagTxt}`;

      if (statusVoxRef.current) statusVoxRef.current.textContent = `(${vox[0]}, ${vox[1]}, ${vox[2]})`;
      if (statusMmRef.current) {
        statusMmRef.current.textContent = `(${mm[0].toFixed(1)}, ${mm[1].toFixed(1)}, ${mm[2].toFixed(1)})`;
      }
      if (statusHuRef.current) {
        const unit = curCase.ct.hu.isLikelyHu ? ' HU' : '';
        statusHuRef.current.textContent = huVal !== null ? `${Math.round(huVal)}${unit}` : '—';
      }

      // Only trigger SVG React state update when verified XML boxes exist
      if (settingsRef.current.showXmlBoxes && curCase.xmlBoxes?.verified) {
        setXmlVoxelPos((prev) =>
          prev[0] === vox[0] && prev[1] === vox[1] && prev[2] === vox[2] ? prev : vox,
        );
      }
      scheduleTileSync();
    },
    [scheduleTileSync],
  );

  // 1. Initialize a single NiiVue instance; await attach before loading. Deferring
  // init by a microtask prevents React StrictMode's disposable mount from creating
  // a second WebGL renderer on the same canvas.
  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;
    let disposed = false;
    let nv: Niivue | null = null;
    let ro: ResizeObserver | null = null;
    const handleGeometrySync = () => scheduleTileSync();
    const handlePointerMove = (e: PointerEvent) => {
      if (e.buttons || e.pointerType === 'touch') scheduleTileSync();
    };

    const initialize = async () => {
      if (disposed) return;
      nv = new Niivue({
        backColor: [0.027, 0.043, 0.063, 1],
        crosshairColor: [0.42, 0.73, 1, 0.9],
        crosshairWidth: 0.18,
        crosshairWidthUnit: 'percent',
        crosshairGap: 6,
        show3Dcrosshair: false,
        isOrientCube: false,
        isCornerOrientationText: true,
        isRadiologicalConvention: true,
        isNearestInterpolation: true,
        isSliceMM: true,
        multiplanarLayout: MULTIPLANAR_TYPE.GRID,
        multiplanarEqualSize: true,
        multiplanarPadPixels: 8,
        multiplanarShowRender: SHOW_RENDER.NEVER,
        isResizeCanvas: true,
        textHeight: 0.027,
        logLevel: 'error',
      });
      try {
        await nv.attachToCanvas(canvas);
        if (disposed) {
          nv.cleanup();
          return;
        }
        nvRef.current = nv;
        nv.onLocationChange = (data: unknown) => updateCursorDom(data);
        // NiiVue already performs all resizing/redrawing. Observe only to update
        // HTML/SVG overlays on the next animation frame, not to resize again.
        ro = new ResizeObserver(handleGeometrySync);
        ro.observe(stage);
        canvas.addEventListener('wheel', handleGeometrySync, { passive: true });
        canvas.addEventListener('pointerup', handleGeometrySync, { passive: true });
        canvas.addEventListener('pointermove', handlePointerMove, { passive: true });
        setNvReady(true);
      } catch (err) {
        nv.cleanup();
        if (!disposed) setLoadErr(err instanceof Error ? err.message : 'Không thể khởi tạo bộ xem CT.');
      }
    };
    void Promise.resolve().then(initialize);

    return () => {
      disposed = true;
      ro?.disconnect();
      if (rafHudIdRef.current !== null) cancelAnimationFrame(rafHudIdRef.current);
      rafHudIdRef.current = null;
      canvas.removeEventListener('wheel', handleGeometrySync);
      canvas.removeEventListener('pointerup', handleGeometrySync);
      canvas.removeEventListener('pointermove', handlePointerMove);
      if (nv) {
        nv.cleanup();
        try {
          if (nv.drawBitmap) nv.closeDrawing();
          while (nv.volumes.length) nv.removeVolumeByIndex(nv.volumes.length - 1);
        } catch {
          // Cleanup is best effort when the WebGL context is already lost.
        }
      }
      nvRef.current = null;
      permLookupRef.current = null;
      loadedCaseIdRef.current = null;
      mprOrientationRef.current = null;
      lutKeyRef.current = null;
    };
  }, [scheduleTileSync, updateCursorDom]);

  // 2. Load/parse one CT, NOT on unrelated React prop changes. Stage NVImage before
  // adding to scene: an old async parse can never overwrite a newer case.
  useEffect(() => {
    const nv = nvRef.current;
    if (!nvReady || !nv || loadedCaseIdRef.current === activeCase.id) return;
    let cancelled = false;
    setLoadErr(null);
    setLoadedCaseId(null);
    loadedCaseIdRef.current = null;
    permLookupRef.current = null;
    screenSlicesRef.current = [];
    setScreenSlices([]);
    const caseBeingLoaded = activeCase;
    const loadCase = async () => {
      try {
        if (nv.drawBitmap) nv.closeDrawing();
        while (nv.volumes.length) nv.removeVolumeByIndex(nv.volumes.length - 1);
        const ct = caseBeingLoaded.ct;
        const cleanName = ct.fileName.replace(/\.gz$/i, '');
        const name = cleanName.endsWith('.nii') ? cleanName : `${cleanName}.nii`;
        const initialWl = settingsRef.current.windowMinMax;
        const opts = { colormap: 'gray', cal_min: initialWl?.min, cal_max: initialWl?.max };
        let image: NVImage;
        if (ct.niftiBuffer?.byteLength) {
          image = await NVImage.loadFromUrl({ url: ct.niftiBuffer, name, ...opts });
        } else if (ct.rawFile) {
          image = await NVImage.loadFromFile({ file: ct.rawFile, ...opts });
        } else if (ct.data) {
          const buf = serializeNifti1(ct.data, ct.header.shape, ct.header.affine, ct.fileName);
          image = await NVImage.loadFromUrl({ url: buf, name, ...opts });
        } else {
          throw new Error('Không tìm thấy dữ liệu CT để mở.');
        }

        if (cancelled || nvRef.current !== nv || activeCaseRef.current.id !== caseBeingLoaded.id) return;
        const latest = activeCaseRef.current;
        const settings = settingsRef.current;
        if (settings.windowMinMax) {
          image.cal_min = settings.windowMinMax.min;
          image.cal_max = settings.windowMinMax.max;
        }
        nv.drawOpacity = settings.overlayOpacity;
        nv.opts.crosshairWidth = settings.showCrosshair ? 0.18 : 0;
        nv.opts.multiplanarShowRender = settings.show3dRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER;
        nv.opts.sliceType = SLICE_TYPE_MAP[settings.layout];
        // Add only after options are configured; addVolume performs one GL volume upload.
        nv.addVolume(image);
        loadedCaseIdRef.current = latest.id;
        invAffineRef.current = invertAffine4x4(ct.header.affine);
        const perm = Array.isArray(image.permRAS) && image.permRAS.length >= 3 ? image.permRAS : [1, 2, 3];
        permLookupRef.current = buildPermRasLookup(ct.header.shape, perm);
        // Local file handles and synthetic voxels are reload sources; no extra
        // uncompressed CT copy after successful upload. Keep one buffer for
        // derived volumes without another source.
        if (ct.rawFile || ct.data) ct.niftiBuffer = undefined;
        const focusVox = findInitialFocusVoxel(latest);
        const frac = nv.mm2frac(transformPoint(ct.header.affine, focusVox), 0);
        nv.scene.crosshairPos = [clamp(frac[0], 0, 1), clamp(frac[1], 0, 1), clamp(frac[2], 0, 1)];
        nv.scene.pan2Dxyzmm = [0, 0, 0, 1];
        mprOrientationRef.current = null;
        setLoadedCaseId(latest.id);
        updateCursorDom();
      } catch (err) {
        if (!cancelled) setLoadErr(err instanceof Error ? err.message : 'Không thể nạp volume CT vào NiiVue.');
      }
    };
    void loadCase();
    return () => { cancelled = true; };
    // Volume objects are immutable for a given case; use the id, not mask/metadata.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeCase.id, nvReady]);

  // 3. Rebuild the drawing only when the active mask *data* or verified pairing
  // changes. Switching labels, visibility or opacity does not allocate a bitmap.
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !loaded || nv.volumes.length === 0) return;
    if (!gtData && !predData) {
      if (nv.drawBitmap) nv.closeDrawing();
      return;
    }
    const backDims = nv.volumes[0].dims;
    if (!backDims || backDims[1] * backDims[2] * backDims[3] !== total) return;
    const savedCrosshair: [number, number, number] = [...nv.scene.crosshairPos] as [number, number, number];
    const savedPan: [number, number, number, number] = [...nv.scene.pan2Dxyzmm] as [number, number, number, number];
    if (!nv.drawBitmap || nv.drawBitmap.length !== total) {
      nv.createEmptyDrawing();
      // Read-only overlays never use NiiVue's click-to-segment preview; free
      // the extra full-volume allocation after the public allocator has run.
      nv.clickToSegmentGrowingBitmap = null;
    }
    if (!nv.drawBitmap) return;
    const lookup = permLookupRef.current ?? buildPermRasLookup([nx, ny, nz],
      Array.isArray(nv.volumes[0].permRAS) ? nv.volumes[0].permRAS : [1, 2, 3]);
    permLookupRef.current = lookup;
    writeOrientedOverlayBitmap(nv.drawBitmap, gtData, predData, canDiff, [nx, ny, nz], lookup);
    nv.drawClearAllUndoBitmaps();
    nv.refreshDrawing(false);
    nv.scene.crosshairPos = savedCrosshair;
    nv.scene.pan2Dxyzmm = savedPan;
    nv.drawScene();
    scheduleTileSync();
  }, [loaded, activeCase.id, gtData, predData, canDiff, nx, ny, nz, total, scheduleTileSync]);

  // 4. Small LUT upload + one draw, no expensive CT re-upload.
  // refreshColormaps is necessary: changing drawLut alone only mutates JS.
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !loaded || !nv.volumes.length) return;
    const key = [activeCase.id, showGt, showPred, canDiff && diffMode, tp, fp, fn].join(':');
    if (lutKeyRef.current !== key) {
      nv.drawLut = buildOverlayDrawLut({ showGt, showPred, diffMode: canDiff && diffMode, diffVisibility: { tp, fp, fn } });
      nv.refreshColormaps();
      lutKeyRef.current = key;
    }
    nv.drawOpacity = overlayOpacity;
    nv.drawScene();
  }, [loaded, activeCase.id, showGt, showPred, diffMode, canDiff, tp, fp, fn, overlayOpacity]);

  // 5. Only window/level changes require a CT volume update. The caller
  // may construct a new min/max object on every React render.
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !loaded || !nv.volumes.length || min === undefined || max === undefined) return;
    if (nv.volumes[0].cal_min === min && nv.volumes[0].cal_max === max) return;
    nv.volumes[0].cal_min = min;
    nv.volumes[0].cal_max = max;
    nv.updateGLVolume();
  }, [loaded, activeCase.id, min, max]);

  // 6. Small NiiVue setter already redraws.
  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !loaded) return;
    const width = showCrosshair ? 0.18 : 0;
    if (nv.opts.crosshairWidth !== width) nv.setCrosshairWidth(width);
  }, [loaded, showCrosshair]);

  // 7. One canvas, three planes; axial hero, reversible single-plane zoom.
  useEffect(() => {
    const nv = nvRef.current;
    const canvas = canvasRef.current;
    if (!nv || !canvas || !loaded) return;
    nv.opts.multiplanarShowRender = show3dRender ? SHOW_RENDER.ALWAYS : SHOW_RENDER.NEVER;
    nv.opts.sliceType = SLICE_TYPE_MAP[layout];
    if (layout === 'quad' && !show3dRender) {
      mprOrientationRef.current = getMprOrientation(canvas.clientWidth, canvas.clientHeight);
      nv.setCustomLayout(buildMprLayout(canvas.clientWidth, canvas.clientHeight));
    } else {
      mprOrientationRef.current = null;
      if (nv.getCustomLayout()) nv.clearCustomLayout();
      else nv.drawScene();
    }
    scheduleTileSync();
  }, [loaded, activeCase.id, layout, show3dRender, scheduleTileSync]);

  // 8. Reset view without re-scanning a large GT mask or updating CT texture
  // unless a manually changed window actually differs.
  useEffect(() => {
    if (!resetCounter) return;
    const nv = nvRef.current;
    const currentCase = activeCaseRef.current;
    if (!nv || loadedCaseIdRef.current !== currentCase.id || !nv.volumes.length) return;
    const focusVox = findInitialFocusVoxel(currentCase);
    const frac = nv.mm2frac(transformPoint(currentCase.ct.header.affine, focusVox), 0);
    nv.scene.crosshairPos = [clamp(frac[0], 0, 1), clamp(frac[1], 0, 1), clamp(frac[2], 0, 1)];
    nv.scene.pan2Dxyzmm = [0, 0, 0, 1];
    const wl = settingsRef.current.windowMinMax;
    if (wl && (nv.volumes[0].cal_min !== wl.min || nv.volumes[0].cal_max !== wl.max)) {
      nv.volumes[0].cal_min = wl.min;
      nv.volumes[0].cal_max = wl.max;
      nv.updateGLVolume();
    } else {
      nv.drawScene();
    }
    updateCursorDom();
    scheduleTileSync();
  }, [resetCounter, updateCursorDom, scheduleTileSync]);

  // Show XML boxes at the current cursor even if they were off during scrolling.
  useEffect(() => {
    if (showXmlBoxes) setXmlVoxelPos([...voxRef.current]);
  }, [showXmlBoxes]);

  const setAxisSlice = (axis: 0 | 1 | 2, idx: number) => {
    const nv = nvRef.current;
    if (!nv || !loaded || nv.volumes.length === 0) return;
    const nextVox: [number, number, number] = [...voxRef.current] as [number, number, number];
    nextVox[axis] = clamp(idx, 0, shape[axis] - 1);
    const worldMM = transformPoint(activeCase.ct.header.affine, nextVox);
    const frac = nv.mm2frac(worldMM, 0);
    nv.scene.crosshairPos = [clamp(frac[0], 0, 1), clamp(frac[1], 0, 1), clamp(frac[2], 0, 1)];
    nv.drawScene();
    updateCursorDom();
  };

  const orient = activeCase.ct.orientationCodes.join('');

  return (
    <div className="viewport-column">
      <div className="canvas-stage" ref={stageRef}>
        <canvas ref={canvasRef} className="niivue-canvas" />

        {!loaded && !loadErr && (
          <div className="loading-overlay" role="status">
            <span>Đang nạp ảnh CT vào bộ xem…</span>
          </div>
        )}
        {loadErr && (
          <div className="loading-overlay">
            <span style={{ color: 'var(--danger)' }}>Lỗi nạp volume: {loadErr}</span>
          </div>
        )}

        <XmlBoxOverlay
          boxes={activeCase.xmlBoxes}
          visible={loaded && showXmlBoxes}
          affine={activeCase.ct.header.affine}
          voxelPos={xmlVoxelPos}
          screenSlices={screenSlices}
          canvasSize={canvasSize}
          dpr={dpr}
        />

        <div className="slice-hud-layer">
          {screenSlices.map((slice, idx) => {
            const info = SLICE_LABELS[slice.axCorSag];
            if (!info) return null;
            let left = slice.leftTopWidthHeight[0];
            const top = slice.leftTopWidthHeight[1];
            const width = slice.leftTopWidthHeight[2];
            if (width < 0) left += width;
            const cssLeft = Math.max(8, left / dpr + 26);
            const cssTop = Math.max(6, top / dpr + 4);
            const targetLayout: ViewLayout =
              slice.axCorSag === 0 ? 'axial' : slice.axCorSag === 1 ? 'coronal' : 'sagittal';
            const isMax = layout === targetLayout;
            const labelRef =
              slice.axCorSag === 0 ? tileValAxRef : slice.axCorSag === 1 ? tileValCorRef : tileValSagRef;
            const initText =
              slice.axCorSag === 0
                ? `Axial · ${voxRef.current[2] + 1}/${shape[2]}`
                : slice.axCorSag === 1
                  ? `Coronal · ${voxRef.current[1] + 1}/${shape[1]}`
                  : `Sagittal · ${voxRef.current[0] + 1}/${shape[0]}`;

            return (
              <div
                key={`${slice.axCorSag}-${idx}`}
                className="slice-tile-tag"
                style={{ left: cssLeft, top: cssTop }}
              >
                <span ref={labelRef}>{initText}</span>
                <button
                  type="button"
                  className="slice-tile-expand"
                  title={isMax ? 'Thu về 3 mặt cắt' : `Phóng to ${info.vi}`}
                  aria-label={isMax ? 'Thu về 3 mặt cắt' : `Phóng to ${info.vi}`}
                  onClick={() => onLayoutChange(isMax ? 'quad' : targetLayout)}
                >
                  {isMax ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
                </button>
              </div>
            );
          })}

        </div>
      </div>

      {/* Synchronized slice sliders updated via direct DOM refs (0 React re-renders on scroll) */}
      <div className="slice-controls-strip">
        <div className="axis-slider">
          <span className="axis-slider-label">Axial</span>
          <input
            ref={sliderAxRef}
            aria-label="Lát cắt Axial"
            type="range"
            disabled={!loaded}
            min={0}
            max={Math.max(0, shape[2] - 1)}
            defaultValue={0}
            onChange={(e) => setAxisSlice(2, Number(e.target.value))}
          />
          <span ref={valAxRef} className="axis-slider-val">
            1/{shape[2]}
          </span>
        </div>
        <div className="axis-slider">
          <span className="axis-slider-label">Coronal</span>
          <input
            ref={sliderCorRef}
            aria-label="Lát cắt Coronal"
            type="range"
            disabled={!loaded}
            min={0}
            max={Math.max(0, shape[1] - 1)}
            defaultValue={0}
            onChange={(e) => setAxisSlice(1, Number(e.target.value))}
          />
          <span ref={valCorRef} className="axis-slider-val">
            1/{shape[1]}
          </span>
        </div>
        <div className="axis-slider">
          <span className="axis-slider-label">Sagittal</span>
          <input
            ref={sliderSagRef}
            aria-label="Lát cắt Sagittal"
            type="range"
            disabled={!loaded}
            min={0}
            max={Math.max(0, shape[0] - 1)}
            defaultValue={0}
            onChange={(e) => setAxisSlice(0, Number(e.target.value))}
          />
          <span ref={valSagRef} className="axis-slider-val">
            1/{shape[0]}
          </span>
        </div>
      </div>

      {/* Zero-rerender StatusBar owned directly by viewport */}
      <footer className="statusbar">
        <div className="statusbar-left">
          <span className="status-kv">
            Voxel: <strong ref={statusVoxRef}>(0, 0, 0)</strong>
          </span>
          <span className="status-kv">
            RAS mm: <strong ref={statusMmRef}>(0.0, 0.0, 0.0)</strong>
          </span>
          <span className="status-kv">
            {activeCase.ct.hu.isLikelyHu ? 'HU' : 'Giá trị'}: <strong ref={statusHuRef}>—</strong>
          </span>
        </div>
        <div className="statusbar-left">
          <span>
            Trục: <strong>{orient}</strong>
          </span>
          <span>
            {shape.join('×')} · {activeCase.ct.header.spacing.map((s) => s.toFixed(2)).join('×')} mm
          </span>
        </div>
      </footer>
    </div>
  );
};
