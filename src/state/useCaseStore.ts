import { useCallback, useRef, useState } from 'react';
import type {
  ActiveCase,
  BinaryMaskVolume,
  DatasetSource,
  DerivedCaseMeta,
  DiffLayerVisibility,
  MaskConversionChoice,
  PendingMaskInput,
  PredictionLayer,
  PredictionProvenance,
  XmlBoxCollection,
} from '../types';
import { convertMaskToBinary } from '../core/binarize';
import { checkGeometryCompatibility } from '../core/geometry';
import { computeDiffAndMetrics } from '../core/metrics';
import { resolvePredictionLabel } from '../core/modelPresets';
import { mergePredictionLayer, VERIFIED_STUDENT_MODELS } from '../core/predictionProvenance';
import type { PredictionAttachOptions } from '../core/inference';
import { loadCtFromFile, loadMaskFromFile, parseCtNiftiBufferAsync, parseMaskNiftiBufferAsync } from '../core/nifti';
import { createSyntheticBothEmptyCase, createSyntheticDemoCase, createSyntheticPendingMask } from '../core/syntheticFixtures';

export interface LoadNiftiCasePayload {
  ctFile: File;
  gtFile?: File | null;
  predFiles?: Array<{ file: File; userLabel?: string }>;
  source?: DatasetSource;
}

export function useCaseStore() {
  const [activeCase, setActiveCase] = useState<ActiveCase | null>(null);
  const activeCaseRef = useRef(activeCase);
  activeCaseRef.current = activeCase;
  const [pendingMasks, setPendingMasks] = useState<PendingMaskInput[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState('');
  const [error, setError] = useState<string | null>(null);

  // Viewer presentation state (kept across prediction model switches!)
  const [showGt, setShowGt] = useState(true);
  const [showPred, setShowPred] = useState(true);
  const [diffMode, setDiffMode] = useState(true);
  const [diffVisibility, setDiffVisibility] = useState<DiffLayerVisibility>({
    tp: true,
    fp: true,
    fn: true,
  });
  const [overlayOpacity, setOverlayOpacity] = useState(0.62);
  const [showXmlBoxes, setShowXmlBoxes] = useState(true);

  const finalizeAndAttachMask = useCallback(
    (
      baseCase: ActiveCase,
      pending: PendingMaskInput,
      choice: MaskConversionChoice,
      userLabel?: string,
      provenance?: PredictionProvenance,
    ): ActiveCase => {
      const binary: BinaryMaskVolume = convertMaskToBinary(
        pending.rawValues,
        pending.header,
        pending.fileName,
        pending.classification.kind,
        choice,
        { isSynthetic: pending.isSynthetic, sourceNote: pending.sourceNote },
      );

      if (pending.role === 'gt') {
        const gtGeometry = checkGeometryCompatibility(
          baseCase.ct.header,
          binary.header,
          baseCase.ct.fileName,
          binary.fileName,
        );
        // Recompute metrics on all existing predictions against the new GT
        const nextPreds = baseCase.predictions.map((p) => {
          const geometryVsGt = checkGeometryCompatibility(binary.header, p.mask.header, binary.fileName, p.mask.fileName);
          const metrics =
            gtGeometry.valid && p.geometryVsCt.valid && geometryVsGt.valid
              ? computeDiffAndMetrics(binary.data, p.mask.data, baseCase.ct.header.spacing, false).metrics
              : null;
          return { ...p, geometryVsGt, metrics };
        });
        return {
          ...baseCase,
          gt: binary,
          gtGeometry,
          predictions: nextPreds,
        };
      }

      // Prediction role
      const resolved = pending.isSynthetic && pending.suggestedLabel
        ? { label: pending.suggestedLabel, labelSource: 'synthetic' as const }
        : resolvePredictionLabel({
            userLabel: provenance ? undefined : userLabel ?? pending.suggestedLabel,
            trustedMetaLabel: provenance?.source === 'verified-kaggle'
              ? (VERIFIED_STUDENT_MODELS[provenance.modelId as keyof typeof VERIFIED_STUDENT_MODELS]?.label ?? userLabel)
              : provenance ? userLabel : undefined,
            fallbackFileName: pending.fileName,
          });
      const geometryVsCt = checkGeometryCompatibility(
        baseCase.ct.header,
        binary.header,
        baseCase.ct.fileName,
        binary.fileName,
      );
      const geometryVsGt = baseCase.gt
        ? checkGeometryCompatibility(baseCase.gt.header, binary.header, baseCase.gt.fileName, binary.fileName)
        : null;
      const canCompare = Boolean(
        baseCase.gt && baseCase.gtGeometry?.valid && geometryVsCt.valid && geometryVsGt?.valid,
      );
      const metrics =
        canCompare && baseCase.gt
          ? computeDiffAndMetrics(baseCase.gt.data, binary.data, baseCase.ct.header.spacing, false).metrics
          : null;

      const newPred: PredictionLayer = {
        id: pending.id,
        label: resolved.label,
        labelSource: resolved.labelSource,
        provenance,
        mask: binary,
        geometryVsCt,
        geometryVsGt,
        metrics,
        isSynthetic: Boolean(pending.isSynthetic),
      };

      const { predictions, predictionId } = mergePredictionLayer(baseCase.predictions, newPred);
      return {
        ...baseCase,
        predictions,
        activePredictionId: predictionId,
        referenceModelId: baseCase.referenceModelId ?? predictionId,
      };
    },
    [],
  );

  const openNiftiCase = useCallback(
    async ({ ctFile, gtFile, predFiles = [], source = 'local' }: LoadNiftiCasePayload) => {
      setIsLoading(true);
      setLoadingMessage(`Đang đọc ${ctFile.name}...`);
      setError(null);
      setPendingMasks([]);

      try {
        const ct = await loadCtFromFile(ctFile);
        const warnings: string[] = [];
        if (!ct.hu.isLikelyHu) {
          warnings.push(ct.hu.reason);
        }
        if (!ct.header.hasSpatialAffine) {
          warnings.push('File CT thiếu sform/qform — kiểm định không gian vật lý sẽ bị đánh dấu chưa đủ.');
        }

        let nextCase: ActiveCase = {
          id: `local-${ctFile.name}-${Date.now()}`,
          name: ctFile.name.replace(/\.(nii|nii\.gz)$/i, ''),
          source,
          isSynthetic: false,
          ct,
          gt: null,
          gtGeometry: null,
          predictions: [],
          activePredictionId: null,
          referenceModelId: null,
          xmlBoxes: null,
          warnings,
        };

        const queue: PendingMaskInput[] = [];

        if (gtFile) {
          setLoadingMessage(`Đang đọc mask thật ${gtFile.name}...`);
          const parsedGt = await loadMaskFromFile(gtFile, 'gt', `gt-${Date.now()}`);
          if (parsedGt.classification.kind === 'binary') {
            nextCase = finalizeAndAttachMask(nextCase, parsedGt, { mode: 'binary_passthrough' });
          } else {
            queue.push(parsedGt);
          }
        }

        for (let i = 0; i < predFiles.length; i++) {
          const item = predFiles[i];
          setLoadingMessage(`Đang đọc dự đoán ${item.file.name}...`);
          const parsedPred = await loadMaskFromFile(
            item.file,
            'prediction',
            `pred-${Date.now()}-${i}`,
            item.userLabel,
          );
          if (parsedPred.classification.kind === 'binary') {
            nextCase = finalizeAndAttachMask(nextCase, parsedPred, { mode: 'binary_passthrough' }, item.userLabel);
          } else {
            queue.push(parsedPred);
          }
        }

        setActiveCase(nextCase);
        if (queue.length > 0) setPendingMasks(queue);
        setShowGt(true);
        setShowPred(true);
        setDiffMode(true);
        setDiffVisibility({ tp: true, fp: true, fn: true });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể đọc file NIfTI.');
      } finally {
        setIsLoading(false);
        setLoadingMessage('');
      }
    },
    [finalizeAndAttachMask],
  );

  const openDerivedCase = useCallback(
    async (meta: DerivedCaseMeta) => {
      const dir = meta.dirName || meta.caseId;
      setIsLoading(true);
      setLoadingMessage(`Đang nạp ca DICOM đã chuyển đổi ${meta.caseId}...`);
      setError(null);
      setPendingMasks([]);

      try {
        const ctResp = await fetch(`/api/derived/${encodeURIComponent(dir)}/${encodeURIComponent(meta.ctFile)}`);
        if (!ctResp.ok) throw new Error(`Không tải được CT ${meta.ctFile} (HTTP ${ctResp.status}).`);
        const ctBuf = await ctResp.arrayBuffer();
        const ct = await parseCtNiftiBufferAsync(ctBuf, meta.ctFile);

        const warnings = [...(meta.warnings ?? [])];
        if (!ct.hu.isLikelyHu) warnings.push(ct.hu.reason);

        let nextCase: ActiveCase = {
          id: `derived-${dir}-${Date.now()}`,
          name: meta.displayName || meta.caseId,
          source: meta.dataset,
          isSynthetic: false,
          ct,
          gt: null,
          gtGeometry: null,
          predictions: [],
          activePredictionId: null,
          referenceModelId: null,
          xmlBoxes: null,
          warnings,
          derivedMeta: meta,
        };

        if (meta.gtFile) {
          setLoadingMessage(`Đang nạp mask RTSTRUCT ${meta.gtFile}...`);
          const gtResp = await fetch(`/api/derived/${encodeURIComponent(dir)}/${encodeURIComponent(meta.gtFile)}`);
          if (!gtResp.ok) throw new Error(`Không tải được mask thật ${meta.gtFile}.`);
          const gtBuf = await gtResp.arrayBuffer();
          const parsedGt = await parseMaskNiftiBufferAsync(gtBuf, meta.gtFile, 'gt', `gt-derived-${Date.now()}`);
          if (parsedGt.classification.kind === 'binary') {
            nextCase = finalizeAndAttachMask(nextCase, parsedGt, { mode: 'binary_passthrough' });
          } else {
            setPendingMasks((prev) => [...prev, parsedGt]);
          }
        }

        if (meta.boxesFile) {
          setLoadingMessage(`Đang đọc hộp gợi ý XML ${meta.boxesFile}...`);
          const bResp = await fetch(`/api/derived/${encodeURIComponent(dir)}/${encodeURIComponent(meta.boxesFile)}`);
          if (bResp.ok) {
            const boxes = (await bResp.json()) as XmlBoxCollection;
            nextCase = { ...nextCase, xmlBoxes: boxes };
          } else {
            warnings.push(`Không đọc được file hộp XML (${meta.boxesFile}).`);
          }
        }

        setActiveCase(nextCase);
        setShowGt(true);
        setShowPred(true);
        setShowXmlBoxes(true);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể nạp ca DICOM đã chuyển đổi.');
      } finally {
        setIsLoading(false);
        setLoadingMessage('');
      }
    },
    [finalizeAndAttachMask],
  );

  const attachGtFile = useCallback(
    async (file: File) => {
      if (!activeCase) return;
      setIsLoading(true);
      setLoadingMessage(`Đang đọc mask thật ${file.name}...`);
      setError(null);
      try {
        const parsed = await loadMaskFromFile(file, 'gt', `gt-${Date.now()}`);
        if (parsed.classification.kind === 'binary') {
          setActiveCase((prev) => (prev ? finalizeAndAttachMask(prev, parsed, { mode: 'binary_passthrough' }) : prev));
        } else {
          setPendingMasks((prev) => [...prev, parsed]);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể nạp mask thật.');
      } finally {
        setIsLoading(false);
        setLoadingMessage('');
      }
    },
    [activeCase, finalizeAndAttachMask],
  );

  const attachPredictionFile = useCallback(
    async (file: File, userLabel?: string, options?: PredictionAttachOptions): Promise<boolean> => {
      if (!activeCase || (options?.expectedCaseId && activeCase.id !== options.expectedCaseId)) return false;
      const caseId = activeCase.id;
      setIsLoading(true);
      setLoadingMessage(`Đang đọc mask dự đoán ${file.name}...`);
      setError(null);
      try {
        const parsed = await loadMaskFromFile(file, 'prediction', `pred-${Date.now()}`, userLabel);
        if (activeCaseRef.current?.id !== caseId) return false;
        if (options?.requireValidGeometry || options?.provenance) {
          const geometry = checkGeometryCompatibility(activeCase.ct.header, parsed.header, activeCase.ct.fileName, parsed.fileName);
          if (!geometry.valid) throw new Error('Mask do mô hình trả về lệch lưới CT. Không thêm lớp dự đoán.');
          if (parsed.classification.kind !== 'binary') throw new Error('Mask do mô hình trả về không phải mask nhị phân.');
        }
        if (parsed.classification.kind === 'binary') {
          setActiveCase((prev) =>
            prev?.id === caseId ? finalizeAndAttachMask(prev, parsed, { mode: 'binary_passthrough' }, userLabel, options?.provenance) : prev,
          );
          setShowPred(true);
        } else {
          setPendingMasks((prev) => [...prev, parsed]);
        }
        return true;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể nạp mask dự đoán.');
        return false;
      } finally {
        setIsLoading(false);
        setLoadingMessage('');
      }
    },
    [activeCase, finalizeAndAttachMask],
  );

  const confirmPendingMask = useCallback(
    (pendingId: string, choice: MaskConversionChoice, userLabel?: string) => {
      const target = pendingMasks.find((p) => p.id === pendingId);
      if (!target) return;
      setActiveCase((prev) => (prev ? finalizeAndAttachMask(prev, target, choice, userLabel) : prev));
      setPendingMasks((prev) => prev.filter((p) => p.id !== pendingId));
      if (target.role === 'prediction') setShowPred(true);
      else setShowGt(true);
    },
    [finalizeAndAttachMask, pendingMasks],
  );

  const dismissPendingMask = useCallback((pendingId: string) => {
    setPendingMasks((prev) => prev.filter((p) => p.id !== pendingId));
  }, []);

  const selectActivePrediction = useCallback((predId: string) => {
    setActiveCase((prev) => (prev ? { ...prev, activePredictionId: predId } : prev));
  }, []);

  const selectReferenceModel = useCallback((predId: string) => {
    setActiveCase((prev) => (prev ? { ...prev, referenceModelId: predId } : prev));
  }, []);

  const renamePrediction = useCallback((predId: string, newLabel: string) => {
    const trimmed = newLabel.trim();
    if (!trimmed) return;
    setActiveCase((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        predictions: prev.predictions.map((p) =>
          p.id === predId && p.provenance?.source !== 'verified-kaggle' ? { ...p, label: trimmed, labelSource: 'user' } : p,
        ),
      };
    });
  }, []);

  const removePrediction = useCallback((predId: string) => {
    setActiveCase((prev) => {
      if (!prev) return prev;
      const nextPreds = prev.predictions.filter((p) => p.id !== predId);
      const nextActive =
        prev.activePredictionId === predId ? (nextPreds[0]?.id ?? null) : prev.activePredictionId;
      const nextRef =
        prev.referenceModelId === predId ? (nextPreds[0]?.id ?? null) : prev.referenceModelId;
      return {
        ...prev,
        predictions: nextPreds,
        activePredictionId: nextActive,
        referenceModelId: nextRef,
      };
    });
  }, []);

  const openSyntheticDemo = useCallback(() => {
    setError(null);
    setPendingMasks([]);
    setActiveCase(createSyntheticDemoCase());
    setShowGt(true);
    setShowPred(true);
    setDiffMode(true);
    setDiffVisibility({ tp: true, fp: true, fn: true });
  }, []);

  const openSyntheticBothEmpty = useCallback(() => {
    setError(null);
    setPendingMasks([]);
    setActiveCase(createSyntheticBothEmptyCase());
    setShowGt(true);
    setShowPred(true);
    setDiffMode(true);
  }, []);

  const injectSyntheticTestMask = useCallback(
    (kind: 'probability' | 'multilabel' | 'affine_shift' | 'lr_flip' | 'empty' | 'identical') => {
      if (!activeCase) return;
      const pending = createSyntheticPendingMask(kind, activeCase);
      if (pending.classification.kind === 'binary') {
        setActiveCase((prev) =>
          prev ? finalizeAndAttachMask(prev, pending, { mode: 'binary_passthrough' }, pending.suggestedLabel) : prev,
        );
      } else {
        setPendingMasks((prev) => [...prev, pending]);
      }
    },
    [activeCase, finalizeAndAttachMask],
  );

  const toggleDiffLayer = useCallback((key: keyof DiffLayerVisibility) => {
    setDiffVisibility((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  return {
    activeCase,
    pendingMasks,
    isLoading,
    loadingMessage,
    error,
    clearError: () => setError(null),
    showGt,
    setShowGt,
    showPred,
    setShowPred,
    diffMode,
    setDiffMode,
    diffVisibility,
    toggleDiffLayer,
    overlayOpacity,
    setOverlayOpacity,
    showXmlBoxes,
    setShowXmlBoxes,
    openNiftiCase,
    openDerivedCase,
    attachGtFile,
    attachPredictionFile,
    confirmPendingMask,
    dismissPendingMask,
    selectActivePrediction,
    selectReferenceModel,
    renamePrediction,
    removePrediction,
    openSyntheticDemo,
    openSyntheticBothEmpty,
    injectSyntheticTestMask,
  };
}
