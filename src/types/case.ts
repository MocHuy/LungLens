import type { BinaryMaskVolume, CtVolume } from './volume';
import type { GeometryReport, PredictionLayer } from './comparison';

export type DatasetSource = 'msd' | 'nsclc' | 'lungdx' | 'local' | 'synthetic';

export interface XmlBoxItem {
  sopInstanceUid: string;
  xmlFile: string;
  sliceIndexZ: number;
  label: string;
  /** 1-based inclusive PASCAL VOC coordinates [xmin, ymin, xmax, ymax] */
  voc1Based: [number, number, number, number];
  /** 0-based inclusive pixel coordinates [x0, y0, x1, y1] on native CT grid */
  pixel0Based: [number, number, number, number];
}

export interface XmlBoxCollection {
  dataset: 'lungdx';
  caseId: string;
  seriesInstanceUid: string;
  verified: boolean;
  verificationMessage: string;
  matchedXmlCount: number;
  totalXmlInCase: number;
  unmatchedXmlCount: number;
  totalBoxes: number;
  boxes: XmlBoxItem[];
  imageSize: [number, number];
  note: string;
}

export interface DerivedCaseMeta {
  dirName?: string;
  caseId: string;
  dataset: 'nsclc' | 'lungdx';
  displayName: string;
  ctFile: string;
  gtFile?: string | null;
  boxesFile?: string | null;
  seriesInstanceUid: string;
  seriesDescription?: string;
  convolutionKernel?: string;
  sliceCount: number;
  shape: [number, number, number];
  spacingMm: [number, number, number];
  rtstructStatus?: string;
  xmlStatus?: string;
  annotationNote?: string;
  warnings?: string[];
  createdAt?: string;
}

export interface ActiveCase {
  id: string;
  name: string;
  source: DatasetSource;
  isSynthetic: boolean;
  syntheticNote?: string;
  ct: CtVolume;
  gt: BinaryMaskVolume | null;
  gtGeometry: GeometryReport | null;
  predictions: PredictionLayer[];
  activePredictionId: string | null;
  referenceModelId: string | null;
  xmlBoxes: XmlBoxCollection | null;
  warnings: string[];
  derivedMeta?: DerivedCaseMeta;
}
