/**
 * Client-Side Face Detection, Landmark Alignment & Region Masking.
 * Uses MediaPipe Face Mesh landmarks or robust geometric fallback.
 */

export interface Point {
  x: number;
  y: number;
}

export interface FaceAlignmentResult {
  alignedCanvas: HTMLCanvasElement;
  landmarks224: Point[];
  regionMasks: Record<string, Uint8Array>; // 224 * 224 binary mask arrays (0 or 1)
  faceDetected: boolean;
  multipleFacesFound: boolean;
  box: { x: number; y: number; width: number; height: number };
}

// Landmark index groups (MediaPipe 468 Face Mesh mapping)
export const LANDMARK_GROUPS = {
  eyes: [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 468, 473],
  nose: [1, 2, 98, 327, 168, 6, 197, 195, 5, 4],
  mouth: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
  jawline: [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288],
  cheeks: [117, 118, 101, 205, 206, 346, 347, 330, 425, 426, 50, 280],
  forehead: [10, 338, 297, 332, 284, 251, 389, 356, 127, 21, 54, 103, 67, 109, 151, 9],
};

let faceMeshInstance: any = null;

export async function initFaceMesh(): Promise<any> {
  if (typeof window === "undefined") return null;
  if (faceMeshInstance) return faceMeshInstance;

  try {
    const { FaceMesh } = await import("@mediapipe/face_mesh");
    const fm = new FaceMesh({
      locateFile: (file: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
    });
    fm.setOptions({
      maxNumFaces: 5,
      refineLandmarks: true,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    await fm.initialize();
    faceMeshInstance = fm;
    return fm;
  } catch (err) {
    console.warn("MediaPipe FaceMesh CDN load failed, falling back to geometric alignment:", err);
    return null;
  }
}

/**
 * Perform Face Alignment and Region Mask generation from HTMLImageElement, HTMLVideoElement, or HTMLCanvasElement.
 */
export async function detectAndAlignFace(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement
): Promise<FaceAlignmentResult> {
  const width = (source as any).videoWidth || (source as any).naturalWidth || source.width || 640;
  const height = (source as any).videoHeight || (source as any).naturalHeight || source.height || 480;

  const fm = await initFaceMesh();
  let rawLandmarks: Point[] | null = null;

  let faceMeshResults: any = null;
  if (fm) {
    try {
      await new Promise<void>((resolve) => {
        fm.onResults((results: any) => {
          faceMeshResults = results;
          resolve();
        });
        fm.send({ image: source });
      });
    } catch (err) {
      console.warn("FaceMesh send error, applying fallback:", err);
    }
  }

  // ── 1. Check for faces with FaceMesh ──
  let multipleFacesFound = false;
  if (faceMeshResults?.multiFaceLandmarks && faceMeshResults.multiFaceLandmarks.length > 0) {
    const allFaces: Point[][] = faceMeshResults.multiFaceLandmarks.map((face: any) =>
      face.map((lm: any) => ({ x: lm.x * width, y: lm.y * height }))
    );

    multipleFacesFound = allFaces.length > 1;

    if (multipleFacesFound) {
      // Find the face with the largest bounding-box area
      let bestIdx = 0;
      let bestArea = 0;
      for (let fi = 0; fi < allFaces.length; fi++) {
        const lms = allFaces[fi];
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of lms) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        const area = (maxX - minX) * (maxY - minY);
        if (area > bestArea) { bestArea = area; bestIdx = fi; }
      }
      rawLandmarks = allFaces[bestIdx];
    } else {
      rawLandmarks = allFaces[0];
    }
  }

  // Create aligned 224x224 canvas
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Could not acquire 2D context for alignment");

  // Determine whether input is already a tight face crop:
  // Roughly square aspect ratio (0.75 - 1.33) and face fills most of it (>= 35% area, >= 50% width & height)
  // OR already exact 224x224 dimensions.
  const aspect = width / height;
  const isRoughlySquare = aspect >= 0.75 && aspect <= 1.33;

  let isTightCrop = width === 224 && height === 224;
  if (!isTightCrop && isRoughlySquare && rawLandmarks && rawLandmarks.length >= 468) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of rawLandmarks) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const bw = maxX - minX;
    const bh = maxY - minY;
    const faceAreaRatio = (bw * bh) / (width * height);
    if (faceAreaRatio >= 0.35 && bw / width >= 0.50 && bh / height >= 0.50) {
      isTightCrop = true;
    }
  }

  // ── Case A: Already a tight face crop ──
  // Skip re-detection and extra margin: scale directly to 224x224 without margin expansion or rotation.
  if (isTightCrop) {
    ctx.drawImage(source, 0, 0, 224, 224);

    let landmarks224: Point[] = [];
    if (rawLandmarks && rawLandmarks.length >= 468) {
      landmarks224 = rawLandmarks.map((p) => ({
        x: (p.x / width) * 224,
        y: (p.y / height) * 224,
      }));
    } else {
      landmarks224 = generateCanonicalLandmarks224();
    }
    const regionMasks = createRegionMasks(landmarks224);

    return {
      alignedCanvas: canvas,
      landmarks224,
      regionMasks,
      faceDetected: true,
      multipleFacesFound: false,
      box: { x: 0, y: 0, width: 224, height: 224 },
    };
  }

  // ── Case B: Full photo ──
  // If no face was detected, return faceDetected = false (do NOT run models).
  if (!rawLandmarks || rawLandmarks.length < 468) {
    return {
      alignedCanvas: canvas,
      landmarks224: [],
      regionMasks: createRegionMasks(generateCanonicalLandmarks224()),
      faceDetected: false,
      multipleFacesFound: false,
      box: { x: 0, y: 0, width, height },
    };
  }

  // Full photo with detected face:
  // Detect face and crop with the SAME margin (0.25) and eye alignment as scripts/prepare_data.py
  const lms: Point[] = rawLandmarks;

  // Eye centers:
  // Left eye (viewer's left): 33 (outer corner), 133 (inner corner)
  // Right eye (viewer's right): 362 (inner corner), 263 (outer corner)
  const leftEyePt = {
    x: (lms[33].x + lms[133].x) / 2.0,
    y: (lms[33].y + lms[133].y) / 2.0,
  };
  const rightEyePt = {
    x: (lms[362].x + lms[263].x) / 2.0,
    y: (lms[362].y + lms[263].y) / 2.0,
  };

  const dx = rightEyePt.x - leftEyePt.x;
  const dy = rightEyePt.y - leftEyePt.y;
  let angleRad = Math.atan2(dy, dx);
  const angleDeg = (angleRad * 180.0) / Math.PI;

  // If tilt is extreme (> 45 degrees), skip rotation as in Python FaceAligner
  if (Math.abs(angleDeg) > 45.0) {
    angleRad = 0;
  }

  // Bounding box of face landmarks
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of lms) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const fw = maxX - minX;
  const fh = maxY - minY;
  const margin = 0.25; // 25% margin, identical to scripts/prepare_data.py
  const side = Math.max(fw, fh) * (1.0 + 2.0 * margin); // 1.5 * max(fw, fh)

  // Center: eye midpoint offset toward face center by 10% of face height
  const eyeCenterX = (leftEyePt.x + rightEyePt.x) / 2.0;
  const eyeCenterY = (leftEyePt.y + rightEyePt.y) / 2.0;
  const cx = eyeCenterX;
  const cy = eyeCenterY + fh * 0.10;

  // Crop & rotate onto 224x224 canvas
  ctx.save();
  ctx.translate(112, 112);
  ctx.rotate(-angleRad);
  const scale = 224.0 / side;
  ctx.scale(scale, scale);
  ctx.translate(-cx, -cy);
  ctx.drawImage(source, 0, 0);
  ctx.restore();

  // Transform landmarks to 224x224 canvas space
  const cosA = Math.cos(-angleRad);
  const sinA = Math.sin(-angleRad);
  const landmarks224: Point[] = [];

  for (const p of lms) {
    const tx = p.x - cx;
    const ty = p.y - cy;
    const rx = tx * cosA - ty * sinA;
    const ry = tx * sinA + ty * cosA;
    landmarks224.push({
      x: rx * scale + 112,
      y: ry * scale + 112,
    });
  }

  const regionMasks = createRegionMasks(landmarks224);
  const box = {
    x: Math.max(0, cx - side / 2.0),
    y: Math.max(0, cy - side / 2.0),
    width: side,
    height: side,
  };

  return {
    alignedCanvas: canvas,
    landmarks224,
    regionMasks,
    faceDetected: true,
    multipleFacesFound,
    box,
  };
}

/**
 * Generate standard fallback landmarks centered on a 224x224 face.
 */
function generateCanonicalLandmarks224(): Point[] {
  const lms: Point[] = new Array(478).fill(null).map(() => ({ x: 112, y: 112 }));
  // Forehead
  lms[10] = { x: 112, y: 40 };
  lms[151] = { x: 112, y: 55 };
  // Eyes
  lms[33] = { x: 75, y: 88 };
  lms[263] = { x: 149, y: 88 };
  // Nose
  lms[1] = { x: 112, y: 120 };
  lms[4] = { x: 112, y: 130 };
  // Mouth
  lms[0] = { x: 112, y: 155 };
  lms[17] = { x: 112, y: 172 };
  lms[61] = { x: 88, y: 162 };
  lms[291] = { x: 136, y: 162 };
  // Jawline
  lms[152] = { x: 112, y: 205 };
  return lms;
}

/**
 * Create 224x224 binary masks for each facial region.
 */
function createRegionMasks(lms: Point[]): Record<string, Uint8Array> {
  const regions: Record<string, Uint8Array> = {
    forehead: new Uint8Array(224 * 224),
    eyes: new Uint8Array(224 * 224),
    nose: new Uint8Array(224 * 224),
    mouth: new Uint8Array(224 * 224),
    cheeks: new Uint8Array(224 * 224),
    jawline: new Uint8Array(224 * 224),
    boundary: new Uint8Array(224 * 224),
    interior: new Uint8Array(224 * 224),
  };

  const drawRegion = (indices: number[], radius: number, mask: Uint8Array) => {
    for (const idx of indices) {
      if (idx < lms.length && lms[idx]) {
        const pt = lms[idx];
        const minX = Math.max(0, Math.floor(pt.x - radius));
        const maxX = Math.min(223, Math.ceil(pt.x + radius));
        const minY = Math.max(0, Math.floor(pt.y - radius));
        const maxY = Math.min(223, Math.ceil(pt.y + radius));
        const r2 = radius * radius;

        for (let y = minY; y <= maxY; y++) {
          for (let x = minX; x <= maxX; x++) {
            const d2 = (x - pt.x) * (x - pt.x) + (y - pt.y) * (y - pt.y);
            if (d2 <= r2) {
              mask[y * 224 + x] = 1;
            }
          }
        }
      }
    }
  };

  drawRegion(LANDMARK_GROUPS.forehead, 18, regions.forehead);
  drawRegion(LANDMARK_GROUPS.eyes, 14, regions.eyes);
  drawRegion(LANDMARK_GROUPS.nose, 16, regions.nose);
  drawRegion(LANDMARK_GROUPS.mouth, 15, regions.mouth);
  drawRegion(LANDMARK_GROUPS.cheeks, 18, regions.cheeks);
  drawRegion(LANDMARK_GROUPS.jawline, 16, regions.jawline);

  // Boundary vs Interior
  for (let y = 0; y < 224; y++) {
    for (let x = 0; x < 224; x++) {
      const idx = y * 224 + x;
      const isBoundary =
        x < 30 || x > 194 || y < 30 || y > 194 || regions.jawline[idx] === 1;
      if (isBoundary) {
        regions.boundary[idx] = 1;
      } else {
        regions.interior[idx] = 1;
      }
    }
  }

  return regions;
}

