// src/main.ts
import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point { x: number; y: number; }
export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: { x: number; y: number; width: number; height: number; };
  center: Point;
  area: number;
}
export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = this.canvas.getContext("2d")!;
  }

  // small helpers
  private idx(w: number, x: number, y: number) { return y * w + x; }

  // convert to grayscale
  private grayscale(imageData: ImageData): Uint8ClampedArray {
    const w = imageData.width, h = imageData.height;
    const out = new Uint8ClampedArray(w * h);
    const d = imageData.data;
    for (let i = 0, j = 0; i < d.length; i += 4, j++) {
      // luminosity
      out[j] = Math.round(0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]);
    }
    return out;
  }

  // Otsu threshold
  private otsuThreshold(gray: Uint8ClampedArray): number {
    const hist = new Uint32Array(256);
    for (const v of gray) hist[v]++;
    const total = gray.length;
    let sum = 0;
    for (let t = 0; t < 256; t++) sum += t * hist[t];
    let sumB = 0;
    let wB = 0;
    let max = 0;
    let threshold = 0;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > max) {
        max = between;
        threshold = t;
      }
    }
    return threshold;
  }

  // simple morphological dilation then erosion (closing) to fill small holes
  private morphologicalClose(bin: Uint8Array, w: number, h: number, radius = 1): Uint8Array {
    // dilation
    const dil = new Uint8Array(bin.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let found = 0;
        for (let dy = -radius; dy <= radius && !found; dy++) {
          for (let dx = -radius; dx <= radius; dx++) {
            const nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
              if (bin[ny * w + nx]) { found = 1; break; }
            }
          }
        }
        dil[y * w + x] = found;
      }
    }
    // erosion
    const out = new Uint8Array(bin.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let ok = 1;
        for (let dy = -radius; dy <= radius && ok; dy++) {
          for (let dx = -radius; dx <= radius; dx++) {
            const nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
              if (!dil[ny * w + nx]) { ok = 0; break; }
            } else { ok = 0; break; }
          }
        }
        out[y * w + x] = ok ? 1 : 0;
      }
    }
    return out;
  }

  // flood fill background to remove interior holes => create filled blobs
  private fillHoles(bin: Uint8Array, w: number, h: number): Uint8Array {
    // we assume bin: 1=foreground, 0=background. We'll mark external background by flood fill from edges.
    const visited = new Uint8Array(bin.length);
    const q: number[] = [];
    for (let x = 0; x < w; x++) {
      if (!bin[x]) { visited[x] = 1; q.push(x); }
      const i = (h - 1) * w + x;
      if (!bin[i]) { visited[i] = 1; q.push(i); }
    }
    for (let y = 0; y < h; y++) {
      const i1 = y * w;
      const i2 = y * w + (w - 1);
      if (!bin[i1] && !visited[i1]) { visited[i1] = 1; q.push(i1); }
      if (!bin[i2] && !visited[i2]) { visited[i2] = 1; q.push(i2); }
    }
    while (q.length) {
      const p = q.shift()!;
      const y = Math.floor(p / w), x = p % w;
      const nbs = [p - w, p + w, x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1];
      for (const n of nbs) {
        if (n >= 0 && n < bin.length && !visited[n] && !bin[n]) {
          visited[n] = 1;
          q.push(n);
        }
      }
    }
    // any pixel that is background (0) and not visited is a hole -> make it foreground
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin[i] || (!visited[i] && !bin[i]) ? 1 : 0;
    }
    return out;
  }

  // connected components (4-connectivity)
  private findComponents(bin: Uint8Array, w: number, h: number) {
    const label = new Int32Array(bin.length);
    let cur = 0;
    const components: { pixels: number[]; minX: number; minY: number; maxX: number; maxY: number; }[] = [];
    const q: number[] = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (bin[i] && label[i] === 0) {
          cur++;
          q.length = 0;
          q.push(i);
          label[i] = cur;
          const pixels: number[] = [];
          let minX = x, maxX = x, minY = y, maxY = y;
          while (q.length) {
            const p = q.shift()!;
            pixels.push(p);
            const py = Math.floor(p / w), px = p % w;
            if (px < minX) minX = px;
            if (py < minY) minY = py;
            if (px > maxX) maxX = px;
            if (py > maxY) maxY = py;
            const nbs = [p - w, p + w, px > 0 ? p - 1 : -1, px < w - 1 ? p + 1 : -1];
            for (const n of nbs) {
              if (n >= 0 && n < bin.length && bin[n] && label[n] === 0) {
                label[n] = cur;
                q.push(n);
              }
            }
          }
          components.push({ pixels, minX, minY, maxX, maxY });
        }
      }
    }
    return components;
  }

  // compute contour: border pixels of component
  private computeContourSet(pixels: number[], w: number) {
    const s = new Set<number>(pixels);
    const contour: Point[] = [];
    for (const p of pixels) {
      const y = Math.floor(p / w), x = p % w;
      const nbs = [p - w, p + w, x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1];
      let border = false;
      for (const n of nbs) {
        if (n < 0 || n >= w * (Math.floor(p / w) + 1) * 0 + w * 1000000) { /*noop*/ }
        if (n < 0 || !s.has(n)) { border = true; break; }
      }
      if (border) contour.push({ x, y });
    }
    return contour;
  }

  // sort contour points CCW around centroid to get useful polygon order
  private sortContour(points: Point[]) {
    if (points.length === 0) return points;
    let cx = 0, cy = 0;
    for (const p of points) { cx += p.x; cy += p.y; }
    cx /= points.length; cy /= points.length;
    points.sort((a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx));
    return points;
  }

  // perpendicular distance for RDP
  private perpDistance(pt: Point, a: Point, b: Point) {
    const dx = b.x - a.x, dy = b.y - a.y;
    if (dx === 0 && dy === 0) return Math.hypot(pt.x - a.x, pt.y - a.y);
    const t = ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / (dx * dx + dy * dy);
    const projx = a.x + t * dx, projy = a.y + t * dy;
    return Math.hypot(pt.x - projx, pt.y - projy);
  }

  // Ramer-Douglas-Peucker simplification
  private rdp(points: Point[], eps: number): Point[] {
    if (points.length < 3) return points.slice();
    let maxDist = 0, index = -1;
    for (let i = 1; i < points.length - 1; i++) {
      const d = this.perpDistance(points[i], points[0], points[points.length - 1]);
      if (d > maxDist) { maxDist = d; index = i; }
    }
    if (maxDist > eps) {
      const left = this.rdp(points.slice(0, index + 1), eps);
      const right = this.rdp(points.slice(index), eps);
      return left.slice(0, -1).concat(right);
    } else {
      return [points[0], points[points.length - 1]];
    }
  }

  // cross product sign for concavity check
  private cross(a: Point, b: Point, c: Point) {
    return (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
  }

  // polygon perimeter
  private perimeter(poly: Point[]) {
    let per = 0;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      per += Math.hypot(a.x - b.x, a.y - b.y);
    }
    return per;
  }

  // polygon area (shoelace)
  private polygonArea(poly: Point[]) {
    if (poly.length < 3) return 0;
    let sum = 0;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      sum += a.x * b.y - a.y * b.x;
    }
    return Math.abs(sum) / 2;
  }

  // main algorithm: detect only filled shapes (no lines)
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const start = performance.now();
    const w = imageData.width, h = imageData.height;
    const ctx = this.ctx;

    // 1) grayscale
    const gray = this.grayscale(imageData);

    // quick gray stats
    {
      let min = 255, max = 0, sum = 0;
      for (let i = 0; i < gray.length; i++) {
        const v = gray[i];
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
      }
      const mean = sum / gray.length;
      console.log("GRAY STATS -> min:", min, "max:", max, "mean:", mean.toFixed(2));
    }

    // 2) threshold (Otsu) -> produce binary where foreground=1 means dark/shape
    const thresh = this.otsuThreshold(gray);
    const bin = new Uint8Array(w * h);
    for (let i = 0; i < gray.length; i++) bin[i] = gray[i] < thresh ? 1 : 0;
    const fgCount = bin.reduce((s, v) => s + v, 0);
    console.log("OTSU threshold:", thresh, "foreground pixels:", fgCount, "/", bin.length, `(${(fgCount / bin.length * 100).toFixed(2)}%)`);

    // 3) morphological close to fill small holes and connect tiny gaps
    const closed = this.morphologicalClose(bin, w, h, 1);
    const closedCount = closed.reduce((s, v) => s + v, 0);
    console.log("After morphologicalClose -> foreground:", closedCount);

    // 4) explicit hole fill (so shapes become solid even if they had interior holes)
    const filled = this.fillHoles(closed, w, h);
    const filledCount = filled.reduce((s, v) => s + v, 0);
    console.log("After fillHoles -> foreground:", filledCount);

    // 5) connected components (blobs)
    const components = this.findComponents(filled, w, h);
    console.log("Connected components found:", components.length);

    const shapes: DetectedShape[] = [];

    // parameters to ignore lines/noise
    const minArea = Math.max(30, Math.floor(w * h * 0.0005)); // ignore tiny blobs
    const thinAspectThreshold = 6; // if bbox aspect > this and area small -> likely line

    // prepare canvas debug drawing: redraw image and draw boxes/labels
    ctx.clearRect(0, 0, w, h);
    ctx.putImageData(imageData, 0, 0);

    let compIndex = 0;
    for (const comp of components) {
      compIndex++;
      const area = comp.pixels.length;
      if (area < minArea) {
        console.log(`Component #${compIndex} skipped (too small). area=${area}, minArea=${minArea}`);
        continue;
      }

      const width = comp.maxX - comp.minX + 1;
      const height = comp.maxY - comp.minY + 1;
      const bboxArea = width * height;
      const fillRatio = area / Math.max(1, bboxArea);

      // ignore thin long components (likely lines)
      const aspect = Math.max(width / height, height / width);
      if (aspect > thinAspectThreshold && fillRatio < 0.2) {
        console.log(`Component #${compIndex} skipped (thin/line). aspect=${aspect.toFixed(2)} fillRatio=${fillRatio.toFixed(3)}`);
        continue;
      }

      // also ignore extremely sparse components (not filled)
      if (fillRatio < 0.03) {
        console.log(`Component #${compIndex} skipped (sparse). fillRatio=${fillRatio.toFixed(3)}`);
        continue;
      }

      console.groupCollapsed(`Component #${compIndex} (area=${area}, bbox=${width}x${height})`);
      console.log("bbox:", { minX: comp.minX, minY: comp.minY, maxX: comp.maxX, maxY: comp.maxY }, "fillRatio:", fillRatio.toFixed(3), "aspect:", aspect.toFixed(2));

      // compute contour (outer border pixels)
      const contourRaw = this.computeContourSet(comp.pixels, w);
      console.log("contourRaw length:", contourRaw.length);
      if (contourRaw.length < 6) {
        console.log("too few contour points; skipping");
        console.groupEnd();
        continue;
      }

      const contour = this.sortContour(contourRaw);
      // simplify contour with RDP; epsilon relative to size
      const eps = Math.max(1, Math.min(width, height) * 0.02);
      const approx = this.rdp(contour, eps);
      console.log("RDP eps:", eps, "approx length:", approx.length);

      // compute perimeter, polygon area (from approx) and circularity
      const per = this.perimeter(approx);
      const polyArea = this.polygonArea(approx) || area; // fallback to pixel area
      const circularity = per > 0 ? (4 * Math.PI * polyArea) / (per * per) : 0;
      console.log("perimeter:", per.toFixed(2), "polyArea:", polyArea.toFixed(1), "circularity:", circularity.toFixed(3));

      // count concave vertices
      let concave = 0;
      for (let i = 0; i < approx.length; i++) {
        const a = approx[(i - 1 + approx.length) % approx.length];
        const b = approx[i];
        const c = approx[(i + 1) % approx.length];
        if (this.cross(a, b, c) > 0) concave++;
      }
      console.log("concave vertices (on approx):", concave);

      // vertex count after removing tiny collinear segments:
      // remove near-collinear points by angle threshold
      const vertices: Point[] = [];
      for (let i = 0; i < approx.length; i++) {
        const a = approx[(i - 1 + approx.length) % approx.length];
        const b = approx[i];
        const c = approx[(i + 1) % approx.length];
        const abx = b.x - a.x, aby = b.y - a.y;
        const bcx = c.x - b.x, bcy = c.y - b.y;
        const dot = abx * bcx + aby * bcy;
        const mag = Math.hypot(abx, aby) * Math.hypot(bcx, bcy);
        const cos = mag === 0 ? 1 : dot / mag;
        // angle close to 180 degrees => collinear; keep point only if angle deviates enough
        if (cos < 0.995) vertices.push(b);
      }
      const vCount = vertices.length;
      console.log("vertex count after collinearity filter:", vCount);

      // compute side lengths & angles & concavity ratio
      const lens: number[] = [];
      let concaveCount = 0;
      const angles: number[] = [];
      for (let i = 0; i < vertices.length; i++) {
        const A = vertices[i];
        const B = vertices[(i + 1) % vertices.length];
        const C = vertices[(i + 2) % vertices.length];
        const side = Math.hypot(B.x - A.x, B.y - A.y);
        lens.push(side);
        const v1x = A.x - B.x, v1y = A.y - B.y;
        const v2x = C.x - B.x, v2y = C.y - B.y;
        const dot = v1x * v2x + v1y * v2y;
        const m1 = Math.hypot(v1x, v1y), m2 = Math.hypot(v2x, v2y);
        const cosA = (m1 * m2 === 0) ? 1 : (dot / (m1 * m2));
        const cosClamped = Math.max(-1, Math.min(1, cosA));
        const ang = Math.acos(cosClamped);
        angles.push((ang * 180) / Math.PI); // degrees
        const crossVal = (B.x - A.x) * (C.y - B.y) - (B.y - A.y) * (C.x - B.x);
        if (crossVal > 1e-6) concaveCount++;
      }
      const concaveRatio = vCount > 0 ? concaveCount / vCount : 0;
      const meanSide = lens.length ? lens.reduce((s, v) => s + v, 0) / lens.length : 0;
      const sideVar = lens.length ? lens.reduce((s, v) => s + Math.abs(v - meanSide), 0) / lens.length : 0;

      console.log("sides lengths:", lens.map(n => Number(n.toFixed(2))));
      console.log("angles (deg):", angles.map(a => Number(a.toFixed(1))));
      console.log("concaveCount:", concaveCount, "concaveRatio:", concaveRatio.toFixed(3), "meanSide:", meanSide.toFixed(2), "sideVar:", sideVar.toFixed(2));

      // classification heuristics (filled shapes)
      let type: DetectedShape["type"] = "pentagon";
      let confidence = 0.5;

      if (circularity > 0.70 && Math.abs(width - height) < Math.max(3, 0.25 * Math.max(width, height))) {
        type = "circle";
        confidence = Math.min(0.99, 0.6 + (circularity - 0.7) * 2.0);
      } else if (vCount <= 2) {
        // probably not a filled shape (ignore) - skip
        console.log("vCount <= 2 -> skipping (not a polygon)");
        console.groupEnd();
        continue;
      } else if (vCount === 3) {
        type = "triangle";
        confidence = 0.9;
      } else if (vCount === 4) {
        // rectangle vs square: check side lengths
        // compute 4 side lengths
        const lens2: number[] = [];
        for (let i = 0; i < vertices.length; i++) {
          const a = vertices[i], b = vertices[(i + 1) % vertices.length];
          lens2.push(Math.hypot(a.x - b.x, a.y - b.y));
        }
        if (lens2.length >= 4) {
          const mean = lens2.reduce((s, v) => s + v, 0) / lens2.length;
          const variance = lens2.reduce((s, v) => s + Math.abs(v - mean), 0) / lens2.length;
          const aspectRatio = Math.max(width / height, height / width);
          type = "rectangle";
          confidence = 0.7 + Math.max(0, 0.25 - variance / mean);
          if (Math.abs(aspectRatio - 1) < 0.15) confidence = Math.min(0.99, confidence + 0.18);
        } else {
          type = "rectangle";
          confidence = 0.6;
        }
      } else if (vCount === 5) {
        type = "pentagon";
        confidence = 0.85;
      } else {
        // many vertices: detect star-like concavity
        if (concave >= 2 && vCount >= 6) {
          type = "star";
          confidence = 0.8 + Math.min(0.15, concave / vCount);
        } else {
          // if circularity relatively high -> circle else pentagon/polygon
          if (circularity > 0.55) {
            type = "circle";
            confidence = 0.75;
          } else {
            type = "pentagon";
            confidence = 0.55;
          }
        }
      }

      // areaFactor to reduce low-confidence for tiny areas
      const areaFactor = Math.min(1, area / Math.max(100, w * h * 0.01));
      confidence = Math.min(0.995, Math.max(0.05, confidence * (0.6 + 0.4 * areaFactor)));

      console.log("classification -> type:", type, "confidence:", Number(confidence.toFixed(3)));

      // bounding box and center
      const bbox = { x: comp.minX, y: comp.minY, width: width, height: height };
      const center = { x: Math.round(bbox.x + bbox.width / 2), y: Math.round(bbox.y + bbox.height / 2) };

      shapes.push({
        type,
        confidence: Number(confidence.toFixed(3)),
        boundingBox: bbox,
        center,
        area,
      });

      // debug: draw box and label on canvas
      try {
        ctx.save();
        ctx.strokeStyle = "#44c2ff";
        ctx.lineWidth = 2;
        ctx.strokeRect(bbox.x + 0.5, bbox.y + 0.5, bbox.width - 1, bbox.height - 1);
        ctx.fillStyle = "#ffffff";
        ctx.font = "12px Arial";
        const label = `${type} (${Math.round(confidence * 100)}%)`;
        ctx.fillText(label, bbox.x + 4, Math.max(bbox.y - 6, 12));
        // draw center dot
        ctx.fillStyle = "#fff";
        ctx.beginPath();
        ctx.arc(center.x, center.y, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      } catch (e) {
        // ignore any canvas drawing errors
      }

      console.groupEnd(); // component group
    }

    const processingTime = performance.now() - start;
    console.log(`Total processingTime: ${processingTime.toFixed(2)} ms. Shapes detected: ${shapes.length}`);
    return { shapes, processingTime, imageWidth: w, imageHeight: h };
  }

  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}

// Application wiring: same as your original app
class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById("originalCanvas") as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById("testImages") as HTMLDivElement;
    this.evaluateButton = document.getElementById("evaluateButton") as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById("evaluationResults") as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${shape.type.charAt(0).toUpperCase() + shape.type.slice(1)}</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(1)})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html += "<p>No filled shapes detected.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')"
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {
          const response = await fetch(dataUrl);
          const blob = await response.blob();
          // keep original mime type if SVG, otherwise fallback to png
          const mime = dataUrl.startsWith("data:image/svg") ? "image/svg+xml" : "image/png";
          const file = new File([blob], name, { type: mime });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});
