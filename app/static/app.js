'use strict';

const CLASS_NAMES = [
  'No DR',
  'Mild NPDR',
  'Moderate NPDR',
  'Severe NPDR',
  'Proliferative DR',
];

const BAR_COLORS = ['#22c55e', '#eab308', '#f97316', '#ef4444', '#7c3aed'];

const BADGE_COLORS_RGB = [
  [34,  197, 94],
  [234, 179, 8],
  [249, 115, 22],
  [239, 68,  68],
  [124, 58,  237],
];

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone       = document.getElementById('drop-zone');
const fileInput      = document.getElementById('file-input');
const browseBtn      = document.getElementById('browse-btn');
const addMoreBtn     = document.getElementById('add-more-btn');
const fileList       = document.getElementById('file-list');
const analyzeBtn     = document.getElementById('analyze-btn');
const spinner        = document.getElementById('spinner');
const spinnerText    = document.getElementById('spinner-text');
const errorBox       = document.getElementById('error-box');
const resultsSection = document.getElementById('results-section');
const resultsSummary = document.getElementById('results-summary');
const resultsGrid    = document.getElementById('results-grid');
const reportBtn      = document.getElementById('report-btn');
const resetBtn       = document.getElementById('reset-btn');

let selectedFiles  = [];    // File objects
const fileDataUrls = new WeakMap();   // File → base64 data URL
let completedResults = [];  // {filename, dataUrl, result, error}

// ── File picker triggers ──────────────────────────────────────────────────────
browseBtn.addEventListener('click', () => fileInput.click());
addMoreBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => {
  addFiles(Array.from(fileInput.files));
  fileInput.value = '';
});

// ── Drag-and-drop ─────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  addFiles(Array.from(e.dataTransfer.files));
});

function addFiles(files) {
  hideError();
  const images   = files.filter(f => f.type.startsWith('image/'));
  const rejected = files.length - images.length;
  if (rejected > 0) showError(`${rejected} file(s) skipped — only image files are supported.`);

  images.forEach(f => {
    const dup = selectedFiles.some(s => s.name === f.name && s.size === f.size);
    if (dup) return;
    selectedFiles.push(f);
    // Pre-load data URL for the PDF report
    const reader = new FileReader();
    reader.onload = e => fileDataUrls.set(f, e.target.result);
    reader.readAsDataURL(f);
  });

  renderFileList();
  updateAnalyzeBtn();
}

function removeFile(index) {
  selectedFiles.splice(index, 1);
  renderFileList();
  updateAnalyzeBtn();
}

function renderFileList() {
  fileList.innerHTML = '';
  if (selectedFiles.length === 0) return;

  const queue = document.createElement('div');
  queue.className = 'file-queue';

  selectedFiles.forEach((file, i) => {
    const item = document.createElement('div');
    item.className = 'file-item';

    const img = document.createElement('img');
    img.className = 'file-thumb';
    img.alt = file.name;
    const r = new FileReader();
    r.onload = e => { img.src = e.target.result; };
    r.readAsDataURL(file);

    const info = document.createElement('div');
    info.className = 'file-info';
    info.innerHTML = `<span class="file-name">${file.name}</span>
                      <span class="file-size">${formatBytes(file.size)}</span>`;

    const rmBtn = document.createElement('button');
    rmBtn.className = 'file-remove';
    rmBtn.title = 'Remove';
    rmBtn.textContent = '✕';
    rmBtn.addEventListener('click', () => removeFile(i));

    item.append(img, info, rmBtn);
    queue.appendChild(item);
  });

  fileList.appendChild(queue);
}

function updateAnalyzeBtn() {
  const n = selectedFiles.length;
  analyzeBtn.disabled = n === 0;
  analyzeBtn.textContent = n === 0 ? 'Analyze Images'
    : n === 1 ? 'Analyze 1 Image'
    : `Analyze ${n} Images`;
  addMoreBtn.style.display = n > 0 ? 'block' : 'none';
}

// ── Analyze ───────────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  if (selectedFiles.length === 0) return;

  hideError();
  analyzeBtn.disabled = true;
  reportBtn.style.display = 'none';
  resultsSection.style.display = 'none';
  resultsGrid.innerHTML = '';
  completedResults = [];

  const total = selectedFiles.length;
  const cards  = [];

  selectedFiles.forEach((file, i) => {
    const card = createPlaceholderCard(file);
    resultsGrid.appendChild(card);
    cards.push(card);
  });

  resultsSection.style.display = 'block';
  resultsSummary.textContent = `Analyzing 0 of ${total}…`;
  showSpinner();

  let completed = 0, errors = 0;

  for (let i = 0; i < selectedFiles.length; i++) {
    const file = selectedFiles[i];
    spinnerText.textContent = `Analyzing image ${i + 1} of ${total}: ${file.name}`;

    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/predict', { method: 'POST', body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      fillResultCard(cards[i], data, file.name);
      completedResults.push({ filename: file.name, dataUrl: fileDataUrls.get(file), result: data, error: null });
      completed++;
    } catch (err) {
      markCardError(cards[i], err.message, file.name);
      completedResults.push({ filename: file.name, dataUrl: fileDataUrls.get(file), result: null, error: err.message });
      errors++;
    }

    resultsSummary.textContent =
      `Analyzed ${completed + errors} of ${total}` + (errors > 0 ? ` · ${errors} error(s)` : '');
  }

  hideSpinner();
  spinnerText.textContent = 'Analyzing…';
  resultsSummary.textContent =
    `${completed} image${completed !== 1 ? 's' : ''} analyzed` + (errors > 0 ? ` · ${errors} failed` : '');
  analyzeBtn.disabled = false;

  if (completed > 0) reportBtn.style.display = 'inline-flex';
});

// ── Result cards ──────────────────────────────────────────────────────────────
function createPlaceholderCard(file) {
  const card = document.createElement('div');
  card.className = 'result-card result-card--loading';

  const img = document.createElement('img');
  img.className = 'result-thumb';
  img.alt = file.name;
  const r = new FileReader();
  r.onload = e => { img.src = e.target.result; };
  r.readAsDataURL(file);

  const body = document.createElement('div');
  body.className = 'result-body';
  body.innerHTML = `<div class="result-filename">${file.name}</div>
                    <div class="result-placeholder"><div class="mini-spin"></div><span>Analyzing…</span></div>`;

  card.append(img, body);
  return card;
}

function fillResultCard(card, data, filename) {
  card.classList.remove('result-card--loading');
  const idx  = data.predicted_index;
  const body = card.querySelector('.result-body');

  body.innerHTML = `
    <div class="result-filename">${filename}</div>
    <span class="severity-badge badge-${idx}">${data.predicted_class}</span>
    <div class="result-conf">Confidence: ${(data.confidence * 100).toFixed(1)}%</div>
    <div class="result-desc">${data.description}</div>
    <div class="prob-bars"></div>`;

  const barsEl = body.querySelector('.prob-bars');
  CLASS_NAMES.forEach((name, i) => {
    const pct = ((data.probabilities[name] ?? 0) * 100).toFixed(1);
    const row = document.createElement('div');
    row.className = 'prob-row';
    row.innerHTML = `<span class="prob-label">${name}</span>
      <div class="prob-track"><div class="prob-fill" style="background:${BAR_COLORS[i]};width:0%"></div></div>
      <span class="prob-pct">${pct}%</span>`;
    barsEl.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      row.querySelector('.prob-fill').style.width = `${pct}%`;
    }));
  });
}

function markCardError(card, message, filename) {
  card.classList.remove('result-card--loading');
  card.classList.add('result-card--error');
  card.querySelector('.result-body').innerHTML =
    `<div class="result-filename">${filename}</div>
     <div class="result-error">Error: ${message}</div>`;
}

// ── Generate PDF report ───────────────────────────────────────────────────────
reportBtn.addEventListener('click', generateReport);

function generateReport() {
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF('p', 'mm', 'a4');
  const PW = 210, PH = 297, M = 15;

  completedResults.forEach((item, pageIdx) => {
    if (pageIdx > 0) doc.addPage();

    // ── Header bar ──────────────────────────────────────────────────────────
    doc.setFillColor(30, 41, 59);
    doc.rect(0, 0, PW, 30, 'F');

    doc.setTextColor(255, 255, 255);
    doc.setFontSize(15);
    doc.setFont('helvetica', 'bold');
    doc.text('Diabetic Retinopathy Assessment Report', PW / 2, 13, { align: 'center' });

    doc.setFontSize(8);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(148, 163, 184);
    doc.text('DenseNet201 Transfer Learning  ·  Developed by Balachandar Jeganathan', PW / 2, 21, { align: 'center' });

    // ── Meta info ────────────────────────────────────────────────────────────
    doc.setFontSize(9);
    doc.setTextColor(100, 116, 139);
    doc.text(`Generated: ${new Date().toLocaleString()}`, M, 38);
    doc.text(`File: ${item.filename}`, M, 44);
    doc.text(`Page ${pageIdx + 1} of ${completedResults.length}`, PW - M, 38, { align: 'right' });

    // ── Divider ──────────────────────────────────────────────────────────────
    doc.setDrawColor(226, 232, 240);
    doc.line(M, 47, PW - M, 47);

    // ── Image thumbnail ───────────────────────────────────────────────────────
    if (item.dataUrl) {
      try {
        const imgX = PW / 2 - 38;
        doc.addImage(item.dataUrl, imgX, 51, 76, 76, '', 'FAST');
        doc.setDrawColor(226, 232, 240);
        doc.rect(imgX, 51, 76, 76);
      } catch (_) { /* skip if format unsupported */ }
    }

    if (item.error) {
      doc.setFillColor(254, 242, 242);
      doc.rect(M, 133, PW - M * 2, 14, 'F');
      doc.setTextColor(153, 27, 27);
      doc.setFontSize(10);
      doc.text(`Analysis failed: ${item.error}`, PW / 2, 142, { align: 'center' });
      drawFooter(doc, PW, PH, M);
      return;
    }

    // ── Severity badge ────────────────────────────────────────────────────────
    const idx = item.result.predicted_index;
    const [r, g, b] = BADGE_COLORS_RGB[idx];

    doc.setFillColor(r, g, b);
    doc.roundedRect(M, 133, PW - M * 2, 13, 3, 3, 'F');
    const textColor = idx === 1 ? [28, 25, 23] : [255, 255, 255];
    doc.setTextColor(...textColor);
    doc.setFontSize(13);
    doc.setFont('helvetica', 'bold');
    doc.text(item.result.predicted_class, PW / 2, 141.5, { align: 'center' });

    // ── Confidence ────────────────────────────────────────────────────────────
    doc.setTextColor(30, 41, 59);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(11);
    doc.text(`Confidence: ${(item.result.confidence * 100).toFixed(1)}%`, PW / 2, 153, { align: 'center' });

    // ── Description box ───────────────────────────────────────────────────────
    doc.setFillColor(248, 250, 252);
    doc.rect(M, 158, PW - M * 2, 16, 'F');
    doc.setFillColor(r, g, b);
    doc.rect(M, 158, 2.5, 16, 'F');
    doc.setFontSize(9);
    doc.setTextColor(71, 85, 105);
    const descLines = doc.splitTextToSize(item.result.description, PW - M * 2 - 8);
    doc.text(descLines, M + 5, 165);

    // ── Probability breakdown ─────────────────────────────────────────────────
    doc.setFontSize(10);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(30, 41, 59);
    doc.text('Class Probabilities', M, 184);

    const barAreaW = PW - M * 2 - 52;
    let y = 190;

    CLASS_NAMES.forEach((name, ci) => {
      const prob = item.result.probabilities[name] ?? 0;
      const pct  = (prob * 100).toFixed(1);
      const [cr, cg, cb] = BADGE_COLORS_RGB[ci];

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(9);
      doc.setTextColor(30, 41, 59);
      doc.text(name, M, y + 4);

      // Track
      doc.setFillColor(241, 245, 249);
      doc.roundedRect(M + 46, y, barAreaW, 6, 1.5, 1.5, 'F');

      // Fill
      const fillW = barAreaW * prob;
      if (fillW > 0.5) {
        doc.setFillColor(cr, cg, cb);
        doc.roundedRect(M + 46, y, fillW, 6, 1.5, 1.5, 'F');
      }

      // Percentage label
      doc.setTextColor(100, 116, 139);
      doc.text(`${pct}%`, PW - M, y + 4, { align: 'right' });

      y += 11;
    });

    drawFooter(doc, PW, PH, M);
  });

  const dateTag = new Date().toISOString().slice(0, 10);
  doc.save(`DR_Assessment_Report_${dateTag}.pdf`);
}

function drawFooter(doc, PW, PH, M) {
  doc.setFillColor(254, 249, 195);
  doc.rect(M, PH - 20, PW - M * 2, 12, 'F');
  doc.setDrawColor(253, 224, 71);
  doc.rect(M, PH - 20, PW - M * 2, 12);
  doc.setTextColor(113, 63, 18);
  doc.setFontSize(8);
  doc.setFont('helvetica', 'italic');
  doc.text(
    '⚠ For research and educational purposes only. Not a substitute for professional medical diagnosis.',
    PW / 2, PH - 12, { align: 'center' }
  );
}

// ── Reset ─────────────────────────────────────────────────────────────────────
resetBtn.addEventListener('click', () => {
  selectedFiles    = [];
  completedResults = [];
  fileList.innerHTML      = '';
  resultsGrid.innerHTML   = '';
  resultsSection.style.display = 'none';
  reportBtn.style.display = 'none';
  updateAnalyzeBtn();
  hideError();
});

// ── Helpers ───────────────────────────────────────────────────────────────────
function showSpinner()  { spinner.style.display = 'flex'; }
function hideSpinner()  { spinner.style.display = 'none'; }
function showError(msg) { errorBox.textContent = `⚠ ${msg}`; errorBox.style.display = 'block'; }
function hideError()    { errorBox.style.display = 'none'; }

function formatBytes(bytes) {
  if (bytes < 1024)        return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
