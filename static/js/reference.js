/**
 * reference.js — reference image upload, preview, and state management.
 * @module reference
 */

import { requestFile } from './api-client.js?v=4';
import {
  setReferenceId, setReferenceSize, setReferenceImageUrl,
  getReferenceId, getParts, setParts,
} from './state.js?v=4';

const MAX_BYTES = 25 * 1024 * 1024; // keep in sync with server limit
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];

const TITLES = {
  idle: 'Drop your reference photo here',
  dragover: 'Release to upload',
  uploading: 'Checking your image...',
  error: 'That did not work',
};

// ── DOM ─────────────────────────────────────────────────────────────────────
const dropZone     = document.getElementById('reference-drop-zone');
const dzTitle      = document.getElementById('dz-title');
const dzProgress   = document.getElementById('dz-progress');
const browseBtn    = document.getElementById('browse-btn');
const fileInput    = document.getElementById('reference-file-input');
const previewArea  = document.getElementById('reference-preview');
const previewImg   = document.getElementById('reference-img');
const filenameSpan = document.getElementById('reference-filename');
const chipDims     = document.getElementById('chip-dims');
const chipSize     = document.getElementById('chip-size');
const chipType     = document.getElementById('chip-type');
const errorEl      = document.getElementById('reference-error');
const btnChange    = document.getElementById('btn-change-reference');
const btnRemove    = document.getElementById('btn-remove-reference');
const btnNext      = document.getElementById('btn-next-to-annotate');
const nextHelper   = document.getElementById('next-helper');

let objectUrl = null;

// ── Helpers ──────────────────────────────────────────────────────────────────

function formatBytes(n) {
  return n < 1024 * 1024
    ? `${Math.max(1, Math.round(n / 1024))} KB`
    : `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function detectTypeLabel(file) {
  if (file.type === 'image/png' || /\.png$/i.test(file.name)) return 'PNG';
  if (file.type === 'image/webp' || /\.webp$/i.test(file.name)) return 'WebP';
  if (file.type === 'image/bmp' || /\.bmp$/i.test(file.name)) return 'BMP';
  return 'JPEG';
}

function setState(state) {
  if (dropZone) {
    dropZone.dataset.state = state;
    dropZone.hidden = state === 'ready';
    dropZone.classList.toggle('dragover', state === 'dragover');
    dropZone.classList.toggle('uploading', state === 'uploading');
    dropZone.classList.toggle('has-error', state === 'error');
  }
  if (previewArea) previewArea.hidden = state !== 'ready';
  if (dzProgress) dzProgress.hidden = state !== 'uploading';
  if (dzTitle) dzTitle.textContent = TITLES[state] || TITLES.idle;
  if (errorEl && state !== 'error') errorEl.hidden = true;
  if (btnNext) btnNext.disabled = state !== 'ready';
  if (nextHelper) {
    nextHelper.textContent = state === 'ready'
      ? 'Looks good. Next, draw a box around each part.'
      : 'Upload a reference photo to continue.';
  }
}

function fail(message) {
  setState('error');
  if (errorEl) {
    errorEl.textContent = message;
    errorEl.hidden = false;
  }
  if (browseBtn) browseBtn.textContent = 'choose another file';
}

function releaseObjectUrl() {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
}

function showToast(msg, type = '') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const t = document.createElement('div');
  t.className = 'toast' + (type ? ` toast-${type}` : '');
  t.textContent = msg;
  container.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}

function validateFile(file) {
  const okType = ACCEPTED_TYPES.includes(file.type)
    || file.type.startsWith('image/')
    || /\.(jpe?g|png|bmp|webp)$/i.test(file.name);
  if (!okType) {
    throw new Error('Please choose a JPEG, PNG, BMP, or WebP photo.');
  }
  if (file.size > MAX_BYTES) {
    throw new Error(`That file is ${formatBytes(file.size)}. The limit is 25 MB.`);
  }
}

async function uploadFile(file) {
  if (!file) return;
  try {
    validateFile(file);
  } catch (err) {
    fail(err.message);
    return;
  }

  if (getReferenceId() && getParts().length > 0) {
    if (!confirm('Replacing the reference will clear all annotated parts. Continue?')) return;
    setParts([]);
  }

  setState('uploading');

  try {
    const data = await requestFile('/api/reference', file);
    const { reference_id, width, height } = data;

    releaseObjectUrl();
    objectUrl = URL.createObjectURL(file);

    setReferenceId(reference_id);
    setReferenceSize({ width, height });
    setReferenceImageUrl(objectUrl);

    if (previewImg) {
      previewImg.src = objectUrl;
      previewImg.alt = `Reference board — ${file.name}`;
    }
    if (filenameSpan) filenameSpan.textContent = file.name;
    if (chipDims) chipDims.textContent = `${width} × ${height} px`;
    if (chipSize) chipSize.textContent = formatBytes(file.size);
    if (chipType) chipType.textContent = detectTypeLabel(file);
    if (browseBtn) browseBtn.textContent = 'browse files';

    setState('ready');
    showToast('Reference uploaded ✓', 'ok');
  } catch (err) {
    fail(err && err.message ? err.message : 'Something went wrong. Please try again.');
  }
}

export function resetReference() {
  releaseObjectUrl();
  if (fileInput) fileInput.value = '';
  if (previewImg) previewImg.removeAttribute('src');
  if (browseBtn) browseBtn.textContent = 'browse files';
  setReferenceId(null);
  setReferenceSize(null);
  setReferenceImageUrl(null);
  setParts([]);
  setState('idle');
}

// ── Event wiring ──────────────────────────────────────────────────────────────

function openPicker() {
  if (!fileInput) return;
  fileInput.value = '';
  fileInput.click();
}

browseBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  openPicker();
});

dropZone?.addEventListener('click', () => openPicker());

dropZone?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    openPicker();
  }
});

btnChange?.addEventListener('click', () => openPicker());
btnRemove?.addEventListener('click', () => resetReference());

fileInput?.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (file) uploadFile(file);
  fileInput.value = '';
});

// Drag and drop
dropZone?.addEventListener('dragenter', (e) => {
  e.preventDefault();
  if (dropZone.dataset.state !== 'uploading') setState('dragover');
});
dropZone?.addEventListener('dragover', (e) => {
  e.preventDefault();
});
dropZone?.addEventListener('dragleave', (e) => {
  if (!dropZone.contains(e.relatedTarget) && dropZone.dataset.state === 'dragover') {
    setState('idle');
  }
});
dropZone?.addEventListener('drop', (e) => {
  e.preventDefault();
  if (dropZone.dataset.state === 'uploading') return;
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadFile(file);
  else setState('idle');
});

// Dropping outside any zone must not navigate away.
['dragover', 'drop'].forEach((evt) => {
  window.addEventListener(evt, (e) => e.preventDefault());
});

setState('idle');

export function initReference() { /* listeners attached above */ }
