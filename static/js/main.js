/**
 * main.js — entry point. Wires theme, stepper, canvas, calibration, and start-over dialog.
 * @module main
 */

import {
  getCurrentStep, setCurrentStep,
  getReferenceId, getReferenceSize, getReferenceImageUrl,
  getParts, setCalibrationStatus, reset,
  subscribe,
} from './state.js?v=4';
import { request, pollJob } from './api-client.js?v=4';
import { initReference, resetReference } from './reference.js?v=4';
import { initCanvas, clearSelection } from './annotation-canvas.js?v=4';
import { initResults } from './results.js?v=4';

// ── DOM references ──────────────────────────────────────────────────────────
const stepItems   = [1, 2, 3].map(n => document.getElementById(`step-btn-${n}`));
const stepBtns    = stepItems.map(li => li?.querySelector('.step-trigger'));
const sections    = ['step-reference', 'step-annotate', 'step-inspect']
                      .map(id => document.getElementById(id));
const btnNext     = document.getElementById('btn-next-to-annotate');
const btnCalib    = document.getElementById('btn-calibrate');
const btnBackRef  = document.getElementById('btn-back-to-reference');
const btnBackAnn  = document.getElementById('btn-back-to-annotate');
const btnStart    = document.getElementById('start-over');
const confirmDlg  = document.getElementById('confirm-dialog');
const btnTheme    = document.getElementById('theme-toggle');
const sensSlider  = document.getElementById('sensitivity-slider');
const sensValue   = document.getElementById('sensitivity-value');
const btnDebug    = document.getElementById('btn-toggle-debug');
const debugPanel  = document.getElementById('debug-content');
const calibProg   = document.getElementById('calibrate-progress');
const calibBar    = document.getElementById('calibrate-bar');
const calibStatus = document.getElementById('calibrate-status');
const annotateErr = document.getElementById('annotate-error');

// ── Theme toggle ─────────────────────────────────────────────────────────────
const THEME_KEY = 'boardinspect.theme';

function storedTheme() {
  try {
    const v = localStorage.getItem(THEME_KEY) || localStorage.getItem('bi-theme');
    return v === 'light' || v === 'dark' ? v : null;
  } catch {
    return null;
  }
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  if (btnTheme) {
    btnTheme.setAttribute(
      'aria-label',
      theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
    );
  }
}

if (btnTheme) {
  applyTheme(document.documentElement.getAttribute('data-theme') || 'light');
  btnTheme.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore */ }
  });

  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  mq.addEventListener('change', (e) => {
    if (!storedTheme()) applyTheme(e.matches ? 'dark' : 'light');
  });
}

// ── Sticky header shadow on scroll ───────────────────────────────────────────
const appHeader = document.getElementById('app-header');
if (appHeader) {
  window.addEventListener('scroll', () => {
    appHeader.classList.toggle('scrolled', window.scrollY > 4);
  }, { passive: true });
}

// ── Stepper rendering ───────────────────────────────────────────────────────
function renderStepper(step) {
  stepItems.forEach((li, i) => {
    const n = i + 1;
    if (li) {
      li.classList.toggle('is-current', n === step);
      li.classList.toggle('is-done', n < step);
      if (n === step) li.setAttribute('aria-current', 'step');
      else li.removeAttribute('aria-current');
    }
    const btn = stepBtns[i];
    if (btn) btn.disabled = n >= step;
  });

  sections.forEach((sec, i) => {
    if (!sec) return;
    const active = (i + 1) === step;
    sec.classList.toggle('active', active);
    sec.classList.toggle('hidden', !active);
  });

  const c12 = document.getElementById('connector-1-2');
  const c23 = document.getElementById('connector-2-3');
  if (c12) c12.classList.toggle('filled', step > 1);
  if (c23) c23.classList.toggle('filled', step > 2);

  const calHelper = document.getElementById('calibrate-helper');
  if (calHelper) calHelper.classList.toggle('hidden', getParts().length > 0);
}

function enterAnnotateStep() {
  goToStep(2);
  const refId = getReferenceId();
  const size = getReferenceSize();
  const imgUrl = getReferenceImageUrl();
  if (refId && size && imgUrl) {
    requestAnimationFrame(() => initCanvas(refId, size.width, size.height, imgUrl));
  }
}

function goToStep(n) {
  setCurrentStep(n);
  renderStepper(n);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Allow clicking completed step buttons to navigate back
stepBtns.forEach((btn, i) => {
  btn?.addEventListener('click', () => {
    const n = i + 1;
    if (n < getCurrentStep()) {
      if (n === 2) enterAnnotateStep();
      else goToStep(n);
    }
  });
});

// ── Step 1 → 2 ──────────────────────────────────────────────────────────────
btnNext?.addEventListener('click', () => {
  if (getReferenceId()) enterAnnotateStep();
});

subscribe('referenceId', (id) => {
  if (btnNext) btnNext.disabled = !id;
});

// ── Step 2 → 3 (save parts + calibrate) ──────────────────────────────────────
function showAnnotateError(msg) {
  if (!annotateErr) return;
  annotateErr.textContent = msg;
  annotateErr.classList.remove('hidden');
}

function clearAnnotateError() {
  if (!annotateErr) return;
  annotateErr.classList.add('hidden');
  annotateErr.textContent = '';
}

btnCalib?.addEventListener('click', async () => {
  const refId = getReferenceId();
  const parts = getParts();
  if (!refId || parts.length === 0) return;

  clearAnnotateError();
  btnCalib.disabled = true;
  if (btnBackRef) btnBackRef.disabled = true;
  setCalibrationStatus('running');
  calibProg?.classList.remove('hidden');
  if (calibBar) calibBar.style.width = '10%';
  if (calibStatus) calibStatus.textContent = '10%';

  try {
    await request('PUT', `/api/reference/${refId}/parts`, { parts });
    const job = await request('POST', `/api/reference/${refId}/calibrate`);
    await pollJob(job.job_id, (progress) => {
      const pct = Math.max(10, Math.min(100, Math.round((progress ?? 0) * 100)));
      if (calibBar) calibBar.style.width = `${pct}%`;
      if (calibStatus) calibStatus.textContent = `${pct}%`;
    }, 300);

    if (calibBar) calibBar.style.width = '100%';
    if (calibStatus) calibStatus.textContent = '100%';
    setCalibrationStatus('complete');
    clearSelection();
    goToStep(3);
  } catch (err) {
    setCalibrationStatus('failed');
    showAnnotateError(err?.message || 'Calibration failed. Please try again.');
  } finally {
    calibProg?.classList.add('hidden');
    btnCalib.disabled = getParts().length === 0;
    if (btnBackRef) btnBackRef.disabled = false;
  }
});

subscribe('parts', (parts) => {
  if (btnCalib) btnCalib.disabled = parts.length === 0;
  const calHelper = document.getElementById('calibrate-helper');
  if (calHelper) calHelper.classList.toggle('hidden', parts.length > 0);
});

// ── Back buttons ─────────────────────────────────────────────────────────────
btnBackRef?.addEventListener('click', () => goToStep(1));
btnBackAnn?.addEventListener('click', () => enterAnnotateStep());

// ── Start over (native <dialog>) ─────────────────────────────────────────────
function performStartOver() {
  const refId = getReferenceId();
  if (refId) {
    request('POST', `/api/reference/${refId}/reset`).catch(() => {});
  }
  resetReference();
  reset();
  const inspectResults = document.getElementById('inspect-results');
  if (inspectResults) inspectResults.innerHTML = '';
  const inspectErr = document.getElementById('inspect-error');
  if (inspectErr) inspectErr.classList.add('hidden');
  if (debugPanel) debugPanel.textContent = '(no results yet)';
  goToStep(1);
}

btnStart?.addEventListener('click', () => {
  if (confirmDlg && typeof confirmDlg.showModal === 'function') {
    confirmDlg.returnValue = '';
    confirmDlg.showModal();
  } else if (confirm('Start over? All current work will be lost.')) {
    performStartOver();
  }
});

confirmDlg?.addEventListener('close', () => {
  if (confirmDlg.returnValue === 'confirm') performStartOver();
});

// ── Sensitivity slider ───────────────────────────────────────────────────────
sensSlider?.addEventListener('input', () => {
  const val = sensSlider.value;
  if (sensValue) sensValue.textContent = val;
  sensSlider.setAttribute('aria-valuenow', val);
});

// ── Debug toggle ─────────────────────────────────────────────────────────────
btnDebug?.addEventListener('click', () => {
  const hidden = debugPanel?.classList.toggle('hidden');
  btnDebug.setAttribute('aria-expanded', hidden ? 'false' : 'true');
  btnDebug.textContent = hidden ? '▸ Show per-part scores' : '▾ Hide per-part scores';
});

// ── Health check on start-up ─────────────────────────────────────────────────
async function init() {
  try {
    await request('GET', '/health');
    console.log('BoardInspect server: OK');
  } catch (err) {
    console.warn('Health check failed:', err.message);
  }
  renderStepper(getCurrentStep());
}

init();
initReference();
initResults();
