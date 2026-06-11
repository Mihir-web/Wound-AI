/* ──────────────────────────────────────────────────────────────────────────
   WoundAI Self-Running Demo
   Reads a step list, drives the UI, and shows narration captions.
   Optional browser TTS via SpeechSynthesis.
   ──────────────────────────────────────────────────────────────────────────
   Trigger from:
     • "Watch Demo" button on login page
     • URL hash:  http://localhost:5050/#demo
     • Console:   WoundAIDemo.start()
   Stop:
     • Floating "Stop demo" button (top-right while running)
     • Esc key
   ────────────────────────────────────────────────────────────────────────── */

(function () {
  'use strict';

  // ── State ──────────────────────────────────────────────────────────────
  let running = false;
  let stopRequested = false;
  let useVoice = false;            // toggle in UI; defaults off
  let currentUtter = null;
  let stepIndex = 0;

  // ── Helpers ────────────────────────────────────────────────────────────
  function $(sel) { return document.querySelector(sel); }
  function $$(sel) { return Array.from(document.querySelectorAll(sel)); }

  function sleep(ms) {
    return new Promise((res) => {
      const start = Date.now();
      function tick() {
        if (stopRequested) return res(); // resolves early on stop
        if (Date.now() - start >= ms) return res();
        setTimeout(tick, Math.min(80, ms - (Date.now() - start)));
      }
      tick();
    });
  }

  async function waitFor(selector, timeoutMs = 4000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      if (stopRequested) return null;
      const el = typeof selector === 'function' ? selector() : $(selector);
      if (el && el.offsetParent !== null) return el;
      await sleep(80);
    }
    return null;
  }

  function speak(text) {
    if (!useVoice || !window.speechSynthesis) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.0;
      u.pitch = 1.0;
      u.lang = 'en-US';
      currentUtter = u;
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  // ── Caption + control overlay ─────────────────────────────────────────
  function ensureOverlay() {
    if ($('#wai-demo-overlay')) return;

    const css = document.createElement('style');
    css.textContent = `
      #wai-demo-overlay{position:fixed;inset:0;pointer-events:none;z-index:9000;font-family:'DM Sans',sans-serif}
      #wai-demo-caption{
        position:fixed;left:50%;bottom:32px;transform:translateX(-50%);
        max-width:760px;width:calc(100% - 48px);
        background:rgba(15,23,42,.92);color:#f1f5f9;
        backdrop-filter:blur(12px) saturate(140%);
        border:1px solid rgba(255,255,255,.12);
        border-radius:16px;padding:18px 22px;
        box-shadow:0 14px 40px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.08);
        font-size:16px;line-height:1.5;letter-spacing:.1px;
        opacity:0;transition:opacity .35s ease, transform .35s cubic-bezier(.2,.9,.3,1);
        pointer-events:auto;
      }
      #wai-demo-caption.visible{opacity:1}
      #wai-demo-caption .lbl{font-size:11px;color:#60a5fa;text-transform:uppercase;letter-spacing:.8px;font-weight:600;margin-bottom:6px;display:flex;align-items:center;gap:8px}
      #wai-demo-caption .lbl::before{content:'';width:7px;height:7px;border-radius:50%;background:#60a5fa;box-shadow:0 0 0 4px rgba(96,165,250,.3);animation:wai-demo-pulse 1.6s ease-in-out infinite}
      @keyframes wai-demo-pulse{50%{opacity:.4}}
      #wai-demo-progress{
        position:absolute;left:0;bottom:0;height:3px;background:linear-gradient(90deg,#3b82f6,#14b8a6);
        border-radius:0 0 16px 16px;width:0%;transition:width .25s linear;
      }
      #wai-demo-controls{
        position:fixed;top:18px;right:20px;display:flex;gap:8px;align-items:center;
        background:rgba(15,23,42,.92);color:#f1f5f9;
        padding:8px 10px;border-radius:30px;
        border:1px solid rgba(255,255,255,.12);
        box-shadow:0 8px 24px rgba(0,0,0,.3);
        font-size:13px;pointer-events:auto;z-index:9001;
      }
      #wai-demo-controls button{
        background:transparent;border:1px solid transparent;
        color:inherit;font-family:inherit;font-size:13px;font-weight:500;
        padding:5px 11px;border-radius:18px;cursor:pointer;display:flex;align-items:center;gap:5px;
        transition:all .12s;
      }
      #wai-demo-controls button:hover{background:rgba(255,255,255,.08)}
      #wai-demo-controls .stop{color:#fca5a5;border-color:rgba(252,165,165,.3)}
      #wai-demo-controls .stop:hover{background:rgba(220,38,38,.15)}
      #wai-demo-controls .voice-on{color:#86efac;border-color:rgba(134,239,172,.3)}
      #wai-demo-highlight{
        position:fixed;pointer-events:none;z-index:8999;
        border-radius:14px;
        box-shadow:0 0 0 3px #3b82f6, 0 0 0 12px rgba(59,130,246,.18), 0 0 36px rgba(59,130,246,.5);
        transition:all .35s cubic-bezier(.2,.9,.3,1);
        opacity:0;
      }
      #wai-demo-highlight.visible{opacity:1}
      #wai-demo-startbtn{
        margin-top:14px;width:100%;padding:11px;
        background:rgba(255,255,255,.08);border:1px dashed rgba(255,255,255,.2);
        color:#f1f5f9;font-family:inherit;font-size:13.5px;font-weight:500;
        border-radius:11px;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;
        transition:all .15s;
      }
      #wai-demo-startbtn:hover{background:rgba(255,255,255,.12);border-style:solid}
    `;
    document.head.appendChild(css);

    const overlay = document.createElement('div');
    overlay.id = 'wai-demo-overlay';
    overlay.innerHTML = `
      <div id="wai-demo-highlight"></div>
      <div id="wai-demo-controls" class="hidden">
        <span style="opacity:.75">DEMO</span>
        <button class="voice" id="wai-voice-toggle" title="Toggle narration voice">🔇 Voice</button>
        <button class="stop" id="wai-stop-btn">✕ Stop</button>
      </div>
      <div id="wai-demo-caption">
        <div class="lbl"><span id="wai-demo-step">Step</span></div>
        <div id="wai-demo-text">…</div>
        <div id="wai-demo-progress"></div>
      </div>
    `;
    document.body.appendChild(overlay);

    $('#wai-stop-btn').addEventListener('click', stop);
    $('#wai-voice-toggle').addEventListener('click', toggleVoice);
    document.addEventListener('keydown', (e) => {
      if (running && e.key === 'Escape') stop();
    });
  }

  function toggleVoice() {
    useVoice = !useVoice;
    const btn = $('#wai-voice-toggle');
    if (btn) {
      btn.textContent = useVoice ? '🔊 Voice' : '🔇 Voice';
      btn.className = 'voice' + (useVoice ? ' voice-on' : '');
    }
    if (!useVoice && window.speechSynthesis) window.speechSynthesis.cancel();
  }

  function showCaption(text, stepLbl) {
    const cap = $('#wai-demo-caption');
    const txt = $('#wai-demo-text');
    const step = $('#wai-demo-step');
    if (!cap) return;
    txt.textContent = text;
    step.textContent = stepLbl || `Step ${stepIndex + 1} of ${SCRIPT.length}`;
    cap.classList.add('visible');
  }

  function hideCaption() {
    $('#wai-demo-caption')?.classList.remove('visible');
  }

  function setProgress(pct) {
    const bar = $('#wai-demo-progress');
    if (bar) bar.style.width = Math.max(0, Math.min(100, pct)) + '%';
  }

  function highlight(el) {
    const ring = $('#wai-demo-highlight');
    if (!ring) return;
    if (!el) { ring.classList.remove('visible'); return; }
    const r = el.getBoundingClientRect();
    ring.style.left = (r.left - 6) + 'px';
    ring.style.top  = (r.top  - 6) + 'px';
    ring.style.width  = (r.width  + 12) + 'px';
    ring.style.height = (r.height + 12) + 'px';
    ring.classList.add('visible');
  }

  function clearHighlight() {
    $('#wai-demo-highlight')?.classList.remove('visible');
  }

  function showControls(yes) {
    const c = $('#wai-demo-controls');
    if (c) c.classList.toggle('hidden', !yes);
  }

  // ── Step primitives ────────────────────────────────────────────────────
  async function narrate(text, ms = 4000, opts = {}) {
    if (!running || stopRequested) return;
    showCaption(text);
    speak(text);
    if (opts.highlightSelector) {
      const el = await waitFor(opts.highlightSelector, 1500);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        await sleep(220);
        highlight(el);
      }
    }
    await sleep(ms);
    if (!opts.keepHighlight) clearHighlight();
  }

  async function clickSelector(selector, timeoutMs = 4000) {
    const el = await waitFor(selector, timeoutMs);
    if (!el) { console.warn('[demo] missing target', selector); return null; }
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    await sleep(220);
    highlight(el);
    await sleep(450);
    el.click();
    await sleep(180);
    clearHighlight();
    return el;
  }

  async function callFn(fn) {
    try { await fn(); } catch (e) { console.warn('[demo] step fn failed', e); }
  }

  // ── Demo script (sequence of async steps) ──────────────────────────────
  const SCRIPT = [
    // ── 1. Login
    {
      label: 'Welcome',
      run: async () => {
        await narrate(
          'Welcome to WoundAI. A clinical wound-care platform that runs entirely on your network — no patient data leaves the building.',
          5000
        );
      },
    },
    {
      label: 'Sign in',
      run: async () => {
        await narrate('Signing in as Sarah Chen, a wound care nurse.', 2500,
          { highlightSelector: '.qd-btn:nth-child(1)', keepHighlight: true });
        await clickSelector('.qd-btn:nth-child(1)');
        await sleep(800);
      },
    },

    // ── 2. Dashboard
    {
      label: 'Dashboard',
      run: async () => {
        await waitFor('#kpi-patients', 3000);
        await narrate(
          'The clinical dashboard. Six KPIs at the top: active patients, wounds tracked, deteriorating, high-risk by Braden, currently healing, and the average Braden score.',
          7000,
          { highlightSelector: '.kpi-grid', keepHighlight: true }
        );
        clearHighlight();
      },
    },
    {
      label: 'Charts',
      run: async () => {
        await narrate(
          'Five charts: wound type distribution, healing trajectory, daily assessments over 30 days, wounds by ward, and NPIAP stage breakdown.',
          7000,
          { highlightSelector: '#chart-types', keepHighlight: true }
        );
        clearHighlight();
      },
    },
    {
      label: 'Patients needing attention',
      run: async () => {
        await narrate(
          'Down here, patients flagged as deteriorating or with a low Braden score. Sorted by urgency, one click takes me into any of them.',
          5500,
          { highlightSelector: '#attention-list', keepHighlight: true }
        );
        clearHighlight();
      },
    },

    // ── 3. Patients roster
    {
      label: 'Patient roster',
      run: async () => {
        await narrate('Here is the full roster — thirteen patients across six wards.', 3500);
        await clickSelector('.nav-btn:nth-child(2)');
        await waitFor('#patient-grid .pt-card', 3000);
      },
    },
    {
      label: 'Open patient',
      run: async () => {
        await narrate(
          'Opening Patricia O\'Brien. She\'s an 81-year-old in long-term care with three active pressure wounds.',
          5000
        );
        const target = $$('#patient-grid .pt-card').find(c => c.textContent.includes("O'Brien"));
        if (target) {
          target.scrollIntoView({ behavior: 'smooth', block: 'center' });
          highlight(target);
          await sleep(900);
          clearHighlight();
          target.click();
        } else {
          // fallback by API
          if (typeof openPatient === 'function') openPatient('MRN-558721');
        }
        await waitFor('#body-diagram svg', 3000);
      },
    },

    // ── 4. Body map + wound timeline
    {
      label: 'Body map',
      run: async () => {
        await narrate(
          'The body map is the centrepiece. Anterior on the left, posterior on the right. Coloured markers are active wounds — green is healing, amber stalled, red deteriorating.',
          7500,
          { highlightSelector: '#body-diagram', keepHighlight: true }
        );
        clearHighlight();
      },
    },
    {
      label: 'Open wound timeline',
      run: async () => {
        await narrate('Tapping the deteriorating sacral wound opens its full history.', 3500);
        // Find a marker for a deteriorating wound and click it
        const marker = document.querySelector('#body-diagram .wound-marker');
        if (marker) {
          marker.scrollIntoView({ behavior: 'smooth', block: 'center' });
          highlight(marker);
          await sleep(700);
          marker.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, view: window }));
          // The marker's onclick is on a child <g>, simulate via the wound id
          if (typeof openWoundModal === 'function') {
            const w = (typeof currentPatient !== 'undefined' && currentPatient && currentPatient.wounds[0]);
            if (w) openWoundModal(w.id);
          }
          clearHighlight();
        }
        await waitFor('#wound-modal:not(.hidden)', 2500);
      },
    },
    {
      label: 'Wound timeline',
      run: async () => {
        await narrate(
          'KPIs at the top. Two charts — area and depth trend, plus tissue composition over time. And a photo timeline with every capture stored against the wound.',
          7500,
          { highlightSelector: '#wm-photos', keepHighlight: true }
        );
        clearHighlight();
        await sleep(400);
        const closeBtn = Array.from(document.querySelectorAll('#wound-modal .modal-header button'))
          .find(b => /close/i.test(b.textContent));
        if (closeBtn) closeBtn.click();
        await sleep(400);
      },
    },

    // ── 5. Add new wound
    {
      label: 'Add new wound',
      run: async () => {
        await narrate(
          'To document a new wound, the nurse taps an empty body location. Every anatomical position is a tap target.',
          5500
        );
        // Open the add-wound modal directly for reliability
        if (typeof openAddWoundModal === 'function') openAddWoundModal('Right Forearm');
        await waitFor('#add-wound-modal:not(.hidden)', 2000);
        await narrate(
          'Pick the wound type, an initial NPIAP stage, and confirm. The system creates the record and jumps to the capture screen.',
          5500
        );
        // Close the modal — for the demo we won't actually add a new wound
        const cancel = Array.from(document.querySelectorAll('#add-wound-modal button'))
          .find(b => /cancel/i.test(b.textContent));
        if (cancel) cancel.click();
        await sleep(400);
      },
    },

    // ── 6. AI analysis
    {
      label: 'Open assessment',
      run: async () => {
        await narrate(
          'Opening a fresh assessment screen — capture from iPad, mobile, or directly from a MolecuLight device via the EMR.',
          5500
        );
        if (typeof nav === 'function') nav('assessment', null);
        await waitFor('#fileInput', 2000);
      },
    },
    {
      label: 'Capture sources',
      run: async () => {
        await narrate(
          'Two capture sources side by side. Camera for standard photos. MolecuLight pulls the latest paired white-light and fluorescence study from Epic.',
          7500,
          { highlightSelector: '.source-toggle', keepHighlight: true }
        );
        clearHighlight();
      },
    },

    // ── 7. MolecuLight EMR
    {
      label: 'MolecuLight EMR fetch',
      run: async () => {
        await clickSelector('#src-moleculight');
        await sleep(600);
        await narrate(
          'MolecuLight devices export captures directly to Epic. WoundAI fetches the latest study from Epic FHIR — never from the device.',
          6500,
          { highlightSelector: '#ml-fetch-btn', keepHighlight: true }
        );
        clearHighlight();
        await clickSelector('#ml-fetch-btn');
        await waitFor('#ml-result:not(.hidden)', 4000);
        await narrate(
          'White-light on the left, fluorescence on the right. Provenance metadata, study ID, capture time — all from the EMR.',
          6500,
          { highlightSelector: '#ml-result', keepHighlight: true }
        );
        clearHighlight();
      },
    },
    {
      label: 'Run analysis',
      run: async () => {
        await narrate(
          'Running the AI. Wound-type classifier, segmentation, OpenCV tissue analysis, and bacterial fluorescence — all locally, in seconds.',
          5500
        );
        const runBtn = await waitFor('#analyze-btn-wrap button', 2000);
        if (runBtn) runBtn.click();
        await waitFor('#results-body:not(.hidden)', 8000);
      },
    },
    {
      label: 'Results',
      run: async () => {
        await sleep(800);
        await narrate(
          'Top three wound type predictions with confidence bars. Length, width, and area derived from the segmentation mask. Tissue percentages from OpenCV.',
          7500,
          { highlightSelector: '#wound-type-block', keepHighlight: true }
        );
        clearHighlight();
        await narrate(
          'And critically — clinician override. Every value can be edited before pushing to Epic. The override is recorded in the audit log.',
          6000,
          { highlightSelector: '#override-panel', keepHighlight: true }
        );
        clearHighlight();
      },
    },

    // ── 8. Demo flag honesty
    {
      label: 'Honest disclosure',
      run: async () => {
        await narrate(
          'Five outputs are flagged DEMO — NPIAP stage, healing trajectory, infection risk, deterioration, depth. We refuse to ship these as trained because no public dataset has those labels. UHN clinical data unlocks them in three to four months.',
          11000,
          { highlightSelector: '#demo-banner', keepHighlight: true }
        );
        clearHighlight();
      },
    },

    // ── 9. Close
    {
      label: 'Closing',
      run: async () => {
        if (typeof nav === 'function') nav('dashboard', null);
        await waitFor('#kpi-patients', 2000);
        await narrate(
          'WoundAI. PHIPA-first. Clinician-controlled. Honest about what is trained and what is not. Thank you for watching.',
          7000
        );
      },
    },
  ];

  // ── Driver ──────────────────────────────────────────────────────────────
  async function start(opts) {
    if (running) return;
    opts = opts || {};
    if (opts.voice) useVoice = true;

    ensureOverlay();
    showControls(true);

    // If currently logged in, sign out so the demo starts at the login page
    try {
      if (typeof currentUser !== 'undefined' && currentUser && typeof doLogout === 'function') {
        doLogout();
        await sleep(400);
      }
    } catch (_) {}

    running = true;
    stopRequested = false;
    stepIndex = 0;

    for (let i = 0; i < SCRIPT.length; i++) {
      if (stopRequested) break;
      stepIndex = i;
      const s = SCRIPT[i];
      setProgress(((i) / SCRIPT.length) * 100);
      $('#wai-demo-step').textContent = `${i + 1} / ${SCRIPT.length} · ${s.label}`;
      try {
        await s.run();
      } catch (e) {
        console.warn('[demo] step error', s.label, e);
      }
    }

    setProgress(100);
    if (!stopRequested) {
      hideCaption();
      await sleep(900);
    }
    finish();
  }

  function stop() {
    if (!running) return;
    stopRequested = true;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
  }

  function finish() {
    running = false;
    stopRequested = false;
    showControls(false);
    clearHighlight();
    hideCaption();
  }

  // Auto-start if URL has #demo
  function maybeAutoStart() {
    if ((location.hash || '').toLowerCase().includes('demo')) {
      // small delay so the page finishes rendering
      setTimeout(() => start({ voice: false }), 600);
    }
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', maybeAutoStart);
  } else {
    maybeAutoStart();
  }

  // Public API
  window.WoundAIDemo = { start, stop };
})();
