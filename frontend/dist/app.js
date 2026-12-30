(function () {
  "use strict";

  const STORAGE_KEY = "doubt_router_backend_url";
  const TOPIC_ORDER = ["Python basics", "DSA", "Aptitude"];
  const TOPIC_META = {
    "Python basics": {
      fg: "#1d4ed8",
      bg: "#dbeafe",
      bar: "#2563eb",
      desc: "Syntax, built-ins, errors, I/O, OOP",
    },
    DSA: {
      fg: "#6d28d9",
      bg: "#ede9fe",
      bar: "#7c3aed",
      desc: "Complexity, trees, graphs, DP, arrays",
    },
    Aptitude: {
      fg: "#0f766e",
      bg: "#ccfbf1",
      bar: "#0d9488",
      desc: "Quant, probability, series, logic, ratios",
    },
  };

  const EXAMPLES = [
    ["Why do I get a KeyError when accessing a missing dict key?", "Python basics"],
    ["How does sliding window find the longest substring without repeats?", "DSA"],
    ["A train 150m long crosses a pole in 10s. What is its speed?", "Aptitude"],
    ["Why did my recursive function hit RecursionError in Python?", "Boundary"],
    ["How many handshakes occur among 10 people in a room?", "Boundary"],
    ["Why is checking x in a list slower than x in a set?", "Boundary"],
  ];

  const defaultUrl =
    (window.DOUBT_ROUTER_CONFIG && window.DOUBT_ROUTER_CONFIG.DEFAULT_BACKEND_URL) ||
    "http://127.0.0.1:8000";

  function normalizeUrl(raw) {
    const trimmed = (raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return defaultUrl;
    if (!/^https?:\/\//i.test(trimmed)) return "https://" + trimmed;
    return trimmed;
  }

  function getInitialBackendUrl() {
    const params = new URLSearchParams(window.location.search);
    const qp = params.get("backend");
    if (qp) return normalizeUrl(qp);
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) return normalizeUrl(stored);
    return normalizeUrl(defaultUrl);
  }

  let backendUrl = getInitialBackendUrl();
  let metricsLoaded = false;
  let lastBatchRows = [];

  // Elements
  const apiPill = document.getElementById("apiPill");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const apiConfigBar = document.getElementById("apiConfigBar");
  const backendUrlInput = document.getElementById("backendUrlInput");
  const saveBackendUrlBtn = document.getElementById("saveBackendUrlBtn");
  const resetBackendUrlBtn = document.getElementById("resetBackendUrlBtn");
  const offlineBanner = document.getElementById("offlineBanner");

  const examplesGrid = document.getElementById("examplesGrid");
  const questionInput = document.getElementById("questionInput");
  const routeBtn = document.getElementById("routeBtn");
  const datasetCaption = document.getElementById("datasetCaption");
  const predictionArea = document.getElementById("predictionArea");

  const kpiGrid = document.getElementById("kpiGrid");
  const cmImage = document.getElementById("cmImage");
  const compImage = document.getElementById("compImage");
  const compTableBody = document.querySelector("#compTable tbody");
  const errorsHeading = document.getElementById("errorsHeading");
  const errorsList = document.getElementById("errorsList");

  const batchInput = document.getElementById("batchInput");
  const batchFile = document.getElementById("batchFile");
  const batchFileName = document.getElementById("batchFileName");
  const batchBtn = document.getElementById("batchBtn");
  const downloadCsvBtn = document.getElementById("downloadCsvBtn");
  const batchError = document.getElementById("batchError");
  const batchResultsWrap = document.getElementById("batchResultsWrap");
  const batchTableBody = document.querySelector("#batchTable tbody");

  const curlSnippet = document.getElementById("curlSnippet");
  const docsLink = document.getElementById("docsLink");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(val) {
    return (Number(val) * 100).toFixed(1) + "%";
  }

  function updateApiReference() {
    backendUrlInput.value = backendUrl;
    curlSnippet.textContent =
      `curl -X POST "${backendUrl}/route" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"question": "How does binary search achieve O(log n) time?"}'`;
    docsLink.href = `${backendUrl}/docs`;
    docsLink.textContent = `${backendUrl}/docs`;
  }

  async function checkBackend() {
    statusDot.className = "status-dot";
    statusText.textContent = "Checking API…";
    offlineBanner.classList.add("hidden");
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 8000);
      const res = await fetch(`${backendUrl}/health`, { signal: controller.signal });
      clearTimeout(timeout);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      statusDot.className = "status-dot online";
      statusText.textContent = "API Online";
      return true;
    } catch (_) {
      statusDot.className = "status-dot offline";
      statusText.textContent = "API Offline";
      offlineBanner.innerHTML =
        `Cannot reach the FastAPI backend at <code>${escapeHtml(backendUrl)}</code>. ` +
        `Click <strong>API Offline</strong> above to enter your live Render backend URL ` +
        `(free Render backends may take ~30s to wake up).`;
      offlineBanner.classList.remove("hidden");
      return false;
    }
  }

  function renderExamples() {
    examplesGrid.innerHTML = EXAMPLES.map(
      ([q, tag], i) =>
        `<button class="example-chip" type="button" data-idx="${i}">
          <span class="example-tag">${escapeHtml(tag)}</span>
          ${escapeHtml(q.length > 56 ? q.slice(0, 53) + "…" : q)}
        </button>`
    ).join("");

    examplesGrid.querySelectorAll(".example-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [q] = EXAMPLES[Number(btn.dataset.idx)];
        questionInput.value = q;
        routeQuestion(q);
      });
    });
  }

  function renderPrediction(result) {
    const meta = TOPIC_META[result.topic] || TOPIC_META["Python basics"];
    const bars = TOPIC_ORDER.map((label) => {
      const prob = (result.probabilities && result.probabilities[label]) || 0;
      const barColor = TOPIC_META[label].bar;
      return `
        <div class="prob-row">
          <div class="prob-label">
            <span>${escapeHtml(label)}</span>
            <span>${pct(prob)}</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${Math.max(prob * 100, 1).toFixed(1)}%; background:${barColor};"></div>
          </div>
        </div>
      `;
    }).join("");

    const terms = result.top_terms || [];
    const termsHtml = terms.length
      ? `<div class="terms-heading">Top contributing n-grams</div>
         <div class="terms-list">
           ${terms
             .map(
               (t) =>
                 `<span class="term-chip">${escapeHtml(t.term)} (+${Number(t.weight).toFixed(2)})</span>`
             )
             .join("")}
         </div>`
      : "";

    let notice = "";
    if (result.known_vocabulary_match === false) {
      notice = `<div class="banner banner-warn">
        None of the words matched strong positive features from the training set.
        Treat this prediction as low-reliability and review manually.
      </div>`;
    } else if (result.confidence < 0.5) {
      notice = `<div class="banner banner-info">
        Low confidence (&lt; 50%): this doubt may span multiple topics or fall outside
        the 3 course categories.
      </div>`;
    }

    predictionArea.innerHTML = `
      <div class="card">
        <div style="display:flex; align-items:center; flex-wrap:wrap;">
          <span class="badge" style="color:${meta.fg}; background:${meta.bg};">${escapeHtml(result.topic)}</span>
          <span class="conf-text">Confidence: ${pct(result.confidence)}</span>
        </div>
        <div class="topic-desc">${escapeHtml(meta.desc)}</div>
        ${bars}
        ${termsHtml}
      </div>
      ${notice}
    `;
  }

  async function routeQuestion(rawQuestion) {
    const q = (rawQuestion ?? questionInput.value).trim();
    if (!q) {
      predictionArea.innerHTML =
        `<div class="banner banner-error">Please enter a student question before routing.</div>`;
      return;
    }
    routeBtn.disabled = true;
    routeBtn.textContent = "Routing…";
    try {
      const res = await fetch(`${backendUrl}/route`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderPrediction(data);
    } catch (err) {
      predictionArea.innerHTML = `<div class="banner banner-error">
        Could not route question: ${escapeHtml(err.message)}. Verify backend URL:
        <code>${escapeHtml(backendUrl)}</code>
      </div>`;
    } finally {
      routeBtn.disabled = false;
      routeBtn.textContent = "Route Doubt";
    }
  }

  async function loadMetrics(force = false) {
    if (metricsLoaded && !force) return;
    try {
      const res = await fetch(`${backendUrl}/metrics`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const m = await res.json();
      metricsLoaded = true;

      datasetCaption.textContent =
        `Backend: ${backendUrl} · Trained on ${m.dataset_size} labelled questions ` +
        `(${m.train_size} train / ${m.test_size} test).`;

      kpiGrid.innerHTML = [
        [pct(m.test_accuracy), "Test Accuracy"],
        [Number(m.test_macro_f1).toFixed(3), "Macro F1"],
        [pct(m.cv_5fold_mean), "5-Fold CV Mean"],
        [String(m.dataset_size), "Dataset Size"],
      ]
        .map(
          ([v, l]) =>
            `<div class="kpi-card"><div class="kpi-val">${escapeHtml(v)}</div><div class="kpi-lbl">${escapeHtml(l)}</div></div>`
        )
        .join("");

      cmImage.src = `${backendUrl}/metrics/confusion-matrix`;
      compImage.src = `${backendUrl}/metrics/model-comparison`;

      compTableBody.innerHTML = (m.model_comparison || [])
        .map(
          (row) => `<tr>
            <td>${escapeHtml(row.model)}</td>
            <td>${pct(row.test_accuracy)}</td>
            <td>${Number(row.test_macro_f1).toFixed(3)}</td>
            <td>${pct(row.cv_mean)}</td>
            <td>± ${pct(row.cv_std)}</td>
          </tr>`
        )
        .join("");

      const errs = m.misclassified_examples || [];
      errorsHeading.textContent = `Misclassified Held-Out Examples (${errs.length})`;
      if (!errs.length) {
        errorsList.innerHTML = `<p class="muted">Zero errors on this held-out split.</p>`;
      } else {
        errorsList.innerHTML = errs
          .map((err) => {
            const probs = Object.entries(err.probabilities || {})
              .map(([k, v]) => `${escapeHtml(k)}: ${pct(v)}`)
              .join(", ");
            const terms = (err.top_predicted_terms || [])
              .map((t) => `<code>${escapeHtml(t.term)}</code> (+${Number(t.contribution).toFixed(2)})`)
              .join(", ");
            return `<div class="error-item">
              <strong>ID #${escapeHtml(err.id)}:</strong> ${escapeHtml(err.question)}<br />
              <span style="color:#0f766e;"><strong>True:</strong> ${escapeHtml(err.true_topic)}</span>
              &nbsp;·&nbsp;
              <span style="color:#b45309;"><strong>Predicted:</strong> ${escapeHtml(err.predicted_topic)}</span><br />
              <span style="font-size:0.82rem; color:#475569;">${probs}</span>
              ${terms ? `<br /><span style="font-size:0.82rem; color:#475569;">Pushed toward ${escapeHtml(err.predicted_topic)} by: ${terms}</span>` : ""}
            </div>`;
          })
          .join("");
      }
    } catch (_) {
      datasetCaption.textContent = `Backend unavailable at ${backendUrl}`;
    }
  }

  function parseCsvQuestions(csvText) {
    const lines = csvText.split(/\r?\n/).filter((l) => l.trim());
    if (!lines.length) return [];
    const parseRow = (line) => {
      const cells = [];
      let cur = "";
      let inQuotes = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"' && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else if (ch === '"') {
          inQuotes = !inQuotes;
        } else if (ch === "," && !inQuotes) {
          cells.push(cur.trim());
          cur = "";
        } else {
          cur += ch;
        }
      }
      cells.push(cur.trim());
      return cells;
    };
    const headers = parseRow(lines[0]).map((h) => h.toLowerCase());
    const qIdx = headers.indexOf("question");
    if (qIdx === -1) throw new Error("Uploaded CSV must contain a 'question' column.");
    return lines
      .slice(1)
      .map((line) => parseRow(line)[qIdx] || "")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function toCsvCell(val) {
    const s = String(val ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  async function runBatch() {
    batchError.classList.add("hidden");
    batchResultsWrap.classList.add("hidden");
    downloadCsvBtn.classList.add("hidden");

    let questions = [];
    try {
      if (batchFile.files && batchFile.files[0]) {
        const text = await batchFile.files[0].text();
        questions = parseCsvQuestions(text);
      } else {
        questions = batchInput.value
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);
      }
    } catch (err) {
      batchError.textContent = err.message;
      batchError.classList.remove("hidden");
      return;
    }

    if (!questions.length) {
      batchError.textContent = "Add at least one question or upload a CSV file.";
      batchError.classList.remove("hidden");
      return;
    }

    batchBtn.disabled = true;
    batchBtn.textContent = "Routing…";
    try {
      const res = await fetch(`${backendUrl}/route/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ questions }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      lastBatchRows = data.results || [];
      batchTableBody.innerHTML = lastBatchRows
        .map(
          (r) => `<tr>
            <td>${escapeHtml(r.question)}</td>
            <td><span class="badge" style="font-size:0.8rem; padding:0.18rem 0.6rem; color:${TOPIC_META[r.topic].fg}; background:${TOPIC_META[r.topic].bg};">${escapeHtml(r.topic)}</span></td>
            <td>${pct(r.confidence)}</td>
          </tr>`
        )
        .join("");
      batchResultsWrap.classList.remove("hidden");
      downloadCsvBtn.classList.remove("hidden");
    } catch (err) {
      batchError.textContent = `Batch routing failed: ${err.message}`;
      batchError.classList.remove("hidden");
    } finally {
      batchBtn.disabled = false;
      batchBtn.textContent = "Route Batch";
    }
  }

  function downloadCsv() {
    if (!lastBatchRows.length) return;
    const header = "question,predicted_topic,confidence";
    const rows = lastBatchRows.map(
      (r) => `${toCsvCell(r.question)},${toCsvCell(r.topic)},${toCsvCell(pct(r.confidence))}`
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "routed_doubts.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  // Events
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
      if (tab.dataset.tab === "eval") loadMetrics();
    });
  });

  apiPill.addEventListener("click", () => apiConfigBar.classList.toggle("hidden"));

  saveBackendUrlBtn.addEventListener("click", async () => {
    backendUrl = normalizeUrl(backendUrlInput.value);
    localStorage.setItem(STORAGE_KEY, backendUrl);
    metricsLoaded = false;
    updateApiReference();
    const ok = await checkBackend();
    if (ok) {
      apiConfigBar.classList.add("hidden");
      loadMetrics(true);
    }
  });

  resetBackendUrlBtn.addEventListener("click", async () => {
    localStorage.removeItem(STORAGE_KEY);
    backendUrl = normalizeUrl(defaultUrl);
    metricsLoaded = false;
    updateApiReference();
    const ok = await checkBackend();
    if (ok) loadMetrics(true);
  });

  routeBtn.addEventListener("click", () => routeQuestion());
  questionInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") routeQuestion();
  });

  batchFile.addEventListener("change", () => {
    batchFileName.textContent = batchFile.files?.[0]?.name || "Upload CSV (optional)";
  });
  batchBtn.addEventListener("click", runBatch);
  downloadCsvBtn.addEventListener("click", downloadCsv);

  // Init
  renderExamples();
  updateApiReference();
  checkBackend().then((ok) => {
    if (ok) loadMetrics();
  });
})();
