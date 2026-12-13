/* ==========================================================================
   Supervised ML Workbench — Interactive Canvas, Dataset Views & Localhost API
   ========================================================================== */

(function () {
  "use strict";

  let results = window.ML_LAB_RESULTS || null;
  let localhostOnline = false;

  // ---------- Toast Helper ----------
  const toastEl = document.getElementById("toast");
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("visible"), 2600);
  }

  // ---------- Theme & Chrome Controls ----------
  const root = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const themeLabel = document.getElementById("themeLabel");
  const savedTheme = localStorage.getItem("ml_workbench_theme") || "light";
  if (savedTheme === "dark") {
    root.setAttribute("data-theme", "dark");
    themeLabel.textContent = "Light";
  }

  themeToggle.addEventListener("click", () => {
    const isDark = root.getAttribute("data-theme") === "dark";
    if (isDark) {
      root.removeAttribute("data-theme");
      localStorage.setItem("ml_workbench_theme", "light");
      themeLabel.textContent = "Dark";
    } else {
      root.setAttribute("data-theme", "dark");
      localStorage.setItem("ml_workbench_theme", "dark");
      themeLabel.textContent = "Light";
    }
    redrawAllCanvases();
  });

  document.getElementById("printBtn").addEventListener("click", () => window.print());

  const menuToggle = document.getElementById("menuToggle");
  const sidebar = document.getElementById("sidebar");
  menuToggle.addEventListener("click", () => sidebar.classList.toggle("open"));
  sidebar.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => sidebar.classList.remove("open"));
  });

  // Scroll Progress Bar
  const scrollProgress = document.getElementById("scrollProgress");
  window.addEventListener(
    "scroll",
    () => {
      const doc = document.documentElement;
      const maxScroll = Math.max(1, doc.scrollHeight - doc.clientHeight);
      scrollProgress.style.width = `${Math.min(100, (window.scrollY / maxScroll) * 100)}%`;
    },
    { passive: true }
  );

  // ---------- Tabs & Copy Buttons ----------
  document.querySelectorAll(".tabs").forEach((tabBar) => {
    const buttons = tabBar.querySelectorAll(".tab-btn");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.tab;
        const section = tabBar.closest(".section");
        buttons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        section.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === targetId);
        });
      });
    });
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const codeEl = document.getElementById(btn.dataset.copy);
      if (!codeEl) return;
      navigator.clipboard.writeText(codeEl.textContent).then(() => {
        const orig = btn.textContent;
        btn.textContent = "Copied";
        showToast("Python snippet copied to clipboard");
        setTimeout(() => {
          btn.textContent = orig;
        }, 1400);
      });
    });
  });

  // ---------- Lightbox Modal for Matplotlib Figures ----------
  const lightbox = document.getElementById("chartLightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxClose = document.getElementById("lightboxClose");

  function closeLightbox() {
    lightbox.classList.add("is-hidden");
    lightboxImg.src = "";
  }

  document.querySelectorAll(".zoomable-chart").forEach((img) => {
    img.addEventListener("click", () => {
      lightboxImg.src = img.src;
      lightboxTitle.textContent = img.alt || "Matplotlib Figure";
      lightbox.classList.remove("is-hidden");
    });
  });

  lightboxClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });

  // ---------- Search Filter & '/' Keyboard Shortcut ----------
  const searchInput = document.getElementById("searchInput");
  const searchableSections = document.querySelectorAll(".searchable-section");
  searchInput.addEventListener("input", () => {
    const q = searchInput.value.trim().toLowerCase();
    searchableSections.forEach((sec) => {
      if (!q) {
        sec.classList.remove("is-hidden");
        return;
      }
      const text = (sec.dataset.keywords + " " + sec.textContent).toLowerCase();
      sec.classList.toggle("is-hidden", !text.includes(q));
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.classList.contains("is-hidden")) {
      closeLightbox();
      return;
    }
    if (e.key === "/" && document.activeElement !== searchInput && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      searchInput.focus();
    }
  });

  // ---------- Active Sidebar Link Highlight ----------
  const navLinks = Array.from(document.querySelectorAll(".sidebar .nav-link"));
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const id = entry.target.id;
          navLinks.forEach((link) => {
            link.classList.toggle("active", link.getAttribute("href") === "#" + id);
          });
        }
      });
    },
    { rootMargin: "-25% 0px -65% 0px" }
  );
  searchableSections.forEach((sec) => observer.observe(sec));

  // ---------- Populate KPIs, Datasets, and Metadata ----------
  function renderDatasetTables(data) {
    if (!data) return;

    document.getElementById("linDataTable").innerHTML = `
      <table>
        <thead><tr><th>#</th><th>Hours Studied</th><th>Exam Score</th><th>Split</th></tr></thead>
        <tbody>
          ${data.linear_regression.points
            .map(
              (p, i) => `<tr>
                <td>${i + 1}</td>
                <td>${p.hours.toFixed(1)}</td>
                <td>${p.score.toFixed(2)}</td>
                <td><span class="tag-pill ${p.split === "test" ? "tag-test" : "tag-train"}">${p.split.toUpperCase()}</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("logDataTable").innerHTML = `
      <table>
        <thead><tr><th>#</th><th>Hours Studied</th><th>Outcome</th></tr></thead>
        <tbody>
          ${data.logistic_regression.points
            .map(
              (p, i) => `<tr>
                <td>${i + 1}</td>
                <td>${p.hours.toFixed(1)}</td>
                <td><span class="tag-pill ${p.passed === 1 ? "tag-pos" : "tag-neg"}">${p.passed === 1 ? "PASS (1)" : "FAIL (0)"}</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("knnDataTable").innerHTML = `
      <table>
        <thead><tr><th>#</th><th>Weight (g)</th><th>Length (cm)</th><th>Fruit Class</th><th>Split</th></tr></thead>
        <tbody>
          ${data.knn.points
            .slice(0, 20)
            .map(
              (p, i) => `<tr>
                <td>${i + 1}</td>
                <td>${p.weight.toFixed(2)}</td>
                <td>${p.length.toFixed(2)}</td>
                <td><span class="tag-pill ${p.label === 0 ? "tag-neg" : "tag-test"}">${p.name}</span></td>
                <td><span class="tag-pill ${p.split === "test" ? "tag-test" : "tag-train"}">${p.split.toUpperCase()}</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const dtRows = data.decision_tree.sample_rows || [];
    document.getElementById("dtDataTable").innerHTML = dtRows.length
      ? `<table>
          <thead><tr><th>Credit Score</th><th>Annual Income ($k)</th><th>Existing Debt</th><th>Decision</th></tr></thead>
          <tbody>
            ${dtRows
              .map(
                (r) => `<tr>
                  <td>${r.Credit_Score}</td>
                  <td>$${r.Annual_Income_k}k</td>
                  <td>${r.Existing_Debt === 1 ? "Yes (1)" : "No (0)"}</td>
                  <td><span class="tag-pill ${r.Loan_Approved === 1 ? "tag-pos" : "tag-neg"}">${r.Loan_Approved === 1 ? "APPROVED" : "REJECTED"}</span></td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`
      : "<p style='padding:14px;margin:0;color:var(--text-muted)'>Run Python pipeline to populate loan sample rows.</p>";

    const rfRows = data.random_forest.sample_rows || [];
    document.getElementById("rfDataTable").innerHTML = rfRows.length
      ? `<table>
          <thead><tr><th>Age</th><th>Cholesterol</th><th>Blood Pressure</th><th>BMI</th><th>Heart Risk</th></tr></thead>
          <tbody>
            ${rfRows
              .map(
                (r) => `<tr>
                  <td>${r.Age}</td>
                  <td>${r.Cholesterol}</td>
                  <td>${r.Blood_Pressure}</td>
                  <td>${r.BMI}</td>
                  <td><span class="tag-pill ${r.Heart_Risk === 1 ? "tag-neg" : "tag-pos"}">${r.Heart_Risk === 1 ? "HIGH RISK (1)" : "LOW RISK (0)"}</span></td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`
      : "<p style='padding:14px;margin:0;color:var(--text-muted)'>Run Python pipeline to populate patient sample rows.</p>";
  }

  function applyResults(data) {
    if (!data) return;
    results = data;

    document.getElementById("kpiLinearR2").textContent = data.linear_regression.metrics.r2.toFixed(3);
    document.getElementById("kpiLinearMae").textContent = `MAE: ${data.linear_regression.metrics.mae.toFixed(2)} marks`;

    document.getElementById("kpiLogisticAcc").textContent = `${(data.logistic_regression.accuracy * 100).toFixed(1)}%`;
    document.getElementById("kpiLogisticBoundary").textContent = `Boundary: ${data.logistic_regression.decision_boundary_hours.toFixed(2)} hrs`;

    document.getElementById("kpiKnnAcc").textContent = `${(data.knn.accuracy * 100).toFixed(1)}%`;
    document.getElementById("kpiTreeAcc").textContent = `${(data.decision_tree.classifier_accuracy * 100).toFixed(1)}%`;

    document.getElementById("kpiRfAcc").textContent = `${(data.random_forest.random_forest_accuracy * 100).toFixed(1)}%`;
    document.getElementById("kpiSingleTreeNote").textContent = `vs Single Tree: ${(data.random_forest.single_tree_accuracy * 100).toFixed(1)}%`;

    document.getElementById("dtRulesText").textContent = data.decision_tree.rules_text;
    document.getElementById("dtAccOut").textContent = `${(data.decision_tree.classifier_accuracy * 100).toFixed(1)}%`;
    document.getElementById("dtRegOut").textContent = `$${Number(data.decision_tree.regressor.predicted_price_usd).toLocaleString()}`;

    document.getElementById("rfSingleAcc").textContent = `${(data.random_forest.single_tree_accuracy * 100).toFixed(1)}%`;
    document.getElementById("rfEnsembleAcc").textContent = `${(data.random_forest.random_forest_accuracy * 100).toFixed(1)}%`;
    document.getElementById("rfCarPrice").textContent = `$${Number(data.random_forest.car_regressor.predicted_value_usd).toLocaleString()}`;

    const barsWrap = document.getElementById("rfImportanceBars");
    barsWrap.innerHTML = data.random_forest.feature_importances
      .map(
        (item) => `
      <div class="bar-row">
        <span>${item.feature.replace("_", " ")}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(item.score * 100).toFixed(1)}%"></div></div>
        <span class="mono" style="text-align:right">${(item.score * 100).toFixed(1)}%</span>
      </div>`
      )
      .join("");

    renderDatasetTables(data);
  }

  // ---------- Localhost Health & Live Execution ----------
  const serverPill = document.getElementById("serverPill");
  const serverStatusText = document.getElementById("serverStatusText");
  const runPipelineBtn = document.getElementById("runPipelineBtn");
  const runBtnText = document.getElementById("runBtnText");
  const runIcon = document.getElementById("runIcon");
  const consoleDrawer = document.getElementById("consoleDrawer");
  const consoleSummary = document.getElementById("consoleSummary");
  const consoleOutput = document.getElementById("consoleOutput");

  async function detectLocalhost() {
    if (window.location.protocol === "file:") {
      serverStatusText.textContent = "Static File Mode";
      runPipelineBtn.title = "Start server.py to enable live Python execution";
      return;
    }
    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      if (resp.ok) {
        localhostOnline = true;
        serverPill.classList.add("online");
        serverStatusText.textContent = "Localhost Connected";
      } else {
        serverStatusText.textContent = "Static HTTP";
      }
    } catch {
      serverStatusText.textContent = "Static Mode";
    }
  }

  runPipelineBtn.addEventListener("click", async () => {
    if (!localhostOnline) {
      showToast("Start server.py to execute Python live from the browser");
      return;
    }
    runPipelineBtn.disabled = true;
    runBtnText.textContent = "Running...";
    runIcon.classList.add("spin");
    try {
      const resp = await fetch("/api/run", { method: "POST" });
      const payload = await resp.json();
      if (!resp.ok || payload.status !== "ok") {
        showToast("Python execution failed; check console drawer");
        consoleDrawer.classList.remove("is-hidden");
        consoleDrawer.open = true;
        consoleOutput.textContent = payload.stderr || "Unknown execution error";
        return;
      }

      applyResults(payload.results);
      // Sync live lab points and parameters
      linPoints = payload.results.linear_regression.points.map((p) => ({ x: p.hours, y: p.score, split: p.split }));
      redrawAllCanvases();

      // Bust image cache for all Matplotlib PNG charts
      const stamp = Date.now();
      document.querySelectorAll(".zoomable-chart").forEach((img) => {
        const base = img.getAttribute("src").split("?")[0];
        img.setAttribute("src", `${base}?v=${stamp}`);
      });

      consoleDrawer.classList.remove("is-hidden");
      consoleSummary.textContent = `Python Execution Console Log (completed in ${payload.elapsed_ms} ms)`;
      consoleOutput.textContent = payload.stdout || "";
      showToast(`Python models re-executed in ${payload.elapsed_ms} ms`);
    } catch (err) {
      showToast("Could not reach /api/run on localhost");
    } finally {
      runPipelineBtn.disabled = false;
      runBtnText.textContent = "Run Python";
      runIcon.classList.remove("spin");
    }
  });

  // Helper to fetch CSS theme colors for canvas rendering
  function themeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      surface: cs.getPropertyValue("--bg-surface").trim(),
      subtle: cs.getPropertyValue("--bg-subtle").trim(),
      ink: cs.getPropertyValue("--text-primary").trim(),
      muted: cs.getPropertyValue("--text-muted").trim(),
      border: cs.getPropertyValue("--border-color").trim(),
      primary: cs.getPropertyValue("--accent-primary").trim(),
      teal: cs.getPropertyValue("--accent-teal").trim(),
      amber: cs.getPropertyValue("--accent-amber").trim(),
      crimson: cs.getPropertyValue("--accent-crimson").trim(),
    };
  }

  // =========================================================================
  // 1. LINEAR REGRESSION INTERACTIVE LAB
  // =========================================================================
  const linCanvas = document.getElementById("linearCanvas");
  const linCtx = linCanvas.getContext("2d");
  const defaultLinPoints = results
    ? results.linear_regression.points.map((p) => ({ x: p.hours, y: p.score, split: p.split }))
    : [];
  let linPoints = defaultLinPoints.map((p) => ({ ...p }));

  const linHoursSlider = document.getElementById("linHoursSlider");
  const linShowResiduals = document.getElementById("linShowResiduals");
  const linManualMode = document.getElementById("linManualMode");
  const linManualControls = document.getElementById("linManualControls");
  const linSlopeSlider = document.getElementById("linSlopeSlider");
  const linInterceptSlider = document.getElementById("linInterceptSlider");

  function fitOLS(pts) {
    const n = pts.length;
    if (n < 2) return { m: 0, c: 50 };
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const p of pts) {
      sx += p.x;
      sy += p.y;
      sxx += p.x * p.x;
      sxy += p.x * p.y;
    }
    const denom = n * sxx - sx * sx;
    const m = denom === 0 ? 0 : (n * sxy - sx * sy) / denom;
    const c = (sy - m * sx) / n;
    return { m, c };
  }

  function drawLinearLab() {
    const col = themeColors();
    const w = linCanvas.width;
    const h = linCanvas.height;
    const pad = { l: 56, r: 24, t: 24, b: 46 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const xMin = 0, xMax = 11.5;
    const yMin = 10, yMax = 105;
    const mapX = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const mapY = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    linCtx.clearRect(0, 0, w, h);
    linCtx.fillStyle = col.surface;
    linCtx.fillRect(0, 0, w, h);

    linCtx.strokeStyle = col.border;
    linCtx.lineWidth = 1;
    linCtx.font = "11px Inter, Segoe UI, sans-serif";
    linCtx.fillStyle = col.muted;

    for (let gx = 0; gx <= 11; gx += 2) {
      const px = mapX(gx);
      linCtx.beginPath();
      linCtx.moveTo(px, pad.t);
      linCtx.lineTo(px, pad.t + ph);
      linCtx.stroke();
      linCtx.textAlign = "center";
      linCtx.fillText(gx.toString(), px, h - 22);
    }
    for (let gy = 20; gy <= 100; gy += 20) {
      const py = mapY(gy);
      linCtx.beginPath();
      linCtx.moveTo(pad.l, py);
      linCtx.lineTo(pad.l + pw, py);
      linCtx.stroke();
      linCtx.textAlign = "right";
      linCtx.fillText(gy.toString(), pad.l - 8, py + 4);
    }

    linCtx.fillStyle = col.ink;
    linCtx.textAlign = "center";
    linCtx.fillText("Hours Studied (x)", pad.l + pw / 2, h - 6);
    linCtx.save();
    linCtx.translate(16, pad.t + ph / 2);
    linCtx.rotate(-Math.PI / 2);
    linCtx.fillText("Exam Score (y)", 0, 0);
    linCtx.restore();

    let m, c;
    if (linManualMode.checked) {
      m = parseFloat(linSlopeSlider.value);
      c = parseFloat(linInterceptSlider.value);
    } else {
      const ols = fitOLS(linPoints);
      m = ols.m;
      c = ols.c;
      linSlopeSlider.value = m.toFixed(2);
      linInterceptSlider.value = c.toFixed(1);
    }

    document.getElementById("linSlopeVal").textContent = m.toFixed(2);
    document.getElementById("linInterceptVal").textContent = c.toFixed(1);

    linCtx.strokeStyle = col.teal;
    linCtx.lineWidth = 3;
    linCtx.beginPath();
    linCtx.moveTo(mapX(0.3), mapY(m * 0.3 + c));
    linCtx.lineTo(mapX(11.0), mapY(m * 11.0 + c));
    linCtx.stroke();

    let absErr = 0, sqErr = 0, ssTot = 0;
    const meanY = linPoints.reduce((acc, p) => acc + p.y, 0) / Math.max(1, linPoints.length);

    for (const p of linPoints) {
      const pred = m * p.x + c;
      const err = p.y - pred;
      absErr += Math.abs(err);
      sqErr += err * err;
      ssTot += (p.y - meanY) * (p.y - meanY);

      if (linShowResiduals.checked) {
        linCtx.save();
        linCtx.strokeStyle = col.crimson;
        linCtx.setLineDash([4, 3]);
        linCtx.lineWidth = 1.4;
        linCtx.beginPath();
        linCtx.moveTo(mapX(p.x), mapY(p.y));
        linCtx.lineTo(mapX(p.x), mapY(pred));
        linCtx.stroke();
        linCtx.restore();
      }

      linCtx.beginPath();
      linCtx.arc(mapX(p.x), mapY(p.y), p.split === "custom" ? 6 : 5, 0, Math.PI * 2);
      linCtx.fillStyle = p.split === "test" ? col.crimson : p.split === "custom" ? col.amber : col.primary;
      linCtx.fill();
      if (p.split !== "train") {
        linCtx.strokeStyle = col.ink;
        linCtx.lineWidth = 1.2;
        linCtx.stroke();
      }
    }

    const qHours = parseFloat(linHoursSlider.value);
    const qPred = Math.min(100, Math.max(0, m * qHours + c));
    document.getElementById("linHoursVal").textContent = `${qHours.toFixed(1)} hrs`;

    linCtx.beginPath();
    linCtx.arc(mapX(qHours), mapY(qPred), 8, 0, Math.PI * 2);
    linCtx.fillStyle = col.amber;
    linCtx.fill();
    linCtx.strokeStyle = col.ink;
    linCtx.lineWidth = 2;
    linCtx.stroke();

    const n = Math.max(1, linPoints.length);
    const mae = absErr / n;
    const rmse = Math.sqrt(sqErr / n);
    const r2 = ssTot === 0 ? 1 : 1 - sqErr / ssTot;

    document.getElementById("linEquation").textContent = `y = ${m.toFixed(2)}x + ${c.toFixed(2)}`;
    document.getElementById("linPredScore").textContent = `${qPred.toFixed(1)} / 100`;
    document.getElementById("linMaeOut").textContent = `${mae.toFixed(2)} marks`;
    document.getElementById("linRmseOut").textContent = `${rmse.toFixed(2)} marks`;
    document.getElementById("linR2Out").textContent = r2.toFixed(3);
  }

  linCanvas.addEventListener("click", (e) => {
    const rect = linCanvas.getBoundingClientRect();
    const scaleX = linCanvas.width / rect.width;
    const scaleY = linCanvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const pad = { l: 56, r: 24, t: 24, b: 46 };
    const pw = linCanvas.width - pad.l - pad.r;
    const ph = linCanvas.height - pad.t - pad.b;
    const x = ((cx - pad.l) / pw) * 11.5;
    const y = 10 + (1 - (cy - pad.t) / ph) * 95;
    if (x >= 0.3 && x <= 11 && y >= 10 && y <= 102) {
      linPoints.push({ x: Number(x.toFixed(2)), y: Number(y.toFixed(1)), split: "custom" });
      drawLinearLab();
    }
  });

  document.getElementById("linResetBtn").addEventListener("click", () => {
    linPoints = (results ? results.linear_regression.points : defaultLinPoints).map((p) => ({
      x: p.hours ?? p.x,
      y: p.score ?? p.y,
      split: p.split,
    }));
    linManualMode.checked = false;
    linManualControls.classList.add("is-hidden");
    drawLinearLab();
  });

  linManualMode.addEventListener("change", () => {
    linManualControls.classList.toggle("is-hidden", !linManualMode.checked);
    drawLinearLab();
  });
  [linHoursSlider, linShowResiduals, linSlopeSlider, linInterceptSlider].forEach((el) =>
    el.addEventListener("input", drawLinearLab)
  );

  // =========================================================================
  // 2. LOGISTIC REGRESSION INTERACTIVE LAB
  // =========================================================================
  const logCanvas = document.getElementById("logisticCanvas");
  const logCtx = logCanvas.getContext("2d");
  const logHoursSlider = document.getElementById("logHoursSlider");
  const logThreshSlider = document.getElementById("logThreshSlider");

  function sigmoid(x) {
    const coef = results ? results.logistic_regression.coef : 1.1705;
    const intercept = results ? results.logistic_regression.intercept : -3.8886;
    const z = coef * x + intercept;
    return 1 / (1 + Math.exp(-z));
  }

  function drawLogisticLab() {
    const col = themeColors();
    const w = logCanvas.width;
    const h = logCanvas.height;
    const pad = { l: 56, r: 24, t: 24, b: 46 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const mapX = (x) => pad.l + (x / 10.0) * pw;
    const mapY = (y) => pad.t + ph - ((y + 0.08) / 1.16) * ph;

    logCtx.clearRect(0, 0, w, h);
    logCtx.fillStyle = col.surface;
    logCtx.fillRect(0, 0, w, h);

    logCtx.strokeStyle = col.border;
    logCtx.lineWidth = 1;
    logCtx.font = "11px Inter, Segoe UI, sans-serif";
    logCtx.fillStyle = col.muted;
    for (let gx = 0; gx <= 10; gx += 2) {
      const px = mapX(gx);
      logCtx.beginPath();
      logCtx.moveTo(px, pad.t);
      logCtx.lineTo(px, pad.t + ph);
      logCtx.stroke();
      logCtx.textAlign = "center";
      logCtx.fillText(gx.toString(), px, h - 22);
    }
    for (let gy = 0; gy <= 1.01; gy += 0.25) {
      const py = mapY(gy);
      logCtx.beginPath();
      logCtx.moveTo(pad.l, py);
      logCtx.lineTo(pad.l + pw, py);
      logCtx.stroke();
      logCtx.textAlign = "right";
      logCtx.fillText(gy.toFixed(2), pad.l - 8, py + 4);
    }

    logCtx.fillStyle = col.ink;
    logCtx.textAlign = "center";
    logCtx.fillText("Hours Studied", pad.l + pw / 2, h - 6);
    logCtx.save();
    logCtx.translate(16, pad.t + ph / 2);
    logCtx.rotate(-Math.PI / 2);
    logCtx.fillText("Probability P(Pass = 1)", 0, 0);
    logCtx.restore();

    const coef = results ? results.logistic_regression.coef : 1.1705;
    const intercept = results ? results.logistic_regression.intercept : -3.8886;
    const logPoints = results ? results.logistic_regression.points : [];
    const thresh = parseFloat(logThreshSlider.value);
    const boundaryHours = (Math.log(thresh / (1 - thresh)) - intercept) / coef;

    logCtx.save();
    logCtx.strokeStyle = col.amber;
    logCtx.setLineDash([6, 4]);
    logCtx.lineWidth = 2;
    logCtx.beginPath();
    logCtx.moveTo(pad.l, mapY(thresh));
    logCtx.lineTo(pad.l + pw, mapY(thresh));
    logCtx.stroke();
    logCtx.restore();

    logCtx.strokeStyle = col.ink;
    logCtx.lineWidth = 3;
    logCtx.beginPath();
    for (let i = 0; i <= 150; i++) {
      const x = (i / 150) * 10;
      const p = sigmoid(x);
      if (i === 0) logCtx.moveTo(mapX(x), mapY(p));
      else logCtx.lineTo(mapX(x), mapY(p));
    }
    logCtx.stroke();

    let tn = 0, fp = 0, fn = 0, tp = 0;
    for (const pt of logPoints) {
      const prob = sigmoid(pt.hours);
      const pred = prob >= thresh ? 1 : 0;
      if (pt.passed === 0 && pred === 0) tn++;
      else if (pt.passed === 0 && pred === 1) fp++;
      else if (pt.passed === 1 && pred === 0) fn++;
      else tp++;

      logCtx.beginPath();
      logCtx.arc(mapX(pt.hours), mapY(pt.passed), 5.5, 0, Math.PI * 2);
      logCtx.fillStyle = pt.passed === 1 ? col.teal : col.crimson;
      logCtx.fill();
    }

    const qH = parseFloat(logHoursSlider.value);
    const qProb = sigmoid(qH);
    const qPass = qProb >= thresh;

    logCtx.beginPath();
    logCtx.arc(mapX(qH), mapY(qProb), 8, 0, Math.PI * 2);
    logCtx.fillStyle = col.amber;
    logCtx.fill();
    logCtx.strokeStyle = col.ink;
    logCtx.lineWidth = 2;
    logCtx.stroke();

    document.getElementById("logHoursVal").textContent = `${qH.toFixed(1)} hrs`;
    document.getElementById("logThreshVal").textContent = thresh.toFixed(2);
    document.getElementById("logProbOut").textContent = `${(qProb * 100).toFixed(1)}%`;
    const verdictEl = document.getElementById("logVerdictOut");
    verdictEl.textContent = qPass ? "PASS (1)" : "FAIL (0)";
    verdictEl.className = "readout-val " + (qPass ? "status-pass" : "status-fail");
    document.getElementById("logBoundaryOut").textContent = `${boundaryHours.toFixed(2)} hrs`;
    const total = Math.max(1, tn + fp + fn + tp);
    document.getElementById("logAccOut").textContent = `${(((tn + tp) / total) * 100).toFixed(1)}%`;

    document.getElementById("cmTN").textContent = tn;
    document.getElementById("cmFP").textContent = fp;
    document.getElementById("cmFN").textContent = fn;
    document.getElementById("cmTP").textContent = tp;
  }

  [logHoursSlider, logThreshSlider].forEach((el) => el.addEventListener("input", drawLogisticLab));

  // =========================================================================
  // 3. K-NEAREST NEIGHBORS INTERACTIVE LAB
  // =========================================================================
  const knnCanvas = document.getElementById("knnCanvas");
  const knnCtx = knnCanvas.getContext("2d");
  const knnKSlider = document.getElementById("knnKSlider");
  const knnWeightSlider = document.getElementById("knnWeightSlider");
  const knnLengthSlider = document.getElementById("knnLengthSlider");
  const knnScaleToggle = document.getElementById("knnScaleToggle");

  function knnDistance(aW, aL, bW, bL, scaled, scales) {
    if (scaled) {
      const dw = (aW - bW) / scales[0];
      const dl = (aL - bL) / scales[1];
      return Math.sqrt(dw * dw + dl * dl);
    }
    const dw = aW - bW;
    const dl = aL - bL;
    return Math.sqrt(dw * dw + dl * dl);
  }

  function drawKnnLab() {
    const col = themeColors();
    const w = knnCanvas.width;
    const h = knnCanvas.height;
    const pad = { l: 56, r: 24, t: 24, b: 46 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const wMin = 92, wMax = 178;
    const lMin = 5, lMax = 22.5;
    const mapX = (wt) => pad.l + ((wt - wMin) / (wMax - wMin)) * pw;
    const mapY = (ln) => pad.t + ph - ((ln - lMin) / (lMax - lMin)) * ph;

    knnCtx.clearRect(0, 0, w, h);
    knnCtx.fillStyle = col.surface;
    knnCtx.fillRect(0, 0, w, h);

    knnCtx.strokeStyle = col.border;
    knnCtx.lineWidth = 1;
    knnCtx.font = "11px Inter, Segoe UI, sans-serif";
    knnCtx.fillStyle = col.muted;
    for (let gx = 100; gx <= 170; gx += 15) {
      const px = mapX(gx);
      knnCtx.beginPath();
      knnCtx.moveTo(px, pad.t);
      knnCtx.lineTo(px, pad.t + ph);
      knnCtx.stroke();
      knnCtx.textAlign = "center";
      knnCtx.fillText(`${gx}g`, px, h - 22);
    }
    for (let gy = 6; gy <= 21; gy += 3) {
      const py = mapY(gy);
      knnCtx.beginPath();
      knnCtx.moveTo(pad.l, py);
      knnCtx.lineTo(pad.l + pw, py);
      knnCtx.stroke();
      knnCtx.textAlign = "right";
      knnCtx.fillText(`${gy}`, pad.l - 8, py + 4);
    }

    knnCtx.fillStyle = col.ink;
    knnCtx.textAlign = "center";
    knnCtx.fillText("Weight (grams)", pad.l + pw / 2, h - 6);
    knnCtx.save();
    knnCtx.translate(16, pad.t + ph / 2);
    knnCtx.rotate(-Math.PI / 2);
    knnCtx.fillText("Length (cm)", 0, 0);
    knnCtx.restore();

    const knnTrainPoints = results ? results.knn.points.filter((p) => p.split === "train") : [];
    const knnScale = results ? results.knn.scaler_scale : [18, 5.2];

    const k = parseInt(knnKSlider.value, 10);
    const qW = parseFloat(knnWeightSlider.value);
    const qL = parseFloat(knnLengthSlider.value);
    const useScaling = knnScaleToggle.checked;

    const ranked = knnTrainPoints
      .map((pt) => ({
        ...pt,
        dist: knnDistance(qW, qL, pt.weight, pt.length, useScaling, knnScale),
      }))
      .sort((a, b) => a.dist - b.dist);

    const neighbors = ranked.slice(0, k);
    let appleVotes = 0, bananaVotes = 0;

    knnCtx.save();
    knnCtx.strokeStyle = col.ink;
    knnCtx.setLineDash([4, 3]);
    knnCtx.lineWidth = 1.6;
    for (const nb of neighbors) {
      if (nb.label === 0) appleVotes++;
      else bananaVotes++;
      knnCtx.beginPath();
      knnCtx.moveTo(mapX(qW), mapY(qL));
      knnCtx.lineTo(mapX(nb.weight), mapY(nb.length));
      knnCtx.stroke();
    }
    knnCtx.restore();

    for (const pt of knnTrainPoints) {
      knnCtx.beginPath();
      knnCtx.arc(mapX(pt.weight), mapY(pt.length), 5.5, 0, Math.PI * 2);
      knnCtx.fillStyle = pt.label === 0 ? col.crimson : col.amber;
      knnCtx.fill();
    }

    knnCtx.beginPath();
    knnCtx.arc(mapX(qW), mapY(qL), 8.5, 0, Math.PI * 2);
    knnCtx.fillStyle = col.teal;
    knnCtx.fill();
    knnCtx.strokeStyle = col.ink;
    knnCtx.lineWidth = 2;
    knnCtx.stroke();

    knnCtx.fillStyle = col.ink;
    knnCtx.textAlign = "left";
    knnCtx.fillText("Red: Apple   Amber: Banana   Teal: Query", pad.l + 8, pad.t + 16);

    document.getElementById("knnKVal").textContent = k.toString();
    document.getElementById("knnWeightVal").textContent = `${qW} g`;
    document.getElementById("knnLengthVal").textContent = `${qL.toFixed(1)} cm`;
    document.getElementById("knnAppleVotes").textContent = `${appleVotes} / ${k}`;
    document.getElementById("knnBananaVotes").textContent = `${bananaVotes} / ${k}`;
    const predEl = document.getElementById("knnPredClass");
    const isApple = appleVotes >= bananaVotes;
    predEl.textContent = isApple ? "Apple" : "Banana";
    predEl.className = "readout-val " + (isApple ? "status-fail" : "status-pass");
    if (results) {
      document.getElementById("knnPyAcc").textContent = `${(results.knn.accuracy * 100).toFixed(1)}%`;
    }
  }

  knnCanvas.addEventListener("click", (e) => {
    const rect = knnCanvas.getBoundingClientRect();
    const scaleX = knnCanvas.width / rect.width;
    const scaleY = knnCanvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const pad = { l: 56, r: 24, t: 24, b: 46 };
    const pw = knnCanvas.width - pad.l - pad.r;
    const ph = knnCanvas.height - pad.t - pad.b;
    const wt = 92 + ((cx - pad.l) / pw) * (178 - 92);
    const ln = 5 + (1 - (cy - pad.t) / ph) * (22.5 - 5);
    if (wt >= 95 && wt <= 175 && ln >= 5.5 && ln <= 22) {
      knnWeightSlider.value = Math.round(wt);
      knnLengthSlider.value = (Math.round(ln * 2) / 2).toFixed(1);
      drawKnnLab();
    }
  });

  [knnKSlider, knnWeightSlider, knnLengthSlider, knnScaleToggle].forEach((el) =>
    el.addEventListener("input", drawKnnLab)
  );

  // =========================================================================
  // 4. DECISION TREE INTERACTIVE PATH TRACER
  // =========================================================================
  const treeSvg = document.getElementById("treeSvg");
  const dtCreditSlider = document.getElementById("dtCreditSlider");
  const dtIncomeSlider = document.getElementById("dtIncomeSlider");
  const dtDebtCheck = document.getElementById("dtDebtCheck");

  function traceDecisionTree() {
    const treeNodes = results ? results.decision_tree.tree_nodes : [];
    if (!treeNodes.length) return;

    const credit = parseInt(dtCreditSlider.value, 10);
    const income = parseInt(dtIncomeSlider.value, 10);
    const debt = dtDebtCheck.checked ? 1 : 0;

    document.getElementById("dtCreditVal").textContent = credit.toString();
    document.getElementById("dtIncomeVal").textContent = `$${income}k`;

    const featureMap = {
      Credit_Score: credit,
      Annual_Income_k: income,
      Existing_Debt: debt,
    };

    const visited = new Set([0]);
    let curr = treeNodes[0];
    while (curr && !curr.is_leaf) {
      const val = featureMap[curr.feature];
      const nextId = val <= curr.threshold ? curr.left : curr.right;
      visited.add(nextId);
      curr = treeNodes[nextId];
    }

    const approved = curr.predicted_class === 1;
    const verdictEl = document.getElementById("dtVerdictOut");
    verdictEl.textContent = approved ? "APPROVED (1)" : "REJECTED (0)";
    verdictEl.className = "readout-val " + (approved ? "status-pass" : "status-fail");
    document.getElementById("dtSamplesOut").textContent = `${curr.samples} samples`;
    document.getElementById("dtGiniOut").textContent = curr.gini.toFixed(3);

    renderTreeSvg(treeNodes, visited);
  }

  function renderTreeSvg(treeNodes, visited) {
    const col = themeColors();
    const pos = {};
    let leafCounter = 0;

    function countLeaves(id) {
      const n = treeNodes[id];
      if (!n || n.is_leaf) return 1;
      return countLeaves(n.left) + countLeaves(n.right);
    }
    const totalLeaves = Math.max(1, countLeaves(0));

    function assign(id, depth) {
      const n = treeNodes[id];
      if (!n) return 0;
      const y = 42 + depth * 94;
      if (n.is_leaf) {
        const x = 58 + (leafCounter / Math.max(1, totalLeaves - 1)) * 584;
        leafCounter++;
        pos[id] = { x, y };
        return x;
      }
      const lx = assign(n.left, depth + 1);
      const rx = assign(n.right, depth + 1);
      const x = (lx + rx) / 2;
      pos[id] = { x, y };
      return x;
    }
    assign(0, 0);

    let html = "";
    for (const n of treeNodes) {
      if (n.is_leaf) continue;
      const p = pos[n.id];
      [
        { cid: n.left, lbl: "True" },
        { cid: n.right, lbl: "False" },
      ].forEach(({ cid, lbl }) => {
        const c = pos[cid];
        const active = visited.has(n.id) && visited.has(cid);
        html += `<line x1="${p.x}" y1="${p.y + 18}" x2="${c.x}" y2="${c.y - 18}" stroke="${active ? col.primary : col.border}" stroke-width="${active ? 2.6 : 1.4}" />`;
        const mx = (p.x + c.x) / 2;
        const my = (p.y + c.y) / 2;
        html += `<text x="${mx}" y="${my - 4}" text-anchor="middle" font-size="9.5" fill="${active ? col.primary : col.muted}" font-family="Inter, sans-serif">${lbl}</text>`;
      });
    }

    for (const n of treeNodes) {
      const p = pos[n.id];
      const active = visited.has(n.id);
      const boxW = n.is_leaf ? 96 : 132;
      const boxH = 42;
      const fill = active
        ? n.is_leaf
          ? n.predicted_class === 1
            ? col.teal
            : col.crimson
          : col.primary
        : col.subtle;
      const textCol = active ? "#ffffff" : col.ink;
      const subCol = active ? "rgba(255,255,255,0.86)" : col.muted;
      const stroke = active ? fill : col.border;

      const title = n.is_leaf
        ? n.predicted_class === 1
          ? "APPROVED"
          : "REJECTED"
        : `${n.feature.replace("_k", "")} <= ${n.threshold}`;
      const sub = `n=${n.samples} | gini=${n.gini.toFixed(2)}`;

      html += `<rect x="${p.x - boxW / 2}" y="${p.y - boxH / 2}" width="${boxW}" height="${boxH}" rx="7" fill="${fill}" stroke="${stroke}" stroke-width="1.5" />`;
      html += `<text x="${p.x}" y="${p.y - 3}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${textCol}" font-family="Inter, sans-serif">${title}</text>`;
      html += `<text x="${p.x}" y="${p.y + 12}" text-anchor="middle" font-size="9" fill="${subCol}" font-family="JetBrains Mono, monospace">${sub}</text>`;
    }

    treeSvg.innerHTML = html;
  }

  [dtCreditSlider, dtIncomeSlider, dtDebtCheck].forEach((el) =>
    el.addEventListener("input", traceDecisionTree)
  );

  // =========================================================================
  // 5. RANDOM FOREST SIMULATOR & FEATURE IMPORTANCES
  // =========================================================================
  const rfAgeSlider = document.getElementById("rfAgeSlider");
  const rfCholSlider = document.getElementById("rfCholSlider");
  const rfBpSlider = document.getElementById("rfBpSlider");
  const rfBmiSlider = document.getElementById("rfBmiSlider");

  function updateRandomForestSim() {
    const age = parseInt(rfAgeSlider.value, 10);
    const chol = parseInt(rfCholSlider.value, 10);
    const bp = parseInt(rfBpSlider.value, 10);
    const bmi = parseFloat(rfBmiSlider.value);

    document.getElementById("rfAgeVal").textContent = `${age} yrs`;
    document.getElementById("rfCholVal").textContent = `${chol} mg/dL`;
    document.getElementById("rfBpVal").textContent = `${bp} mmHg`;
    document.getElementById("rfBmiVal").textContent = bmi.toFixed(1);

    const score = age * 0.3 + chol * 0.25 + bp * 0.35 + bmi * 0.5;
    const probHigh = 1 / (1 + Math.exp(-(score - 135.5) * 0.14));
    const highPct = Math.round(probHigh * 100);
    const lowPct = 100 - highPct;
    const isHigh = highPct >= 50;

    document.getElementById("rfRiskScore").textContent = score.toFixed(1);
    document.getElementById("rfVoteSplit").textContent = `${lowPct}% Low | ${highPct}% High`;
    const diagEl = document.getElementById("rfDiagnosis");
    diagEl.textContent = isHigh ? "HIGH RISK" : "LOW RISK";
    diagEl.className = "readout-val " + (isHigh ? "status-fail" : "status-pass");
  }

  [rfAgeSlider, rfCholSlider, rfBpSlider, rfBmiSlider].forEach((el) =>
    el.addEventListener("input", updateRandomForestSim)
  );

  // =========================================================================
  // 6. SELF-CHECK QUIZ
  // =========================================================================
  const quizQuestions = [
    {
      q: "1. Which metric measures the proportion of target variance explained by a Linear Regression model?",
      options: ["Confusion Matrix", "R-squared (R2)", "Gini Impurity", "StandardScaler"],
      answer: 1,
      explain: "R-squared (R2) ranges up to 1.0 and indicates how much variance in the continuous target is explained by the regression line.",
    },
    {
      q: "2. Why does Logistic Regression pass z = w*x + b through the Sigmoid function?",
      options: [
        "To eliminate outliers in X",
        "To map any real-valued score into a probability strictly between 0 and 1",
        "To compute Euclidean distances between neighbors",
        "To prune deep decision trees",
      ],
      answer: 1,
      explain: "The Sigmoid function squashes (-inf, +inf) into (0, 1), producing calibrated probabilities for binary classification.",
    },
    {
      q: "3. Why is StandardScaler mandatory before training K-Nearest Neighbors?",
      options: [
        "Without scaling, features with larger numeric ranges dominate Euclidean distance",
        "KNN requires categorical targets to be normalized",
        "StandardScaler prevents Decision Trees from overfitting",
        "It speeds up tree depth pruning",
      ],
      answer: 0,
      explain: "Distance-based algorithms weigh every unit change equally, so large-scale features overpower small-scale ones unless standardized.",
    },
    {
      q: "4. What is the primary purpose of setting max_depth=3 on a DecisionTreeClassifier?",
      options: [
        "To force the tree to use Euclidean distance",
        "To prevent overfitting by stopping the tree from memorizing noise",
        "To convert classification into regression",
        "To scale input features automatically",
      ],
      answer: 1,
      explain: "Capping max_depth acts as pre-pruning regularization so the tree generalizes to unseen data instead of memorizing training rows.",
    },
    {
      q: "5. How does a Random Forest improve accuracy and stability over a single Decision Tree?",
      options: [
        "By training on a single feature only",
        "By combining bootstrap row sampling and random feature subsets across many voting trees",
        "By fitting a single straight line through all leaves",
        "By removing the test split",
      ],
      answer: 1,
      explain: "Bagging and random feature selection decorrelate individual trees; averaging their votes reduces variance and overfitting.",
    },
  ];

  const quizContainer = document.getElementById("quizContainer");
  const quizScoreBadge = document.getElementById("quizScoreBadge");
  const quizAnswers = new Array(quizQuestions.length).fill(null);

  quizQuestions.forEach((item, qi) => {
    const card = document.createElement("div");
    card.className = "quiz-item";
    card.innerHTML = `<div class="quiz-q">${item.q}</div><div class="quiz-options"></div><div class="quiz-feedback"></div>`;
    const optWrap = card.querySelector(".quiz-options");
    const feedback = card.querySelector(".quiz-feedback");

    item.options.forEach((optText, oi) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiz-opt";
      btn.textContent = optText;
      btn.addEventListener("click", () => {
        quizAnswers[qi] = oi === item.answer;
        optWrap.querySelectorAll(".quiz-opt").forEach((b, idx) => {
          b.classList.remove("correct", "wrong");
          if (idx === item.answer) b.classList.add("correct");
          else if (idx === oi) b.classList.add("wrong");
        });
        feedback.textContent = (oi === item.answer ? "Correct: " : "Not quite: ") + item.explain;
        const score = quizAnswers.filter(Boolean).length;
        quizScoreBadge.textContent = `Score: ${score} / ${quizQuestions.length}`;
      });
      optWrap.appendChild(btn);
    });

    quizContainer.appendChild(card);
  });

  function redrawAllCanvases() {
    drawLinearLab();
    drawLogisticLab();
    drawKnnLab();
    traceDecisionTree();
    updateRandomForestSim();
  }

  applyResults(results);
  redrawAllCanvases();
  detectLocalhost();
})();
