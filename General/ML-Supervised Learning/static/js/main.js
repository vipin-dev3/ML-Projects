/**
 * Supervised Learning Studio - Client Controller
 * Manages Unified Module Dashboard, API requests, Chart.js plots, theme state, and sandboxes.
 */

document.addEventListener("DOMContentLoaded", () => {
    const charts = {
        regression: null,
        roc: null,
        pr: null,
        thresholdSweep: null,
        bvRmse: null,
        bvCurves: null,
        pdp: null,
    };

    const state = {
        regressionData: null,
        alphaSweepData: null,
        regChartMode: "actual",
        classificationData: null,
        housePredData: null,
        loanPredData: null,
        splitData: null,
        leakageData: null,
        bvData: null,
        vifData: null,
        pdpData: null,
        datasetSummary: null,
    };

    const TAB_META = {
        "tab-dashboard": { eyebrow: "WORKSPACE / OVERVIEW", title: "Module Control Dashboard" },
        "tab-regression": { eyebrow: "MODELING / MOD 01", title: "Regression Lab" },
        "tab-classification": { eyebrow: "MODELING / MOD 02", title: "Classification Lab" },
        "tab-sandbox": { eyebrow: "INFERENCE / MOD 03", title: "What-If Prediction Sandbox" },
        "tab-split": { eyebrow: "VALIDATION / MOD 04", title: "Split & Data Leakage Lab" },
        "tab-interpret": { eyebrow: "DIAGNOSTICS / MOD 05", title: "Interpretation & VIF Auditor" },
        "tab-datasets": { eyebrow: "DATA / MOD 06", title: "Dataset Explorer" },
    };

    // -----------------------------------------------------------------
    // Utilities: API Client, Toast Notifications, Debounce & Theme
    // -----------------------------------------------------------------
    const toastBanner = document.getElementById("toast-banner");
    let toastTimer = null;

    function showToast(message) {
        toastBanner.textContent = message;
        toastBanner.hidden = false;
        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(() => {
            toastBanner.hidden = true;
        }, 5000);
    }

    async function apiRequest(url, options = {}) {
        const res = await fetch(url, {
            headers: { "Content-Type": "application/json" },
            ...options,
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) {
            const detail = body.detail || `Request failed (${res.status})`;
            throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
        }
        return body;
    }

    function debounce(fn, delayMs = 100) {
        let timer = null;
        return (...args) => {
            if (timer) clearTimeout(timer);
            timer = setTimeout(() => fn(...args), delayMs);
        };
    }

    function getChartPalette() {
        const isDark = document.documentElement.getAttribute("data-theme") === "dark";
        return {
            grid: isDark ? "rgba(255, 255, 255, 0.08)" : "rgba(15, 23, 42, 0.08)",
            tick: isDark ? "#94a3b8" : "#475569",
            legend: isDark ? "#cbd5e1" : "#334155",
            primary: isDark ? "#3b82f6" : "#2563eb",
            primaryFill: isDark ? "rgba(59, 130, 246, 0.16)" : "rgba(37, 99, 235, 0.12)",
            danger: isDark ? "#f87171" : "#dc2626",
            dangerFill: isDark ? "rgba(248, 113, 113, 0.15)" : "rgba(220, 38, 38, 0.10)",
            success: isDark ? "#34d399" : "#059669",
            warning: isDark ? "#fbbf24" : "#d97706",
            purple: isDark ? "#a78bfa" : "#7c3aed",
            muted: isDark ? "#64748b" : "#94a3b8",
        };
    }

    const themeToggleBtn = document.getElementById("btn-theme-toggle");
    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("sls_theme", theme);
        themeToggleBtn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
        redrawAllCharts();
    }

    const savedTheme = localStorage.getItem("sls_theme") || "light";
    applyTheme(savedTheme);

    themeToggleBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme");
        applyTheme(current === "dark" ? "light" : "dark");
    });

    function redrawAllCharts() {
        if (state.regressionData || state.alphaSweepData) renderRegressionChart();
        if (state.classificationData) {
            renderROCCurve(state.classificationData.roc_curve, state.classificationData.metrics.roc_auc);
            renderPRCurve(state.classificationData.pr_curve);
            renderThresholdSweepChart(state.classificationData.threshold_sweep, state.classificationData.threshold);
        }
        if (state.bvData) {
            renderBiasVarianceChart(state.bvData);
            renderBVCurvesChart(state.bvData);
        }
        if (state.pdpData) renderPDPChart(state.pdpData);
    }

    // -----------------------------------------------------------------
    // Navigation & Active Module Switching
    // -----------------------------------------------------------------
    const navButtons = document.querySelectorAll(".nav-item[data-tab]");
    const tabPanes = document.querySelectorAll(".tab-pane");

    function activateTab(tabId) {
        navButtons.forEach((b) => b.classList.toggle("active", b.getAttribute("data-tab") === tabId));
        tabPanes.forEach((p) => p.classList.toggle("active", p.id === tabId));
        const meta = TAB_META[tabId];
        if (meta) {
            document.getElementById("active-module-eyebrow").textContent = meta.eyebrow;
            document.getElementById("active-module-title").textContent = meta.title;
        }
    }

    navButtons.forEach((btn) => {
        btn.addEventListener("click", () => activateTab(btn.getAttribute("data-tab")));
    });

    document.querySelectorAll(".jump-tab").forEach((btn) => {
        btn.addEventListener("click", () => activateTab(btn.getAttribute("data-target")));
    });

    // Health Check
    async function checkServerHealth() {
        const dot = document.getElementById("server-status-dot");
        const label = document.getElementById("server-status-text");
        try {
            const health = await apiRequest("/healthz");
            dot.classList.remove("offline");
            dot.classList.add("online");
            label.textContent = `Engine Ready (v${health.version})`;
        } catch (err) {
            dot.classList.remove("online");
            dot.classList.add("offline");
            label.textContent = "Engine Unreachable";
        }
    }

    // Export JSON Report
    document.getElementById("btn-export-report").addEventListener("click", () => {
        const report = {
            exported_at: new Date().toISOString(),
            regression: state.regressionData,
            regularization_sweep: state.alphaSweepData,
            classification: state.classificationData,
            split_comparison: state.splitData,
            leakage_audit: state.leakageData,
            bias_variance: state.bvData,
            vif_and_correlations: state.vifData,
        };
        const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "supervised-learning-report.json";
        a.click();
        URL.revokeObjectURL(url);
    });

    // -----------------------------------------------------------------
    // [0] UNIFIED MODULE DASHBOARD SYNC
    // -----------------------------------------------------------------
    function updateDashboardOverview() {
        const reg = state.regressionData;
        const clf = state.classificationData;
        const spl = state.splitData;
        const lkg = state.leakageData;
        const bv = state.bvData;
        const vif = state.vifData;
        const pdp = state.pdpData;
        const ds = state.datasetSummary;
        const hp = state.housePredData;
        const lp = state.loanPredData;

        // Top KPI Tiles
        if (reg) {
            document.getElementById("dash-kpi-reg-r2").textContent = reg.metrics.r2_score.toFixed(4);
            document.getElementById("dash-kpi-reg-sub").textContent = `${reg.algorithm} | RMSE: $${reg.metrics.rmse.toFixed(2)}k`;
            document.getElementById("dash-mod-reg-algo").textContent = reg.algorithm;
            document.getElementById("dash-mod-reg-rmse").textContent = `$${reg.metrics.rmse.toFixed(2)}k`;
            document.getElementById("dash-mod-reg-cv").textContent = reg.metrics.cv_r2_mean.toFixed(3);
            document.getElementById("dash-mod-reg-status").textContent = "TRAINED";
        }

        if (clf) {
            document.getElementById("dash-kpi-clf-auc").textContent = clf.metrics.roc_auc.toFixed(4);
            document.getElementById("dash-kpi-clf-sub").textContent =
                `F1: ${clf.metrics.f1_score.toFixed(3)} | tau: ${Number(clf.threshold).toFixed(2)}`;
            document.getElementById("dash-mod-clf-acc").textContent = `${(clf.metrics.accuracy * 100).toFixed(1)}%`;
            document.getElementById("dash-mod-clf-auc").textContent = clf.metrics.roc_auc.toFixed(4);
            document.getElementById("dash-mod-clf-tau").textContent = Number(clf.threshold).toFixed(2);
            document.getElementById("dash-mod-clf-status").textContent = "TRAINED";
        }

        if (bv) {
            document.getElementById("dash-kpi-bv-deg").textContent = `d = ${bv.optimal_degree}`;
            document.getElementById("dash-mod-val-deg").textContent = `d = ${bv.optimal_degree}`;
        }
        if (spl) {
            document.getElementById("dash-kpi-bv-sub").textContent =
                `Stratified Shift: ${spl.stratified_split.distribution_shift_percent}%`;
            document.getElementById("dash-mod-val-shift").textContent =
                `${spl.stratified_split.distribution_shift_percent}%`;
        }
        if (lkg) {
            document.getElementById("dash-mod-val-clean").textContent = `$${lkg.proper_pipeline.test_rmse.toFixed(2)}k`;
        }

        if (vif && vif.vif_table && vif.vif_table.length) {
            const topVif = vif.vif_table[0];
            document.getElementById("dash-kpi-vif-max").textContent = `VIF ${topVif.vif.toFixed(2)}`;
            document.getElementById("dash-mod-int-dom").textContent = vif.domain.toUpperCase();
            document.getElementById("dash-mod-int-vif").textContent = topVif.vif.toFixed(2);
            const statusEl = document.getElementById("dash-mod-int-status");
            statusEl.textContent = topVif.vif < 5 ? "HEALTHY" : (topVif.vif < 10 ? "MODERATE" : "COLLINEAR");
            statusEl.className = "badge-pill " + (topVif.vif < 10 ? "badge-pos" : "badge-neg");
        }
        if (pdp) {
            document.getElementById("dash-mod-int-pdp").textContent = pdp.feature_name;
        }

        if (ds) {
            const total = ds.housing.records + ds.loan.records;
            document.getElementById("dash-kpi-data-sub").textContent = `${total.toLocaleString()} records across 2 datasets`;
            document.getElementById("dash-mod-ds-h").textContent = `${ds.housing.records} rows`;
            document.getElementById("dash-mod-ds-l").textContent = `${ds.loan.records} rows`;
            document.getElementById("dash-mod-ds-rate").textContent = `${(ds.loan.target.positive_rate * 100).toFixed(1)}%`;
        }

        if (hp) {
            document.getElementById("dash-mod-sb-house").textContent = `$${Math.round(hp.predicted_price_dollars).toLocaleString()}`;
        }
        if (lp) {
            document.getElementById("dash-mod-sb-prob").textContent = `${(lp.predicted_probability * 100).toFixed(1)}%`;
            document.getElementById("dash-mod-sb-tier").textContent = lp.risk_tier.replace("_RISK", "");
        }

        // Registry Table
        const regRows = [
            {
                name: "01. Regression Lab",
                cls: "RegressionEngine",
                endpoint: "POST /api/regression/train",
                state: reg ? `${reg.algorithm} (alpha=${reg.alpha})` : "Pending",
                metric: reg ? `R2=${reg.metrics.r2_score.toFixed(4)}, RMSE=$${reg.metrics.rmse.toFixed(2)}k` : "--",
                tab: "tab-regression",
            },
            {
                name: "02. Classification Lab",
                cls: "ClassificationEngine",
                endpoint: "POST /api/classification/train",
                state: clf ? `${(clf.model_info && clf.model_info.penalty) || "L2"} (tau=${Number(clf.threshold).toFixed(2)})` : "Pending",
                metric: clf ? `AUC=${clf.metrics.roc_auc.toFixed(4)}, F1=${clf.metrics.f1_score.toFixed(3)}` : "--",
                tab: "tab-classification",
            },
            {
                name: "03. What-If Sandbox",
                cls: "Regression + Classification",
                endpoint: "POST /api/*/predict",
                state: hp && lp ? "Live Inference Active" : "Pending",
                metric: hp && lp ? `$${Math.round(hp.predicted_price_dollars).toLocaleString()} | ${(lp.predicted_probability * 100).toFixed(1)}% risk` : "--",
                tab: "tab-sandbox",
            },
            {
                name: "04. Split & Leakage",
                cls: "SplitValidationEngine",
                endpoint: "POST /api/split/*",
                state: lkg ? `${lkg.estimator_used}` : "Pending",
                metric: bv ? `Optimal Poly d=${bv.optimal_degree}` : "--",
                tab: "tab-split",
            },
            {
                name: "05. Interpretation & VIF",
                cls: "InterpretationEngine",
                endpoint: "POST /api/interpret/*",
                state: vif ? `Domain: ${vif.domain}` : "Pending",
                metric: vif && vif.vif_table.length ? `Peak VIF=${vif.vif_table[0].vif.toFixed(2)}` : "--",
                tab: "tab-interpret",
            },
            {
                name: "06. Dataset Explorer",
                cls: "datasets.summarize_dataset",
                endpoint: "GET /api/datasets/summary",
                state: ds ? "2 Datasets Loaded" : "Pending",
                metric: ds ? `${ds.housing.records + ds.loan.records} rows indexed` : "--",
                tab: "tab-datasets",
            },
        ];

        const regTbody = document.querySelector("#dash-registry-table tbody");
        regTbody.innerHTML = regRows.map((r) => `
            <tr>
                <td><strong>${r.name}</strong></td>
                <td class="mono">${r.cls}</td>
                <td class="mono">${r.endpoint}</td>
                <td><span class="badge-pill badge-neutral">${r.state}</span></td>
                <td class="mono">${r.metric}</td>
                <td><button type="button" class="btn btn-outline btn-xs reg-jump-btn" data-target="${r.tab}">Inspect</button></td>
            </tr>
        `).join("");

        regTbody.querySelectorAll(".reg-jump-btn").forEach((b) => {
            b.addEventListener("click", () => activateTab(b.getAttribute("data-target")));
        });

        document.getElementById("dash-last-updated").textContent =
            `Synced ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
    }

    document.getElementById("dash-btn-retrain-reg").addEventListener("click", trainRegression);
    document.getElementById("dash-btn-retrain-clf").addEventListener("click", trainClassification);

    const btnRunAll = document.getElementById("btn-run-all-modules");
    btnRunAll.addEventListener("click", async () => {
        btnRunAll.disabled = true;
        btnRunAll.textContent = "Running...";
        try {
            await bootStudio();
        } finally {
            btnRunAll.disabled = false;
            btnRunAll.textContent = "Run All Modules";
        }
    });

    // -----------------------------------------------------------------
    // [1] REGRESSION LAB
    // -----------------------------------------------------------------
    const regAlgoSelect = document.getElementById("reg-algo");
    const regAlphaGroup = document.getElementById("reg-alpha-group");
    const btnTrainReg = document.getElementById("btn-train-regression");
    const btnSweepAlpha = document.getElementById("btn-sweep-alpha");

    regAlgoSelect.addEventListener("change", () => {
        regAlphaGroup.style.display = regAlgoSelect.value === "linear" ? "none" : "block";
    });

    document.querySelectorAll("[data-reg-chart]").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll("[data-reg-chart]").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            state.regChartMode = btn.getAttribute("data-reg-chart");
            if (state.regChartMode === "alpha" && !state.alphaSweepData) {
                runAlphaSweep();
            } else {
                renderRegressionChart();
            }
        });
    });

    async function trainRegression() {
        btnTrainReg.disabled = true;
        btnTrainReg.textContent = "Training...";
        try {
            const payload = {
                algorithm: regAlgoSelect.value,
                alpha: parseFloat(document.getElementById("reg-alpha").value || "1.0"),
                test_size: parseFloat(document.getElementById("reg-test-size").value),
            };
            const data = await apiRequest("/api/regression/train", {
                method: "POST",
                body: JSON.stringify(payload),
            });
            state.regressionData = data;

            const m = data.metrics;
            document.getElementById("reg-sample-meta").textContent =
                `${data.algorithm} | ${data.train_samples} train / ${data.test_samples} test`;
            document.getElementById("reg-r2").textContent = m.r2_score.toFixed(4);
            document.getElementById("reg-r2-sub").textContent = `Train R2: ${m.train_r2_score.toFixed(4)}`;
            document.getElementById("reg-adj-r2").textContent = m.adjusted_r2.toFixed(4);
            document.getElementById("reg-rmse").textContent = `$${m.rmse.toFixed(2)}k`;
            document.getElementById("reg-rmse-sub").textContent = `Train RMSE: $${m.train_rmse.toFixed(2)}k`;
            document.getElementById("reg-mae").textContent = `$${m.mae.toFixed(2)}k`;
            document.getElementById("reg-cv").textContent = `${m.cv_r2_mean.toFixed(3)} (+/-${m.cv_r2_std.toFixed(3)})`;
            document.getElementById("reg-dw").textContent = data.residuals_diagnostics.durbin_watson.toFixed(2);
            document.getElementById("reg-intercept-badge").innerHTML =
                `Intercept &beta;<sub>0</sub>: $${data.intercept.toFixed(2)}k`;
            document.getElementById("sandbox-reg-algo-tag").textContent = data.algorithm;

            const tbody = document.querySelector("#reg-coef-table tbody");
            tbody.innerHTML = "";
            data.coefficients.forEach((c) => {
                const tr = document.createElement("tr");
                let badgeClass = "badge-neutral";
                let badgeLabel = "Zeroed";
                if (Math.abs(c.raw_coefficient) >= 1e-6) {
                    badgeClass = c.raw_coefficient > 0 ? "badge-pos" : "badge-neg";
                    badgeLabel = c.raw_coefficient > 0 ? "Positive" : "Negative";
                }
                tr.innerHTML = `
                    <td><strong>${c.feature}</strong></td>
                    <td class="mono">${c.raw_coefficient > 0 ? "+" : ""}${c.raw_coefficient.toFixed(3)}</td>
                    <td class="mono" style="font-weight:700;">${c.standardized_beta > 0 ? "+" : ""}${c.standardized_beta.toFixed(3)}</td>
                    <td><span class="badge-pill ${badgeClass}">${badgeLabel}</span></td>
                    <td style="color: var(--text-secondary);">${c.interpretation}</td>
                `;
                tbody.appendChild(tr);
            });

            renderRegressionChart();
            await triggerHousePrediction();
            updateDashboardOverview();
        } catch (err) {
            showToast(`Regression error: ${err.message}`);
        } finally {
            btnTrainReg.disabled = false;
            btnTrainReg.textContent = "Train Regression Model";
        }
    }

    async function runAlphaSweep() {
        btnSweepAlpha.disabled = true;
        btnSweepAlpha.textContent = "Sweeping...";
        try {
            const selectedAlgo = regAlgoSelect.value === "lasso" ? "lasso" : "ridge";
            const data = await apiRequest("/api/regression/alpha-sweep", {
                method: "POST",
                body: JSON.stringify({
                    algorithm: selectedAlgo,
                    test_size: parseFloat(document.getElementById("reg-test-size").value),
                }),
            });
            state.alphaSweepData = data;
            state.regChartMode = "alpha";
            document.querySelectorAll("[data-reg-chart]").forEach((b) => {
                b.classList.toggle("active", b.getAttribute("data-reg-chart") === "alpha");
            });
            renderRegressionChart();
        } catch (err) {
            showToast(`Alpha sweep error: ${err.message}`);
        } finally {
            btnSweepAlpha.disabled = false;
            btnSweepAlpha.textContent = "Run Alpha Sweep";
        }
    }

    function renderRegressionChart() {
        const ctx = document.getElementById("chart-regression-main").getContext("2d");
        const pal = getChartPalette();
        const subtitle = document.getElementById("reg-chart-subtitle");
        const alphaSummary = document.getElementById("reg-alpha-summary");

        if (charts.regression) charts.regression.destroy();

        if (state.regChartMode === "alpha" && state.alphaSweepData) {
            const d = state.alphaSweepData;
            subtitle.textContent = `${d.algorithm} regularization sweep across alpha = 0.01 to 100`;
            alphaSummary.hidden = false;
            document.getElementById("reg-alpha-summary-text").textContent =
                `Optimal ${d.algorithm} alpha = ${d.optimal_alpha} achieves lowest Test RMSE ($${d.optimal_test_rmse.toFixed(2)}k). ` +
                `Active non-zero predictors at optimal alpha: ${d.nonzero_counts[d.alphas.indexOf(d.optimal_alpha)]} of ${Object.keys(d.coefficient_paths).length}.`;

            charts.regression = new Chart(ctx, {
                type: "line",
                data: {
                    labels: d.alphas.map((a) => String(a)),
                    datasets: [
                        {
                            label: "Train RMSE ($k)",
                            data: d.train_rmse,
                            borderColor: pal.primary,
                            backgroundColor: pal.primaryFill,
                            borderWidth: 2,
                            tension: 0.15,
                        },
                        {
                            label: "Test RMSE ($k)",
                            data: d.test_rmse,
                            borderColor: pal.danger,
                            backgroundColor: pal.dangerFill,
                            borderWidth: 2.5,
                            tension: 0.15,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: pal.legend } } },
                    scales: {
                        x: {
                            title: { display: true, text: "Penalty Alpha (log scale grid)", color: pal.tick },
                            grid: { color: pal.grid },
                            ticks: { color: pal.tick },
                        },
                        y: {
                            title: { display: true, text: "RMSE ($ thousands)", color: pal.tick },
                            grid: { color: pal.grid },
                            ticks: { color: pal.tick },
                        },
                    },
                },
            });
            return;
        }

        alphaSummary.hidden = true;
        if (!state.regressionData) return;
        const points = state.regressionData.residual_sample || [];

        if (state.regChartMode === "residual") {
            subtitle.textContent = "Residual error (Actual - Predicted) vs. Predicted Price to inspect homoscedasticity";
            const preds = points.map((p) => p.predicted);
            const minX = Math.min(...preds);
            const maxX = Math.max(...preds);

            charts.regression = new Chart(ctx, {
                type: "scatter",
                data: {
                    datasets: [
                        {
                            label: "Test Residuals",
                            data: points.map((p) => ({ x: p.predicted, y: p.residual })),
                            backgroundColor: pal.primary,
                            pointRadius: 4.5,
                        },
                        {
                            label: "Zero Residual Line (y = 0)",
                            data: [{ x: minX, y: 0 }, { x: maxX, y: 0 }],
                            type: "line",
                            borderColor: pal.danger,
                            borderDash: [5, 5],
                            borderWidth: 2,
                            pointRadius: 0,
                            fill: false,
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { color: pal.legend } } },
                    scales: {
                        x: {
                            title: { display: true, text: "Predicted Price ($k)", color: pal.tick },
                            grid: { color: pal.grid },
                            ticks: { color: pal.tick },
                        },
                        y: {
                            title: { display: true, text: "Residual ($k)", color: pal.tick },
                            grid: { color: pal.grid },
                            ticks: { color: pal.tick },
                        },
                    },
                },
            });
            return;
        }

        subtitle.textContent = "Actual vs. predicted test prices against ideal 45-degree reference line";
        const actuals = points.map((p) => p.actual);
        const predicteds = points.map((p) => p.predicted);
        const minVal = Math.min(...actuals, ...predicteds) * 0.94;
        const maxVal = Math.max(...actuals, ...predicteds) * 1.04;

        charts.regression = new Chart(ctx, {
            type: "scatter",
            data: {
                datasets: [
                    {
                        label: "Test Predictions",
                        data: points.map((p) => ({ x: p.actual, y: p.predicted })),
                        backgroundColor: pal.primary,
                        pointRadius: 4.5,
                    },
                    {
                        label: "Ideal Fit (y = x)",
                        data: [{ x: minVal, y: minVal }, { x: maxVal, y: maxVal }],
                        type: "line",
                        borderColor: pal.danger,
                        borderDash: [5, 5],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        title: { display: true, text: "Actual Price ($k)", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        title: { display: true, text: "Predicted Price ($k)", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    btnTrainReg.addEventListener("click", trainRegression);
    btnSweepAlpha.addEventListener("click", runAlphaSweep);

    // -----------------------------------------------------------------
    // [2] CLASSIFICATION LAB
    // -----------------------------------------------------------------
    const btnTrainClf = document.getElementById("btn-train-clf");
    const thresholdSlider = document.getElementById("clf-threshold-slider");
    const thresholdBadge = document.getElementById("threshold-val-badge");

    async function trainClassification() {
        btnTrainClf.disabled = true;
        btnTrainClf.textContent = "Training...";
        try {
            const payload = {
                penalty: document.getElementById("clf-penalty").value,
                c_param: parseFloat(document.getElementById("clf-c").value || "1.0"),
                threshold: parseFloat(thresholdSlider.value),
                test_size: parseFloat(document.getElementById("clf-test-size").value),
                stratify: document.getElementById("clf-stratify").value === "true",
            };
            const data = await apiRequest("/api/classification/train", {
                method: "POST",
                body: JSON.stringify(payload),
            });
            state.classificationData = data;
            updateClassificationUI(data);
            await triggerLoanPrediction();
            updateDashboardOverview();
        } catch (err) {
            showToast(`Classification error: ${err.message}`);
        } finally {
            btnTrainClf.disabled = false;
            btnTrainClf.textContent = "Train Logistic Model";
        }
    }

    const debouncedThresholdUpdate = debounce(async (tau) => {
        try {
            const data = await apiRequest("/api/classification/threshold", {
                method: "POST",
                body: JSON.stringify({ threshold: parseFloat(tau) }),
            });
            state.classificationData = data;
            updateClassificationUI(data);
            await triggerLoanPrediction();
            updateDashboardOverview();
        } catch (err) {
            showToast(`Threshold update error: ${err.message}`);
        }
    }, 90);

    thresholdSlider.addEventListener("input", (e) => {
        thresholdBadge.textContent = Number(e.target.value).toFixed(2);
        debouncedThresholdUpdate(e.target.value);
    });

    function updateClassificationUI(data) {
        const m = data.metrics;
        const cm = data.confusion_matrix;
        const info = data.model_info || {};

        document.getElementById("clf-sample-meta").textContent =
            `${info.penalty || "L2"} | C=${info.c_param || 1.0} | ${info.train_samples || "--"} train / ${cm.total} test`;

        document.getElementById("clf-acc").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
        document.getElementById("clf-prec").textContent = `${(m.precision * 100).toFixed(1)}%`;
        document.getElementById("clf-rec").textContent = `${(m.recall_sensitivity * 100).toFixed(1)}%`;
        document.getElementById("clf-spec").textContent = `${(m.specificity * 100).toFixed(1)}%`;
        document.getElementById("clf-f1").textContent = m.f1_score.toFixed(3);
        document.getElementById("clf-roc-auc").textContent = m.roc_auc.toFixed(4);
        document.getElementById("clf-cv-auc-sub").textContent = `5-Fold CV: ${(m.cv_roc_auc_mean || m.roc_auc).toFixed(3)}`;

        document.getElementById("cm-tn").textContent = cm.tn;
        document.getElementById("cm-fp").textContent = cm.fp;
        document.getElementById("cm-fn").textContent = cm.fn;
        document.getElementById("cm-tp").textContent = cm.tp;

        const tbody = document.querySelector("#clf-or-table tbody");
        tbody.innerHTML = "";
        data.odds_ratios.forEach((o) => {
            const tr = document.createElement("tr");
            const color = Math.abs(o.coefficient_beta) < 1e-6
                ? "var(--text-muted)"
                : (o.odds_ratio > 1.0 ? "var(--danger)" : "var(--success)");
            tr.innerHTML = `
                <td><strong>${o.feature}</strong></td>
                <td class="mono">${o.coefficient_beta > 0 ? "+" : ""}${o.coefficient_beta.toFixed(3)}</td>
                <td class="mono" style="font-weight:700; color:${color};">${o.odds_ratio.toFixed(3)}</td>
                <td class="mono">${o.pct_change_in_odds > 0 ? "+" : ""}${o.pct_change_in_odds.toFixed(1)}%</td>
                <td style="color: var(--text-secondary);">${o.interpretation}</td>
            `;
            tbody.appendChild(tr);
        });

        renderROCCurve(data.roc_curve, m.roc_auc);
        renderPRCurve(data.pr_curve);
        renderThresholdSweepChart(data.threshold_sweep, data.threshold);
    }

    function renderROCCurve(points, auc) {
        const ctx = document.getElementById("chart-roc").getContext("2d");
        const pal = getChartPalette();
        if (charts.roc) charts.roc.destroy();

        charts.roc = new Chart(ctx, {
            type: "line",
            data: {
                datasets: [
                    {
                        label: `ROC Curve (AUC = ${auc.toFixed(4)})`,
                        data: points.map((p) => ({ x: p.fpr, y: p.tpr })),
                        borderColor: pal.primary,
                        backgroundColor: pal.primaryFill,
                        borderWidth: 2.2,
                        pointRadius: 0,
                        fill: true,
                        tension: 0.1,
                    },
                    {
                        label: "Random Baseline (AUC = 0.50)",
                        data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                        borderColor: pal.muted,
                        borderDash: [5, 5],
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        type: "linear", min: 0, max: 1,
                        title: { display: true, text: "False Positive Rate", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        type: "linear", min: 0, max: 1.02,
                        title: { display: true, text: "True Positive Rate", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    function renderPRCurve(points) {
        const ctx = document.getElementById("chart-pr").getContext("2d");
        const pal = getChartPalette();
        if (charts.pr) charts.pr.destroy();

        charts.pr = new Chart(ctx, {
            type: "line",
            data: {
                datasets: [
                    {
                        label: "Precision-Recall Curve",
                        data: points.map((p) => ({ x: p.recall, y: p.precision })),
                        borderColor: pal.purple,
                        backgroundColor: "rgba(124, 58, 237, 0.12)",
                        borderWidth: 2.2,
                        pointRadius: 0,
                        fill: true,
                        tension: 0.1,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        type: "linear", min: 0, max: 1,
                        title: { display: true, text: "Recall", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        type: "linear", min: 0, max: 1.02,
                        title: { display: true, text: "Precision", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    function renderThresholdSweepChart(sweep, activeTau) {
        if (!sweep || !sweep.length) return;
        const ctx = document.getElementById("chart-threshold-sweep").getContext("2d");
        const pal = getChartPalette();
        if (charts.thresholdSweep) charts.thresholdSweep.destroy();

        charts.thresholdSweep = new Chart(ctx, {
            type: "line",
            data: {
                datasets: [
                    {
                        label: "Precision",
                        data: sweep.map((s) => ({ x: s.threshold, y: s.precision })),
                        borderColor: pal.primary,
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.15,
                    },
                    {
                        label: "Recall",
                        data: sweep.map((s) => ({ x: s.threshold, y: s.recall })),
                        borderColor: pal.success,
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.15,
                    },
                    {
                        label: "F1-Score",
                        data: sweep.map((s) => ({ x: s.threshold, y: s.f1_score })),
                        borderColor: pal.warning,
                        borderWidth: 2.2,
                        pointRadius: 0,
                        tension: 0.15,
                    },
                    {
                        label: `Active tau (${Number(activeTau).toFixed(2)})`,
                        data: [{ x: activeTau, y: 0 }, { x: activeTau, y: 1 }],
                        borderColor: pal.danger,
                        borderDash: [4, 4],
                        borderWidth: 2,
                        pointRadius: 0,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        type: "linear", min: 0.05, max: 0.95,
                        title: { display: true, text: "Decision Threshold (tau)", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        type: "linear", min: 0, max: 1.02,
                        title: { display: true, text: "Score", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    btnTrainClf.addEventListener("click", trainClassification);

    // -----------------------------------------------------------------
    // [3] SPLIT & LEAKAGE LAB
    // -----------------------------------------------------------------
    const btnRunSplit = document.getElementById("btn-run-split");
    const btnRunLeakage = document.getElementById("btn-run-leakage");
    const btnRunBV = document.getElementById("btn-run-bv");

    async function runSplitComparison() {
        try {
            const testRatio = parseFloat(document.getElementById("split-test-ratio").value);
            const d = await apiRequest("/api/split/compare", {
                method: "POST",
                body: JSON.stringify({ test_size: testRatio }),
            });
            state.splitData = d;

            document.getElementById("split-comparison-results").innerHTML = `
                <div class="info-box">
                    <div style="display:flex; justify-content:space-between; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
                        <span><strong>Population Default Rate:</strong> <span class="mono">${(d.overall_positive_rate * 100).toFixed(1)}%</span></span>
                        <span class="mono" style="color:var(--text-muted);">${d.total_samples} total (${d.overall_counts.class_0} solvent / ${d.overall_counts.class_1} default)</span>
                    </div>
                    <div class="compare-grid">
                        <div class="compare-card danger">
                            <h4>Random Split</h4>
                            <p class="info-text">Train Positive: <strong class="mono">${(d.random_split.train_pos_rate * 100).toFixed(1)}%</strong></p>
                            <p class="info-text">Test Positive: <strong class="mono">${(d.random_split.test_pos_rate * 100).toFixed(1)}%</strong></p>
                            <p class="info-text" style="margin-top:4px;">Shift: <strong class="mono">${d.random_split.distribution_shift_percent}%</strong></p>
                        </div>
                        <div class="compare-card success">
                            <h4>Stratified Split</h4>
                            <p class="info-text">Train Positive: <strong class="mono">${(d.stratified_split.train_pos_rate * 100).toFixed(1)}%</strong></p>
                            <p class="info-text">Test Positive: <strong class="mono">${(d.stratified_split.test_pos_rate * 100).toFixed(1)}%</strong></p>
                            <p class="info-text" style="margin-top:4px;">Shift: <strong class="mono">${d.stratified_split.distribution_shift_percent}%</strong> (Preserved)</p>
                        </div>
                    </div>
                </div>
            `;
            updateDashboardOverview();
        } catch (err) {
            showToast(`Split comparison error: ${err.message}`);
        }
    }

    async function runLeakageSimulation() {
        try {
            const testRatio = parseFloat(document.getElementById("split-test-ratio").value);
            const estimator = document.getElementById("leakage-estimator").value;
            const d = await apiRequest("/api/split/leakage", {
                method: "POST",
                body: JSON.stringify({ test_size: testRatio, estimator }),
            });
            state.leakageData = d;

            const shiftRows = (d.feature_shifts || []).map((f) => `
                <tr>
                    <td><strong>${f.feature}</strong></td>
                    <td class="mono">${f.leaked_mean.toFixed(3)}</td>
                    <td class="mono">${f.clean_mean.toFixed(3)}</td>
                    <td class="mono" style="color: var(--danger);">${f.mean_delta.toFixed(4)}</td>
                </tr>
            `).join("");

            document.getElementById("leakage-results").innerHTML = `
                <div class="compare-grid" style="margin-bottom:12px;">
                    <div class="compare-card danger">
                        <h4>${d.leaked_pipeline.verdict}</h4>
                        <p class="info-text">${d.leaked_pipeline.description}</p>
                        <div class="compare-metric">Test RMSE: $${d.leaked_pipeline.test_rmse.toFixed(3)}k</div>
                    </div>
                    <div class="compare-card success">
                        <h4>${d.proper_pipeline.verdict}</h4>
                        <p class="info-text">${d.proper_pipeline.description}</p>
                        <div class="compare-metric">Test RMSE: $${d.proper_pipeline.test_rmse.toFixed(3)}k</div>
                    </div>
                </div>
                <p class="info-text" style="margin-bottom: 10px;">
                    <strong>Estimator:</strong> ${d.estimator_used} |
                    <strong>Largest Mean Shift:</strong> <code>${d.leakage_impact.max_mean_shift_feature}</code>.
                    ${d.leakage_impact.explanation}
                </p>
                <div class="table-responsive">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Feature</th>
                                <th>Leaked Mean (All)</th>
                                <th>Clean Mean (Train)</th>
                                <th>Mean Shift</th>
                            </tr>
                        </thead>
                        <tbody>${shiftRows}</tbody>
                    </table>
                </div>
            `;
            updateDashboardOverview();
        } catch (err) {
            showToast(`Leakage audit error: ${err.message}`);
        }
    }

    async function runBiasVarianceSweep() {
        btnRunBV.disabled = true;
        btnRunBV.textContent = "Sweeping...";
        try {
            const maxDeg = parseInt(document.getElementById("bv-max-degree").value, 10);
            const noise = parseFloat(document.getElementById("bv-noise").value);
            const d = await apiRequest("/api/split/bias-variance", {
                method: "POST",
                body: JSON.stringify({ max_degree: maxDeg, noise_level: noise }),
            });
            state.bvData = d;

            const tbody = document.querySelector("#table-bv tbody");
            tbody.innerHTML = "";
            d.degree_diagnostics.forEach((item) => {
                const tr = document.createElement("tr");
                const isOptimal = item.degree === d.optimal_degree;
                let badgeClass = "badge-neutral";
                if (isOptimal) badgeClass = "badge-opt";
                else if (item.status.includes("Underfitting")) badgeClass = "badge-neutral";
                else if (item.status.includes("Overfitting")) badgeClass = "badge-neg";
                else badgeClass = "badge-pos";

                tr.innerHTML = `
                    <td class="mono" style="font-weight:${isOptimal ? "700" : "500"};">d = ${item.degree} ${isOptimal ? '<span class="badge-pill badge-opt">Optimal</span>' : ""}</td>
                    <td class="mono">${item.train_rmse.toFixed(3)}</td>
                    <td class="mono" style="font-weight:${isOptimal ? "700" : "500"};">${item.test_rmse.toFixed(3)}</td>
                    <td class="mono">${item.gap.toFixed(3)}</td>
                    <td><span class="badge-pill ${badgeClass}">${item.status}</span></td>
                `;
                tbody.appendChild(tr);
            });

            renderBiasVarianceChart(d);
            renderBVCurvesChart(d);
            updateDashboardOverview();
        } catch (err) {
            showToast(`Bias-variance error: ${err.message}`);
        } finally {
            btnRunBV.disabled = false;
            btnRunBV.textContent = "Run Sweep";
        }
    }

    function renderBiasVarianceChart(d) {
        const ctx = document.getElementById("chart-bias-variance").getContext("2d");
        const pal = getChartPalette();
        if (charts.bvRmse) charts.bvRmse.destroy();

        charts.bvRmse = new Chart(ctx, {
            type: "line",
            data: {
                labels: d.degrees.map((deg) => `d=${deg}`),
                datasets: [
                    {
                        label: "Train RMSE",
                        data: d.train_rmse,
                        borderColor: pal.primary,
                        backgroundColor: pal.primaryFill,
                        borderWidth: 2,
                        tension: 0.2,
                    },
                    {
                        label: "Test RMSE",
                        data: d.test_rmse,
                        borderColor: pal.danger,
                        backgroundColor: pal.dangerFill,
                        borderWidth: 2.5,
                        tension: 0.2,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: { grid: { color: pal.grid }, ticks: { color: pal.tick } },
                    y: {
                        title: { display: true, text: "RMSE", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    function renderBVCurvesChart(d) {
        if (!d.plot_data) return;
        const ctx = document.getElementById("chart-bv-curves").getContext("2d");
        const pal = getChartPalette();
        if (charts.bvCurves) charts.bvCurves.destroy();

        const xs = d.plot_data.x_values;
        const datasets = [
            {
                label: "Noisy Samples",
                data: xs.map((x, idx) => ({ x, y: d.plot_data.y_noisy[idx] })),
                type: "scatter",
                backgroundColor: pal.muted,
                pointRadius: 2.2,
            },
            {
                label: "True Signal",
                data: xs.map((x, idx) => ({ x, y: d.plot_data.y_true[idx] })),
                borderColor: pal.success,
                borderDash: [4, 4],
                borderWidth: 2,
                pointRadius: 0,
            },
        ];

        const curveColors = [pal.warning, pal.primary, pal.danger];
        Object.entries(d.plot_data.curves || {}).forEach(([key, vals], idx) => {
            const degLabel = key.replace("degree_", "d=");
            datasets.push({
                label: `Fit (${degLabel})`,
                data: xs.map((x, i) => ({ x, y: vals[i] })),
                borderColor: curveColors[idx % curveColors.length],
                borderWidth: 2,
                pointRadius: 0,
                tension: 0.15,
            });
        });

        charts.bvCurves = new Chart(ctx, {
            type: "line",
            data: { datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        type: "linear",
                        title: { display: true, text: "x", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        title: { display: true, text: "y", color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    btnRunSplit.addEventListener("click", runSplitComparison);
    btnRunLeakage.addEventListener("click", runLeakageSimulation);
    btnRunBV.addEventListener("click", runBiasVarianceSweep);

    // -----------------------------------------------------------------
    // [4] WHAT-IF SANDBOX & PRESETS
    // -----------------------------------------------------------------
    const inSqft = document.getElementById("input-sqft");
    const inBed = document.getElementById("input-bed");
    const inBath = document.getElementById("input-bath");
    const inDist = document.getElementById("input-dist");
    const inSchool = document.getElementById("input-school");
    const inAge = document.getElementById("input-age");

    const HOUSE_PRESETS = {
        starter: { sqft: 1200, bed: 2, bath: 1.5, dist: 14.0, school: 6.0, age: 28 },
        median: { sqft: 2100, bed: 3, bath: 3.0, dist: 6.5, school: 6.5, age: 23 },
        estate: { sqft: 3600, bed: 5, bath: 4.5, dist: 2.0, school: 9.5, age: 4 },
    };

    function syncHouseSliderLabels() {
        document.getElementById("val-sqft").textContent = `${inSqft.value} sqft`;
        document.getElementById("val-bed").textContent = inBed.value;
        document.getElementById("val-bath").textContent = inBath.value;
        document.getElementById("val-dist").textContent = `${inDist.value} mi`;
        document.getElementById("val-school").textContent = `${inSchool.value} / 10`;
        document.getElementById("val-age").textContent = `${inAge.value} yrs`;
    }

    async function triggerHousePrediction() {
        syncHouseSliderLabels();
        try {
            const d = await apiRequest("/api/regression/predict", {
                method: "POST",
                body: JSON.stringify({
                    square_feet: parseFloat(inSqft.value),
                    bedrooms: parseFloat(inBed.value),
                    bathrooms: parseFloat(inBath.value),
                    distance_miles: parseFloat(inDist.value),
                    school_rating: parseFloat(inSchool.value),
                    age_years: parseFloat(inAge.value),
                }),
            });
            state.housePredData = d;
            document.getElementById("pred-house-price").textContent =
                `$${Math.round(d.predicted_price_dollars).toLocaleString()}`;
            document.getElementById("pred-house-range").textContent =
                `95% Prediction Interval: $${d.confidence_range_thousands[0]}k - $${d.confidence_range_thousands[1]}k (+/- $${d.interval_half_width_thousands}k)`;
            updateDashboardOverview();
        } catch (err) {
            showToast(`House prediction error: ${err.message}`);
        }
    }

    const debouncedHousePredict = debounce(triggerHousePrediction, 90);
    [inSqft, inBed, inBath, inDist, inSchool, inAge].forEach((s) => {
        s.addEventListener("input", () => {
            syncHouseSliderLabels();
            debouncedHousePredict();
        });
    });

    document.querySelectorAll(".house-preset").forEach((btn) => {
        btn.addEventListener("click", () => {
            const p = HOUSE_PRESETS[btn.getAttribute("data-preset")];
            if (!p) return;
            inSqft.value = p.sqft;
            inBed.value = p.bed;
            inBath.value = p.bath;
            inDist.value = p.dist;
            inSchool.value = p.school;
            inAge.value = p.age;
            triggerHousePrediction();
        });
    });

    const inLoanAge = document.getElementById("input-loan-age");
    const inIncome = document.getElementById("input-income");
    const inCredit = document.getElementById("input-credit");
    const inDti = document.getElementById("input-dti");
    const inEmp = document.getElementById("input-emp");
    const inLoanAmt = document.getElementById("input-loan-amt");
    const inDefaults = document.getElementById("input-defaults");

    const LOAN_PRESETS = {
        prime: { age: 44, income: 125, credit: 780, dti: 0.20, emp: 12, amt: 15, defaults: 0 },
        median: { age: 42, income: 75, credit: 685, dti: 0.37, emp: 5, amt: 25, defaults: 0 },
        highrisk: { age: 26, income: 35, credit: 540, dti: 0.62, emp: 1, amt: 45, defaults: 2 },
    };

    function syncLoanSliderLabels() {
        document.getElementById("val-loan-age").textContent = `${inLoanAge.value} yrs`;
        document.getElementById("val-income").textContent = `$${inIncome.value}k`;
        document.getElementById("val-credit").textContent = inCredit.value;
        document.getElementById("val-dti").textContent = inDti.value;
        document.getElementById("val-emp").textContent = `${inEmp.value} yrs`;
        document.getElementById("val-loan-amt").textContent = `$${inLoanAmt.value}k`;
        document.getElementById("val-defaults").textContent = inDefaults.value;
    }

    async function triggerLoanPrediction() {
        syncLoanSliderLabels();
        const tau = parseFloat(thresholdSlider.value || "0.5");
        try {
            const d = await apiRequest("/api/classification/predict", {
                method: "POST",
                body: JSON.stringify({
                    age: parseFloat(inLoanAge.value),
                    income_thousands: parseFloat(inIncome.value),
                    credit_score: parseFloat(inCredit.value),
                    debt_to_income: parseFloat(inDti.value),
                    employment_years: parseFloat(inEmp.value),
                    loan_amount_thousands: parseFloat(inLoanAmt.value),
                    prior_defaults: parseFloat(inDefaults.value),
                    threshold: tau,
                }),
            });
            state.loanPredData = d;

            document.getElementById("pred-risk-prob").textContent = `${(d.predicted_probability * 100).toFixed(1)}%`;
            const badge = document.getElementById("pred-risk-tier");
            badge.className = "risk-badge " + (
                d.risk_tier === "CRITICAL_RISK" ? "risk-critical"
                    : (d.risk_tier === "ELEVATED_RISK" ? "risk-elevated" : "risk-low")
            );
            badge.textContent = d.risk_tier.replace("_", " ");
            document.getElementById("pred-loan-decision").textContent = `${d.decision} (tau=${tau.toFixed(2)})`;

            const listContainer = document.getElementById("risk-waterfall-list");
            listContainer.innerHTML = "";
            const maxAbs = Math.max(0.25, ...d.feature_contributions.map((x) => Math.abs(x.log_odds_effect)));

            d.feature_contributions.forEach((wf) => {
                const isPos = wf.log_odds_effect > 0;
                const widthPct = Math.min(100, Math.round((Math.abs(wf.log_odds_effect) / maxAbs) * 100));
                const item = document.createElement("div");
                item.className = "waterfall-item";
                item.innerHTML = `
                    <span><strong>${wf.feature}</strong></span>
                    <div class="wf-bar-track">
                        <div class="wf-bar-fill ${isPos ? "pos" : "neg"}" style="width:${widthPct}%;"></div>
                    </div>
                    <span class="${isPos ? "wf-val-pos" : "wf-val-neg"}">${isPos ? "+" : ""}${wf.log_odds_effect.toFixed(3)}</span>
                `;
                listContainer.appendChild(item);
            });
            updateDashboardOverview();
        } catch (err) {
            showToast(`Loan prediction error: ${err.message}`);
        }
    }

    const debouncedLoanPredict = debounce(triggerLoanPrediction, 90);
    [inLoanAge, inIncome, inCredit, inDti, inEmp, inLoanAmt, inDefaults].forEach((s) => {
        s.addEventListener("input", () => {
            syncLoanSliderLabels();
            debouncedLoanPredict();
        });
    });

    document.querySelectorAll(".loan-preset").forEach((btn) => {
        btn.addEventListener("click", () => {
            const p = LOAN_PRESETS[btn.getAttribute("data-preset")];
            if (!p) return;
            inLoanAge.value = p.age;
            inIncome.value = p.income;
            inCredit.value = p.credit;
            inDti.value = p.dti;
            inEmp.value = p.emp;
            inLoanAmt.value = p.amt;
            inDefaults.value = p.defaults;
            triggerLoanPrediction();
        });
    });

    // -----------------------------------------------------------------
    // [5] INTERPRETATION & VIF LAB
    // -----------------------------------------------------------------
    const btnRunVIF = document.getElementById("btn-run-vif");
    const btnRunPDP = document.getElementById("btn-run-pdp");

    async function runVIFComputation() {
        try {
            const domain = document.getElementById("vif-domain").value;
            const d = await apiRequest("/api/interpret/vif", {
                method: "POST",
                body: JSON.stringify({ domain }),
            });
            state.vifData = d;

            const tbody = document.querySelector("#table-vif tbody");
            tbody.innerHTML = "";
            d.vif_table.forEach((row) => {
                const sevClass = row.vif < 5.0 ? "status-low" : (row.vif < 10.0 ? "status-mod" : "status-high");
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td><strong>${row.feature}</strong></td>
                    <td class="mono">${row.r_squared_auxiliary.toFixed(4)}</td>
                    <td class="mono"><span class="${sevClass}">${row.vif.toFixed(2)}</span></td>
                    <td><span class="${sevClass}">${row.severity}</span></td>
                    <td style="color: var(--text-secondary);">${row.recommendation}</td>
                `;
                tbody.appendChild(tr);
            });

            renderCorrelationHeatmap(d.features, d.correlation_matrix);
            updateDashboardOverview();
        } catch (err) {
            showToast(`VIF computation error: ${err.message}`);
        }
    }

    function renderCorrelationHeatmap(features, matrix) {
        const container = document.getElementById("correlation-heatmap-container");
        if (!features || !matrix) {
            container.innerHTML = "";
            return;
        }
        const shortName = (f) => f.replace("_thousands", "").replace("_", " ");
        const headerCells = features.map((f) => `<th title="${f}">${shortName(f)}</th>`).join("");
        const bodyRows = features.map((rowFeat) => {
            const cells = features.map((colFeat) => {
                const val = Number((matrix[rowFeat] && matrix[rowFeat][colFeat]) ?? 0);
                const absVal = Math.abs(val);
                const alpha = (absVal * 0.42).toFixed(2);
                const bg = val >= 0
                    ? `rgba(37, 99, 235, ${alpha})`
                    : `rgba(220, 38, 38, ${alpha})`;
                return `<td style="background:${bg};">${val.toFixed(2)}</td>`;
            }).join("");
            return `<tr><td>${rowFeat}</td>${cells}</tr>`;
        }).join("");

        container.innerHTML = `
            <table class="data-table corr-table">
                <thead>
                    <tr><th>Feature</th>${headerCells}</tr>
                </thead>
                <tbody>${bodyRows}</tbody>
            </table>
        `;
    }

    async function runPDPPlot() {
        try {
            const domain = document.getElementById("pdp-domain").value;
            const feat = document.getElementById("pdp-feature").value;
            const resolution = parseInt(document.getElementById("pdp-resolution").value, 10);

            const d = await apiRequest("/api/interpret/pdp", {
                method: "POST",
                body: JSON.stringify({ domain, feature_name: feat, grid_resolution: resolution }),
            });
            state.pdpData = d;
            renderPDPChart(d);

            document.getElementById("pdp-insight-box").innerHTML = `
                <h4>Marginal Effect Summary</h4>
                <p class="info-text">${d.insight} Observed sample median for <strong>${d.feature_name}</strong> is <span class="mono">${d.feature_median}</span>.</p>
            `;

            const mediansGrid = document.getElementById("pdp-medians-grid");
            mediansGrid.innerHTML = Object.entries(d.baseline_medians || {}).map(([k, v]) => `
                <span class="median-chip"><strong>${k}</strong>: ${v}</span>
            `).join("");
            updateDashboardOverview();
        } catch (err) {
            showToast(`PDP error: ${err.message}`);
        }
    }

    function renderPDPChart(d) {
        const ctx = document.getElementById("chart-pdp").getContext("2d");
        const pal = getChartPalette();
        if (charts.pdp) charts.pdp.destroy();

        charts.pdp = new Chart(ctx, {
            type: "line",
            data: {
                labels: d.grid_values,
                datasets: [
                    {
                        label: `${d.target_name} vs. ${d.feature_name}`,
                        data: d.predictions,
                        borderColor: pal.primary,
                        backgroundColor: pal.primaryFill,
                        borderWidth: 2.5,
                        pointRadius: 2.5,
                        fill: true,
                        tension: 0.15,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: pal.legend } } },
                scales: {
                    x: {
                        title: { display: true, text: `${d.feature_name} (peers fixed at median)`, color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                    y: {
                        title: { display: true, text: d.target_name, color: pal.tick },
                        grid: { color: pal.grid },
                        ticks: { color: pal.tick },
                    },
                },
            },
        });
    }

    document.getElementById("pdp-domain").addEventListener("change", (e) => {
        const featSelect = document.getElementById("pdp-feature");
        const feats = e.target.value === "housing"
            ? ["square_feet", "bedrooms", "bathrooms", "distance_miles", "school_rating", "age_years"]
            : ["credit_score", "debt_to_income", "income_thousands", "age", "employment_years", "loan_amount_thousands", "prior_defaults"];
        featSelect.innerHTML = feats.map((f) => `<option value="${f}">${f}</option>`).join("");
        runPDPPlot();
    });

    document.getElementById("vif-domain").addEventListener("change", runVIFComputation);
    btnRunVIF.addEventListener("click", runVIFComputation);
    btnRunPDP.addEventListener("click", runPDPPlot);

    // -----------------------------------------------------------------
    // [6] DATASET EXPLORER
    // -----------------------------------------------------------------
    async function loadDatasetSummary() {
        try {
            const summary = await apiRequest("/api/datasets/summary");
            state.datasetSummary = summary;

            renderDatasetPanel(summary.housing, {
                metaId: "ds-housing-meta",
                cardsId: "ds-housing-target-cards",
                tableSelector: "#ds-housing-table tbody",
                isClassification: false,
            });
            renderDatasetPanel(summary.loan, {
                metaId: "ds-loan-meta",
                cardsId: "ds-loan-target-cards",
                tableSelector: "#ds-loan-table tbody",
                isClassification: true,
            });
            updateDashboardOverview();
        } catch (err) {
            showToast(`Dataset explorer error: ${err.message}`);
        }
    }

    function renderDatasetPanel(ds, cfg) {
        document.getElementById(cfg.metaId).textContent = `${ds.records} rows | ${ds.feature_count} features`;

        const cardsEl = document.getElementById(cfg.cardsId);
        if (cfg.isClassification) {
            cardsEl.innerHTML = `
                <div class="metric-card"><div class="metric-label">Target</div><div class="metric-value" style="font-size:1rem;">${ds.target.column}</div></div>
                <div class="metric-card"><div class="metric-label">Positive Rate</div><div class="metric-value">${(ds.target.positive_rate * 100).toFixed(1)}%</div></div>
                <div class="metric-card"><div class="metric-label">Solvent (0)</div><div class="metric-value">${ds.target.class_0_count}</div></div>
                <div class="metric-card"><div class="metric-label">Default (1)</div><div class="metric-value">${ds.target.class_1_count}</div></div>
            `;
        } else {
            cardsEl.innerHTML = `
                <div class="metric-card"><div class="metric-label">Target</div><div class="metric-value" style="font-size:1rem;">${ds.target.column}</div></div>
                <div class="metric-card"><div class="metric-label">Mean Price</div><div class="metric-value">$${ds.target.mean}k</div></div>
                <div class="metric-card"><div class="metric-label">Median Price</div><div class="metric-value">$${ds.target.median}k</div></div>
                <div class="metric-card"><div class="metric-label">Range</div><div class="metric-value" style="font-size:1rem;">$${ds.target.min}k - $${ds.target.max}k</div></div>
            `;
        }

        const tbody = document.querySelector(cfg.tableSelector);
        tbody.innerHTML = ds.features.map((f) => `
            <tr>
                <td><strong>${f.name}</strong></td>
                <td class="mono">${f.min}</td>
                <td class="mono">${f.median}</td>
                <td class="mono">${f.mean}</td>
                <td class="mono">${f.std}</td>
                <td class="mono">${f.max}</td>
            </tr>
        `).join("");
    }

    // -----------------------------------------------------------------
    // Initial Sequential Boot
    // -----------------------------------------------------------------
    async function bootStudio() {
        await checkServerHealth();
        await Promise.all([
            trainRegression(),
            trainClassification(),
            runSplitComparison(),
            runLeakageSimulation(),
            runBiasVarianceSweep(),
            runVIFComputation(),
            runPDPPlot(),
            loadDatasetSummary(),
        ]);
        updateDashboardOverview();
    }

    bootStudio();
});
