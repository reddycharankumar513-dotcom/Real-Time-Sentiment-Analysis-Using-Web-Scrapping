let donutChart = null;
let trendChart = null;
let topicsChart = null;
let autoRefreshTimer = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sentimentBadge(sentiment) {
  const s = (sentiment || "neutral").toLowerCase();
  return `<span class="badge ${escapeHtml(s)}">${escapeHtml(s)}</span>`;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

async function loadHealth() {
  const pill = document.getElementById("healthPill");
  const text = document.getElementById("healthText");
  const modelBadge = document.getElementById("activeModelBadge");
  try {
    const data = await fetchJson("/health");
    pill.classList.remove("offline");
    text.textContent = data.demo_mode ? "LIVE PIPELINE (DEMO/WEB)" : "LIVE PIPELINE ACTIVE";
    modelBadge.textContent = `Model: ${data.active_model || "Linear SVM"}`;
  } catch {
    pill.classList.add("offline");
    text.textContent = "API OFFLINE";
  }
}

function renderDonut(stats) {
  const ctx = document.getElementById("donutChart");
  if (!ctx || typeof Chart === "undefined") return;
  const values = [stats.positive_count || 0, stats.negative_count || 0, stats.neutral_count || 0];

  if (donutChart) {
    donutChart.data.datasets[0].data = values;
    donutChart.update();
    return;
  }

  donutChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Positive", "Negative", "Neutral"],
      datasets: [{
        data: values,
        backgroundColor: ["#22c55e", "#ef4444", "#3b82f6"],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
    },
  });
}

function renderTrends(trends) {
  const ctx = document.getElementById("trendChart");
  if (!ctx || typeof Chart === "undefined") return;

  const labels = trends.map((t) => new Date(t.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
  const pos = trends.map((t) => t.positive || 0);
  const neg = trends.map((t) => t.negative || 0);
  const neu = trends.map((t) => t.neutral || 0);

  if (trendChart) {
    trendChart.data.labels = labels;
    trendChart.data.datasets[0].data = pos;
    trendChart.data.datasets[1].data = neg;
    trendChart.data.datasets[2].data = neu;
    trendChart.update();
    return;
  }

  trendChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Positive", data: pos, borderColor: "#22c55e", tension: 0.3 },
        { label: "Negative", data: neg, borderColor: "#ef4444", tension: 0.3 },
        { label: "Neutral", data: neu, borderColor: "#3b82f6", tension: 0.3 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        y: { beginAtZero: true, ticks: { color: "#94a3b8", precision: 0 }, grid: { color: "#1e293b" } },
      },
      plugins: { legend: { labels: { color: "#cbd5e1" } } },
    },
  });
}

function renderTopics(topics) {
  const ctx = document.getElementById("topicsChart");
  if (!ctx || typeof Chart === "undefined") return;

  const labels = topics.map((t) => t.topic);
  const freqs = topics.map((t) => t.frequency);

  if (topicsChart) {
    topicsChart.data.labels = labels;
    topicsChart.data.datasets[0].data = freqs;
    topicsChart.update();
    return;
  }

  topicsChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: "Frequency",
        data: freqs,
        backgroundColor: "#ef4444",
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { beginAtZero: true, ticks: { color: "#94a3b8", precision: 0 }, grid: { color: "#1e293b" } },
        y: { ticks: { color: "#cbd5e1" }, grid: { display: false } },
      },
      plugins: { legend: { display: false } },
    },
  });
}

async function loadOverview() {
  const [stats, trends, keywordsData, feedData, alertsData] = await Promise.all([
    fetchJson("/api/v1/sentiment/stats"),
    fetchJson("/api/v1/sentiment/trends?hours=24"),
    fetchJson("/api/v1/keywords?sentiment=negative&limit=8"),
    fetchJson("/api/v1/posts?limit=10"),
    fetchJson("/api/v1/alerts?limit=10"),
  ]);

  document.getElementById("kpiTotal").textContent = stats.total_posts ?? 0;
  document.getElementById("kpiPpm").textContent = `${stats.posts_per_minute ?? 0} / min`;
  document.getElementById("kpiPos").textContent = `${stats.positive_pct ?? 0}%`;
  document.getElementById("kpiPosCnt").textContent = `${stats.positive_count ?? 0} posts`;
  document.getElementById("kpiNeg").textContent = `${stats.negative_pct ?? 0}%`;
  document.getElementById("kpiNegCnt").textContent = `${stats.negative_count ?? 0} posts`;
  document.getElementById("kpiNeu").textContent = `${stats.neutral_pct ?? 0}%`;
  document.getElementById("kpiNeuCnt").textContent = `${stats.neutral_count ?? 0} posts`;

  const threshold = alertsData.current_threshold ?? 40;
  const alertCount = (alertsData.alerts || []).length;
  document.getElementById("kpiThreshold").textContent = `${threshold}%`;
  document.getElementById("kpiAlertCount").textContent = `${alertCount} alerts logged`;

  const banner = document.getElementById("alertBanner");
  const negPct = stats.negative_pct ?? 0;
  if (negPct >= threshold && (stats.total_posts ?? 0) >= 5) {
    banner.className = "alert-banner crisis";
    banner.textContent = `CRISIS ALERT TRIGGERED: Negative sentiment is ${negPct}% (exceeds ${threshold}% threshold)`;
  } else {
    banner.className = "alert-banner stable";
    banner.textContent = `SYSTEM STABLE: Negative sentiment is ${negPct}% (below ${threshold}% threshold)`;
  }

  renderDonut(stats);
  renderTrends(trends || []);
  renderTopics(keywordsData.topics || []);

  const tbody = document.getElementById("recentTableBody");
  tbody.innerHTML = (feedData.posts || [])
    .map(
      (p) => `
      <tr>
        <td>${escapeHtml(p.source)}</td>
        <td><code>${escapeHtml(p.keyword)}</code></td>
        <td>${escapeHtml(p.text)}</td>
        <td>${sentimentBadge(p.sentiment)}</td>
        <td>${Number(p.confidence || 0).toFixed(2)}</td>
      </tr>`
    )
    .join("");
}

async function loadFeed() {
  const kw = document.getElementById("feedKeyword").value.trim() || "all";
  const sent = document.getElementById("feedSentiment").value;
  const search = document.getElementById("feedSearch").value.trim();

  const params = new URLSearchParams({ limit: "50", keyword: kw, sentiment: sent });
  if (search) params.set("search", search);

  const data = await fetchJson(`/api/v1/posts?${params.toString()}`);
  document.getElementById("feedCount").textContent = `Showing ${(data.posts || []).length} of ${data.total} matching mentions.`;

  document.getElementById("feedTableBody").innerHTML = (data.posts || [])
    .map(
      (p) => `
      <tr>
        <td>${escapeHtml(new Date(p.created_at).toLocaleString())}</td>
        <td>${escapeHtml(p.source)}</td>
        <td><code>${escapeHtml(p.keyword)}</code></td>
        <td>${escapeHtml(p.text)}</td>
        <td>${sentimentBadge(p.sentiment)}</td>
        <td>${Number(p.confidence || 0).toFixed(3)}</td>
      </tr>`
    )
    .join("");
}

async function loadComparison() {
  const brandA = document.getElementById("brandA").value.trim();
  const brandB = document.getElementById("brandB").value.trim();
  const [resA, resB] = await Promise.all([
    fetchJson(`/api/v1/posts?limit=100&keyword=${encodeURIComponent(brandA)}`),
    fetchJson(`/api/v1/posts?limit=100&keyword=${encodeURIComponent(brandB)}`),
  ]);

  const summarize = (name, posts) => {
    const total = posts.length;
    const pos = posts.filter((p) => p.sentiment === "positive").length;
    const neg = posts.filter((p) => p.sentiment === "negative").length;
    const neu = posts.filter((p) => p.sentiment === "neutral").length;
    const pct = (n) => (total ? ((n / total) * 100).toFixed(1) : "0.0");
    return `
      <div class="compare-card">
        <h4>${escapeHtml(name)}</h4>
        <p>Total Volume: <strong>${total}</strong></p>
        <p>Positive: <strong style="color:#22c55e">${pct(pos)}%</strong> (${pos})</p>
        <p>Negative: <strong style="color:#ef4444">${pct(neg)}%</strong> (${neg})</p>
        <p>Neutral: <strong style="color:#60a5fa">${pct(neu)}%</strong> (${neu})</p>
      </div>`;
  };

  document.getElementById("compareResults").innerHTML =
    summarize(brandA, resA.posts || []) + summarize(brandB, resB.posts || []);
}

async function loadModels() {
  const data = await fetchJson("/api/v1/model");
  const rows = data.candidate_models || [];
  document.getElementById("modelsTableBody").innerHTML = rows
    .map((m) => {
      const isActive = m.Model === data.active_model;
      return `
        <tr>
          <td><strong>${escapeHtml(m.Model)}</strong>${isActive ? ' <span class="badge positive">Active</span>' : ""}</td>
          <td>${(Number(m.Accuracy || 0) * 100).toFixed(1)}%</td>
          <td>${(Number(m["Negative Precision"] || 0) * 100).toFixed(1)}%</td>
          <td>${(Number(m["Negative Recall"] || 0) * 100).toFixed(1)}%</td>
          <td>${(Number(m["Negative F1"] || 0) * 100).toFixed(1)}%</td>
          <td>${(Number(m["Macro F1"] || 0) * 100).toFixed(1)}%</td>
          <td>${escapeHtml(m["Latency (ms/sample)"] || "-")} ms</td>
        </tr>`;
    })
    .join("");
}

// Event Listeners
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "feed") loadFeed();
    if (btn.dataset.tab === "compare") loadComparison();
    if (btn.dataset.tab === "models") loadModels();
  });
});

document.getElementById("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("predictInput");
  const btn = document.getElementById("predictBtn");
  const box = document.getElementById("predictResult");
  btn.disabled = true;
  try {
    const res = await fetchJson("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: input.value }),
    });
    box.classList.remove("hidden");
    box.innerHTML = `
      <div>Sentiment: ${sentimentBadge(res.sentiment)}</div>
      <div>Confidence: <strong>${(res.confidence * 100).toFixed(1)}%</strong></div>
      <div class="muted">${escapeHtml(res.model)} · ${res.latency_ms} ms</div>`;
  } catch (err) {
    box.classList.remove("hidden");
    box.textContent = `Prediction failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("collectForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("collectBtn");
  const status = document.getElementById("collectStatus");
  btn.disabled = true;
  status.textContent = "Collecting & scoring posts...";
  try {
    const res = await fetchJson("/api/v1/collect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        keyword: document.getElementById("collectKeyword").value,
        source: document.getElementById("collectSource").value,
        limit: Number(document.getElementById("collectLimit").value || 6),
      }),
    });
    status.textContent = `Fetched ${res.fetched_count}, saved ${res.saved_count} new posts.`;
    await loadOverview();
  } catch (err) {
    status.textContent = `Collection failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("autoRefreshToggle").addEventListener("change", (e) => {
  if (e.target.checked) {
    autoRefreshTimer = setInterval(loadOverview, 5000);
  } else if (autoRefreshTimer) {
    clearInterval(autoRefreshTimer);
    autoRefreshTimer = null;
  }
});

document.getElementById("feedFilterBtn").addEventListener("click", loadFeed);
document.getElementById("compareForm").addEventListener("submit", (e) => {
  e.preventDefault();
  loadComparison();
});

// Initial load
loadHealth();
loadOverview();
