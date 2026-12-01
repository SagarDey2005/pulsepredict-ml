const PRESETS = {
  risk: {
    customer_id: "CUST-8821",
    tenure_months: 4,
    monthly_charges: 108,
    support_tickets: 6,
    weekly_usage_hours: 2.5,
    late_payments: 3,
    contract_type: "month-to-month",
    has_autopay: 0,
  },
  onboarding: {
    customer_id: "CUST-4190",
    tenure_months: 7,
    monthly_charges: 64,
    support_tickets: 2,
    weekly_usage_hours: 9.5,
    late_payments: 1,
    contract_type: "one-year",
    has_autopay: 1,
  },
  loyal: {
    customer_id: "CUST-1009",
    tenure_months: 54,
    monthly_charges: 52,
    support_tickets: 0,
    weekly_usage_hours: 24.0,
    late_payments: 0,
    contract_type: "two-year",
    has_autopay: 1,
  },
};

const SAMPLE_BATCH_CSV = [
  "CUST-901,3,112.0,6,2.0,3,month-to-month,0",
  "CUST-902,48,55.0,0,22.5,0,two-year,1",
  "CUST-903,14,79.5,3,6.5,1,month-to-month,0",
  "CUST-904,28,68.0,1,15.0,0,one-year,1",
  "CUST-905,6,95.0,4,3.5,2,month-to-month,0",
].join("\n");

// Tab navigation
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Range slider live labels
const rangeMap = [
  ["tenure_months", "val-tenure"],
  ["monthly_charges", "val-charges"],
  ["support_tickets", "val-tickets"],
  ["weekly_usage_hours", "val-usage"],
  ["late_payments", "val-late"],
];

function syncSliderLabels() {
  rangeMap.forEach(([inputId, labelId]) => {
    document.getElementById(labelId).textContent = document.getElementById(inputId).value;
  });
}

rangeMap.forEach(([inputId]) => {
  document.getElementById(inputId).addEventListener("input", syncSliderLabels);
});

// Presets
document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    if (!p) return;
    Object.entries(p).forEach(([key, val]) => {
      const el = document.getElementById(key);
      if (el) el.value = val;
    });
    syncSliderLabels();
    runSinglePrediction();
  });
});

async function checkHealth() {
  const pill = document.getElementById("api-status");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    pill.classList.add("ok");
    pill.innerHTML = `<span class="pulse"></span><span>API Online • ROC-AUC ${(data.roc_auc * 100).toFixed(1)}%</span>`;
  } catch (err) {
    pill.innerHTML = `<span>API Offline</span>`;
  }
}

async function runSinglePrediction() {
  const payload = {
    customer_id: document.getElementById("customer_id").value.trim() || "CUST-NEW",
    tenure_months: Number(document.getElementById("tenure_months").value),
    monthly_charges: Number(document.getElementById("monthly_charges").value),
    support_tickets: Number(document.getElementById("support_tickets").value),
    weekly_usage_hours: Number(document.getElementById("weekly_usage_hours").value),
    late_payments: Number(document.getElementById("late_payments").value),
    contract_type: document.getElementById("contract_type").value,
    has_autopay: Number(document.getElementById("has_autopay").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const data = await res.json();
  renderPrediction(data);
}

function renderPrediction(data) {
  const arc = document.getElementById("gauge-arc");
  const pct = document.getElementById("gauge-pct");
  const badge = document.getElementById("risk-badge");

  const prob = data.churn_probability;
  const totalLen = 283;
  arc.style.strokeDashoffset = (totalLen * (1 - prob)).toFixed(1);

  const color =
    data.risk_tier === "High" ? "#ef4444" : data.risk_tier === "Medium" ? "#f59e0b" : "#22c55e";
  arc.style.stroke = color;
  pct.textContent = `${data.churn_percentage}%`;

  badge.textContent = `${data.risk_tier} Risk`;
  badge.className = `badge badge-${data.risk_tier.toLowerCase()}`;

  renderBarList("drivers-list", data.top_drivers, "impact");

  const tipsEl = document.getElementById("tips-list");
  tipsEl.innerHTML = data.recommendations.map((t) => `<li>${t}</li>`).join("");
}

function renderBarList(containerId, items, valueKey) {
  const container = document.getElementById(containerId);
  const maxAbs = Math.max(...items.map((i) => Math.abs(i[valueKey])), 0.1);
  container.innerHTML = items
    .map((item) => {
      const val = item[valueKey];
      const widthPct = Math.min((Math.abs(val) / maxAbs) * 100, 100).toFixed(1);
      const cls = val >= 0 ? "bar-risk" : "bar-safe";
      const sign = val >= 0 ? "+" : "";
      return `
        <div class="driver-row">
          <span>${item.label}</span>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width:${widthPct}%"></div></div>
          <span style="text-align:right; color:${val >= 0 ? "#fca5a5" : "#86efac"}">${sign}${val.toFixed(2)}</span>
        </div>
      `;
    })
    .join("");
}

function drawLossChart(history) {
  const canvas = document.getElementById("loss-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!history || history.length < 2) return;

  const pad = { top: 20, right: 20, bottom: 32, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const losses = history.map((d) => d.loss);
  const minL = Math.min(...losses) * 0.95;
  const maxL = Math.max(...losses) * 1.02;

  // Grid lines
  ctx.strokeStyle = "#253459";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#98a9cc";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH * i) / 4;
    const val = maxL - ((maxL - minL) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(2), 6, y + 4);
  }

  // Curve
  ctx.strokeStyle = "#4f8cff";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = pad.left + (idx / (history.length - 1)) * plotW;
    const y = pad.top + ((maxL - pt.loss) / Math.max(maxL - minL, 1e-6)) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#98a9cc";
  ctx.fillText(`Epoch 1`, pad.left, h - 10);
  ctx.fillText(`Epoch ${history[history.length - 1].epoch}`, w - 72, h - 10);
}

async function loadModelInfo() {
  const res = await fetch("/api/model-info");
  if (!res.ok) return;
  const info = await res.json();
  applyModelInfo(info);
}

function applyModelInfo(info) {
  const m = info.metrics;
  document.getElementById("m-acc").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
  document.getElementById("m-prec").textContent = `${(m.precision * 100).toFixed(1)}%`;
  document.getElementById("m-rec").textContent = `${(m.recall * 100).toFixed(1)}%`;
  document.getElementById("m-f1").textContent = `${(m.f1_score * 100).toFixed(1)}%`;
  document.getElementById("m-auc").textContent = `${(m.roc_auc * 100).toFixed(1)}%`;

  document.getElementById("cm-tp").textContent = m.confusion_matrix.tp;
  document.getElementById("cm-tn").textContent = m.confusion_matrix.tn;
  document.getElementById("cm-fp").textContent = m.confusion_matrix.fp;
  document.getElementById("cm-fn").textContent = m.confusion_matrix.fn;

  if (info.dataset_summary) {
    document.getElementById("dataset-meta").textContent =
      `${info.dataset_summary.total_records} records • ${(info.dataset_summary.churn_rate * 100).toFixed(1)}% churn rate`;
  }

  drawLossChart(info.loss_history);
  renderBarList("global-weights", info.feature_importance, "weight");
}

document.getElementById("predict-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runSinglePrediction();
});

document.getElementById("retrain-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = document.getElementById("retrain-msg");
  msg.textContent = "Training...";
  const res = await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      learning_rate: Number(document.getElementById("lr").value),
      epochs: Number(document.getElementById("epochs").value),
      l2_lambda: Number(document.getElementById("l2").value),
    }),
  });
  if (res.ok) {
    const data = await res.json();
    applyModelInfo(data);
    checkHealth();
    runSinglePrediction();
    msg.textContent = `Retrained! ROC-AUC ${(data.metrics.roc_auc * 100).toFixed(1)}%`;
  } else {
    msg.textContent = "Retraining failed.";
  }
});

// Batch scoring
document.getElementById("load-sample-batch").addEventListener("click", () => {
  document.getElementById("batch-input").value = SAMPLE_BATCH_CSV;
});

document.getElementById("run-batch-btn").addEventListener("click", async () => {
  const raw = document.getElementById("batch-input").value.trim();
  if (!raw) return;
  const customers = raw
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line && !line.toLowerCase().startsWith("customer_id"))
    .map((line) => {
      const [id, tenure, charges, tickets, usage, late, contract, autopay] = line.split(",");
      return {
        customer_id: id.trim(),
        tenure_months: Number(tenure),
        monthly_charges: Number(charges),
        support_tickets: Number(tickets),
        weekly_usage_hours: Number(usage),
        late_payments: Number(late),
        contract_type: contract.trim(),
        has_autopay: Number(autopay),
      };
    });

  const res = await fetch("/api/predict-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ customers }),
  });
  if (!res.ok) return;
  const data = await res.json();

  const summary = document.getElementById("batch-summary");
  summary.style.display = "grid";
  summary.innerHTML = `
    <div class="kpi"><span class="kpi-label">Total Scored</span><strong>${data.summary.total}</strong></div>
    <div class="kpi"><span class="kpi-label">High Risk</span><strong style="color:#fca5a5">${data.summary.high_risk}</strong></div>
    <div class="kpi"><span class="kpi-label">Medium Risk</span><strong style="color:#fcd34d">${data.summary.medium_risk}</strong></div>
    <div class="kpi"><span class="kpi-label">Low Risk</span><strong style="color:#86efac">${data.summary.low_risk}</strong></div>
    <div class="kpi"><span class="kpi-label">Avg Churn Prob</span><strong>${(data.summary.avg_churn_probability * 100).toFixed(1)}%</strong></div>
  `;

  const table = document.getElementById("batch-table");
  const tbody = table.querySelector("tbody");
  table.style.display = "table";
  tbody.innerHTML = data.predictions
    .map(
      (r) => `
      <tr>
        <td><strong>${r.customer_id}</strong></td>
        <td>${r.churn_percentage}%</td>
        <td><span class="badge badge-${r.risk_tier.toLowerCase()}">${r.risk_tier}</span></td>
        <td>${r.top_driver}</td>
        <td>${r.primary_action}</td>
      </tr>
    `
    )
    .join("");
});

// Initialize on load
document.getElementById("batch-input").value = SAMPLE_BATCH_CSV;
syncSliderLabels();
checkHealth();
loadModelInfo();
runSinglePrediction();
