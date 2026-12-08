const fileInput = document.getElementById('fileInput');
const loadStatus = document.getElementById('loadStatus');
const trainStatus = document.getElementById('trainStatus');
const reportStatus = document.getElementById('reportStatus');
const kpis = document.getElementById('kpis');
const preview = document.getElementById('preview');
const metricsBox = document.getElementById('metricsBox');
const reportSummary = document.getElementById('reportSummary');
const channelTable = document.getElementById('channelTable');
const recommendationsEl = document.getElementById('recommendations');

function setStatus(el, msg, kind) {
  el.className = 'status ' + (kind || '');
  el.textContent = msg;
}

function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '-';
  return String(v);
}

function renderKpis(summary) {
  const items = [
    { label: 'Filas', value: summary.rows },
    { label: 'Columnas', value: summary.columns },
    { label: 'Duplicados', value: summary.duplicates },
    { label: 'Conversión (1)', value: (summary.target_distribution && (summary.target_distribution['1'] ?? summary.target_distribution['1.0'])) || '-' },
  ];
  kpis.innerHTML = items.map(i => `
    <div class="kpi"><div class="label">${i.label}</div><div class="value">${fmt(i.value)}</div></div>
  `).join('');
}

function renderPreview(rows) {
  if (!rows || !rows.length) { preview.innerHTML = '<div class="muted" style="padding:12px;">Sin vista previa.</div>'; return; }
  const cols = Object.keys(rows[0]);
  const head = cols.map(c => `<th>${c}</th>`).join('');
  const body = rows.map(r => `<tr>${cols.map(c => `<td>${fmt(r[c])}</td>`).join('')}</tr>`).join('');
  preview.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function renderReport(report) {
  const lines = [];
  lines.push(`<div><strong>Total registros:</strong> ${fmt(report.total_records)}</div>`);
  lines.push(`<div><strong>Conversiones:</strong> ${fmt(report.conversions)}</div>`);
  lines.push(`<div><strong>Tasa de conversión:</strong> ${fmt(report.conversion_rate)}%</div>`);
  if (report.avg_ad_spend !== undefined) lines.push(`<div><strong>AdSpend promedio:</strong> ${fmt(report.avg_ad_spend)}</div>`);
  if (report.avg_ctr !== undefined) lines.push(`<div><strong>CTR promedio:</strong> ${fmt(report.avg_ctr)}%</div>`);
  if (report.efficiency_index !== undefined) lines.push(`<div><strong>Índice eficiencia:</strong> ${fmt(report.efficiency_index)}</div>`);
  reportSummary.innerHTML = lines.join('');

  const channels = report.channel_performance || [];
  if (!channels.length) {
    channelTable.innerHTML = '<div class="muted">Sin datos por canal.</div>';
  } else {
    channelTable.innerHTML = `
      <table>
        <thead><tr><th>Canal</th><th>Conv. %</th><th>Registros</th><th>Conversiones</th></tr></thead>
        <tbody>
          ${channels.map(c => `<tr><td>${c.channel}</td><td>${c.conversion_rate}</td><td>${c.records}</td><td>${c.conversions}</td></tr>`).join('')}
        </tbody>
      </table>`;
  }
}

function renderRecommendations(recs) {
  if (!recs || !recs.length) {
    recommendationsEl.innerHTML = '<div class="muted">Sin recomendaciones.</div>';
    return;
  }
  recommendationsEl.innerHTML = recs.map(r => `
    <article class="rec">
      <span class="tag">${r.priority || 'Media'}</span>
      <h4>${r.title}</h4>
      <p><strong>Acción:</strong> ${r.action}</p>
      <p><strong>Motivo:</strong> ${r.rationale}</p>
    </article>
  `).join('');
}

async function postFormOrJson(url) {
  const fd = new FormData();
  if (fileInput.files && fileInput.files[0]) {
    fd.append('file', fileInput.files[0]);
    return fetch(url, { method: 'POST', body: fd });
  }
  return fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
}

document.getElementById('btnLoad').addEventListener('click', async () => {
  setStatus(loadStatus, 'Cargando y validando...', '');
  try {
    const res = await postFormOrJson('/api/load');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Error al cargar');
    renderKpis(data.summary);
    renderPreview(data.summary.preview || []);
    const issues = data.summary.issues || [];
    setStatus(loadStatus, issues.length ? `Cargado con observaciones: ${issues.join('; ')}` : 'Datos cargados y validados correctamente.', issues.length ? 'err' : 'ok');
  } catch (e) {
    setStatus(loadStatus, e.message, 'err');
  }
});

document.getElementById('btnTrain').addEventListener('click', async () => {
  setStatus(trainStatus, 'Entrenando modelo transformer (puede tardar)...', '');
  metricsBox.textContent = 'Entrenando...';
  try {
    const res = await postFormOrJson('/api/train');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Error de entrenamiento');
    metricsBox.textContent = JSON.stringify({ features: data.features, metrics: data.metrics }, null, 2);
    setStatus(trainStatus, 'Entrenamiento completado y artefactos guardados.', 'ok');
  } catch (e) {
    metricsBox.textContent = 'Error en entrenamiento.';
    setStatus(trainStatus, e.message, 'err');
  }
});

document.getElementById('btnReport').addEventListener('click', async () => {
  setStatus(reportStatus, 'Generando informe...', '');
  try {
    const res = await postFormOrJson('/api/report');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Error al generar informe');
    renderReport(data.report || {});
    renderRecommendations(data.recommendations || []);
    setStatus(reportStatus, 'Informe generado.', 'ok');
  } catch (e) {
    setStatus(reportStatus, e.message, 'err');
  }
});
