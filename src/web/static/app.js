const state = { authenticated: false, user: null };

const $ = (id) => document.getElementById(id);
const loginForm = $('loginForm');
const loginStatus = $('loginStatus');
const btnLogout = $('btnLogout');
const appContent = $('appContent');
const sessionBadge = $('sessionBadge');
const sessionBadgeText = $('sessionBadgeText');
const userName = $('userName');
const userState = $('userState');
const avatar = $('avatar');

const fileInput = $('fileInput');
const loadStatus = $('loadStatus');
const trainStatus = $('trainStatus');
const reportStatus = $('reportStatus');
const auditStatus = $('auditStatus');
const campaignStatus = $('campaignStatus');
const kpis = $('kpis');
const preview = $('preview');
const metricsBox = $('metricsBox');
const reportSummary = $('reportSummary');
const channelTable = $('channelTable');
const recommendationsEl = $('recommendations');
const campaignsEl = $('campaigns');

function setStatus(el, msg, kind) {
  if (!el) return;
  el.className = 'status ' + (kind || '');
  el.textContent = msg || '';
}

function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v) || v === '') return '-';
  return String(v);
}

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function setAuthUI(authenticated, user) {
  state.authenticated = authenticated;
  state.user = user || null;
  if (authenticated) {
    appContent.classList.remove('locked');
    $('loginSection').classList.add('hidden');
    btnLogout.classList.remove('hidden');
    sessionBadge.classList.add('live');
    sessionBadgeText.textContent = 'Sesión activa';
    userName.textContent = user || 'Usuario';
    userState.textContent = 'Conectado';
    avatar.textContent = (user || 'U').slice(0, 1).toUpperCase();
    avatar.classList.add('authed');
  } else {
    appContent.classList.add('locked');
    $('loginSection').classList.remove('hidden');
    btnLogout.classList.add('hidden');
    sessionBadge.classList.remove('live');
    sessionBadgeText.textContent = 'Sesión no iniciada';
    userName.textContent = 'Sin sesión';
    userState.textContent = 'Acceso requerido';
    avatar.textContent = '?';
    avatar.classList.remove('authed');
  }
}

async function api(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({ ok: false, error: 'Respuesta inválida del servidor' }));
  if (res.status === 401) {
    setAuthUI(false, null);
  }
  return { res, data };
}

async function checkSession() {
  try {
    const { data } = await api('/api/session');
    setAuthUI(!!data.authenticated, data.user);
  } catch (e) {
    setAuthUI(false, null);
  }
}

loginForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  setStatus(loginStatus, 'Iniciando sesión...', '');
  const username = $('username').value.trim();
  const password = $('password').value;
  try {
    const { res, data } = await api('/api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password })
    });
    if (!res.ok || !data.ok) throw new Error(data.error || 'No se pudo iniciar sesión');
    setAuthUI(true, data.user);
    setStatus(loginStatus, 'Sesión iniciada.', 'ok');
    $('password').value = '';
  } catch (err) {
    setStatus(loginStatus, err.message, 'err');
  }
});

btnLogout.addEventListener('click', async () => {
  await api('/api/logout', { method: 'POST' });
  setAuthUI(false, null);
});

function requireAuthMsg() {
  setStatus(auditStatus, 'Inicia sesión para usar esta función.', 'err');
}

function renderKpis(summary) {
  const items = [
    { label: 'Filas', value: summary.rows },
    { label: 'Columnas', value: summary.columns },
    { label: 'Duplicados', value: summary.duplicates },
    { label: 'Conversión (1)', value: (summary.target_distribution && (summary.target_distribution['1'] ?? summary.target_distribution['1.0'])) || '-' },
  ];
  kpis.innerHTML = items.map(i => `
    <div class="kpi"><div class="label">${esc(i.label)}</div><div class="value">${esc(fmt(i.value))}</div></div>
  `).join('');
}

function renderPreview(rows) {
  if (!rows || !rows.length) { preview.innerHTML = '<div class="muted" style="padding:12px;">Sin vista previa.</div>'; return; }
  const cols = Object.keys(rows[0]);
  const head = cols.map(c => `<th>${esc(c)}</th>`).join('');
  const body = rows.map(r => `<tr>${cols.map(c => `<td>${esc(fmt(r[c]))}</td>`).join('')}</tr>`).join('');
  preview.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function renderReport(report) {
  const lines = [];
  lines.push(`<div class="report-line"><strong>Total registros:</strong> ${esc(fmt(report.total_records))}</div>`);
  lines.push(`<div class="report-line"><strong>Conversiones:</strong> ${esc(fmt(report.conversions))}</div>`);
  lines.push(`<div class="report-line"><strong>Tasa de conversión:</strong> ${esc(fmt(report.conversion_rate))}%</div>`);
  if (report.avg_ad_spend !== undefined) lines.push(`<div class="report-line"><strong>AdSpend promedio:</strong> ${esc(fmt(report.avg_ad_spend))}</div>`);
  if (report.avg_ctr !== undefined) lines.push(`<div class="report-line"><strong>CTR promedio:</strong> ${esc(fmt(report.avg_ctr))}%</div>`);
  if (report.efficiency_index !== undefined) lines.push(`<div class="report-line"><strong>Índice eficiencia:</strong> ${esc(fmt(report.efficiency_index))}</div>`);
  reportSummary.innerHTML = lines.join('');

  const channels = report.channel_performance || [];
  if (!channels.length) {
    channelTable.innerHTML = '<div class="muted">Sin datos por canal.</div>';
  } else {
    channelTable.innerHTML = `
      <table>
        <thead><tr><th>Canal</th><th>Conv. %</th><th>Registros</th><th>Conversiones</th></tr></thead>
        <tbody>
          ${channels.map(c => `<tr><td>${esc(c.channel)}</td><td>${esc(fmt(c.conversion_rate))}</td><td>${esc(fmt(c.records))}</td><td>${esc(fmt(c.conversions))}</td></tr>`).join('')}
        </tbody>
      </table>`;
  }
}

function renderRecommendations(recs) {
  if (!recs || !recs.length) {
    recommendationsEl.innerHTML = '<div class="muted">Sin recomendaciones.</div>';
    return;
  }
  recommendationsEl.innerHTML = recs.map(r => {
    const p = (r.priority || 'Media').toLowerCase();
    const cls = p === 'alta' ? 'alta' : p === 'baja' ? 'baja' : 'media';
    const source = r.source === 'diagnostico_url' ? '<div class="source">Origen: diagnóstico URL</div>' : '<div class="source">Origen: métricas de campaña</div>';
    return `
      <article class="rec">
        <span class="tag ${cls}">${esc(r.priority || 'Media')}</span>
        <h4>${esc(r.title)}</h4>
        <p><strong>Acción:</strong> ${esc(r.action)}</p>
        <p><strong>Motivo:</strong> ${esc(r.rationale)}</p>
        ${source}
      </article>
    `;
  }).join('');
}

function renderCampaigns(items) {
  if (!items || !items.length) {
    campaignsEl.innerHTML = '<div class="muted">Sin textos sugeridos aún.</div>';
    return;
  }
  campaignsEl.innerHTML = items.map(c => `
    <article class="campaign">
      <div class="campaign-meta">
        <span class="pill">${esc(c.channel || 'Canal')}</span>
        <span class="pill muted-pill">${esc(c.objective || 'Objetivo')}</span>
      </div>
      <h4>${esc(c.headline || '')}</h4>
      <p class="copy">${esc(c.copy || '')}</p>
      <div class="cta-line"><span>CTA:</span> ${esc(c.cta || '')}</div>
    </article>
  `).join('');
}

function renderAudit(audit) {
  const score = Number(audit.score || 0);
  $('scoreRing').style.setProperty('--score', Math.max(0, Math.min(100, score)));
  $('scoreValue').textContent = String(Math.round(score));
  $('scoreGrade').textContent = `${audit.grade || 'Diagnóstico'} (${score}/100)`;
  $('scoreUrl').textContent = audit.url || '';

  const cats = audit.categories || [];
  $('categoryBars').innerHTML = cats.length ? cats.map(c => {
    const s = Number(c.score || 0);
    const cls = s >= 70 ? '' : s >= 45 ? 'mid' : 'low';
    return `
      <div class="cat-row">
        <div class="cat-name">${esc(c.name)}</div>
        <div class="cat-track"><div class="cat-fill ${cls}" style="width:${Math.max(0, Math.min(100, s))}%"></div></div>
        <div class="cat-score">${esc(Math.round(s))}</div>
      </div>`;
  }).join('') : '<div class="muted small">Sin categorías.</div>';

  const s = audit.signals || {};
  const sigItems = [
    { label: 'CTA detectados', value: s.ctas ?? '-' },
    { label: 'Formularios', value: s.forms ?? '-' },
    { label: 'Tracking', value: (s.tracking && s.tracking.length) ? s.tracking.length + ' tool(s)' : 'Ninguno' },
    { label: 'Redes enlazadas', value: (s.social && s.social.length) ? s.social.length : '0' },
    { label: 'HTTPS', value: s.https ? 'Sí' : 'No' },
    { label: 'Velocidad', value: s.latency_s != null ? s.latency_s + ' s' : '-' },
  ];
  $('signalsGrid').innerHTML = sigItems.map(i => `
    <div class="signal"><div class="signal-label">${esc(i.label)}</div><div class="signal-value" title="${esc(fmt(i.value))}">${esc(fmt(i.value))}</div></div>
  `).join('');

  const notes = audit.notes || [];
  $('auditNotes').innerHTML = notes.map(n => `<div class="note-item">${esc(n)}</div>`).join('');
}

async function postFormOrJson(url) {
  const fd = new FormData();
  if (fileInput.files && fileInput.files[0]) {
    fd.append('file', fileInput.files[0]);
    return api(url, { method: 'POST', body: fd });
  }
  return api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) });
}

$('btnAudit').addEventListener('click', async () => {
  const url = $('urlInput').value.trim();
  if (!url) { setStatus(auditStatus, 'Ingresa una URL para analizar.', 'err'); return; }
  setStatus(auditStatus, 'Analizando la URL (esto puede tardar unos segundos)...', '');
  try {
    const { res, data } = await api('/api/audit-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url })
    });
    if (!res.ok || !data.ok) throw new Error(data.error || 'No se pudo analizar la URL');
    renderAudit(data.audit || {});
    if (data.recommendations) renderRecommendations(data.recommendations);
    if (data.campaign_texts) renderCampaigns(data.campaign_texts);
    setStatus(auditStatus, 'Diagnóstico generado y migrado a recomendaciones.', 'ok');
  } catch (e) {
    setStatus(auditStatus, e.message, 'err');
  }
});

$('btnLoad').addEventListener('click', async () => {
  setStatus(loadStatus, 'Cargando y validando...', '');
  try {
    const { res, data } = await postFormOrJson('/api/load');
    if (!res.ok || !data.ok) throw new Error(data.error || 'Error al cargar');
    renderKpis(data.summary);
    renderPreview(data.summary.preview || []);
    const issues = data.summary.issues || [];
    setStatus(loadStatus, issues.length ? `Cargado con observaciones: ${issues.join('; ')}` : 'Datos cargados y validados correctamente.', issues.length ? 'err' : 'ok');
  } catch (e) {
    setStatus(loadStatus, e.message, 'err');
  }
});

$('btnTrain').addEventListener('click', async () => {
  setStatus(trainStatus, 'Entrenando modelo transformer (puede tardar)...', '');
  metricsBox.textContent = 'Entrenando...';
  try {
    const { res, data } = await postFormOrJson('/api/train');
    if (!res.ok || !data.ok) throw new Error(data.error || 'Error de entrenamiento');
    metricsBox.textContent = JSON.stringify({ features: data.features, metrics: data.metrics }, null, 2);
    setStatus(trainStatus, 'Entrenamiento completado y artefactos guardados.', 'ok');
  } catch (e) {
    metricsBox.textContent = 'Error en entrenamiento.';
    setStatus(trainStatus, e.message, 'err');
  }
});

$('btnReport').addEventListener('click', async () => {
  setStatus(reportStatus, 'Generando informe...', '');
  try {
    const { res, data } = await postFormOrJson('/api/report');
    if (!res.ok || !data.ok) throw new Error(data.error || 'Error al generar informe');
    renderReport(data.report || {});
    renderRecommendations(data.recommendations || []);
    if (data.campaign_texts) renderCampaigns(data.campaign_texts);
    setStatus(reportStatus, 'Informe generado.', 'ok');
  } catch (e) {
    setStatus(reportStatus, e.message, 'err');
  }
});

$('btnCampaigns').addEventListener('click', async () => {
  setStatus(campaignStatus, 'Generando textos...', '');
  try {
    const { res, data } = await api('/api/campaign-texts', { method: 'POST' });
    if (!res.ok || !data.ok) throw new Error(data.error || 'No se pudieron generar textos');
    renderCampaigns(data.campaign_texts || []);
    setStatus(campaignStatus, 'Textos generados.', 'ok');
  } catch (e) {
    setStatus(campaignStatus, e.message, 'err');
  }
});

checkSession();
