const $ = id => document.getElementById(id);
const isTraining = location.pathname === '/training';
const commandIds = ['vx', 'vy', 'wz'];
const colors = { mint: '#68e5c5', lavender: '#ada2ff', gray: '#aebbd0', amber: '#f6bf74', rose: '#ff929e' };
const qualityLabels = { ok: '正常', warn: '注意', alarm: '告警' };
const simLabels = {
  idle: '未启动', starting: '启动中', stopped: '已结束', running: '运行中',
  paused: '已暂停', fallen: '已摔倒', error: '运行异常',
};
const stages = {
  collecting: '数据准备中', auditing: '数据审计', label_audit: '标签审计', training_mean: '训练均值网络',
  training_variance: '训练方差头', trained: '等待校准', calibrating: '不确定度校准',
  calibrated: '等待测试', evaluating: '独立测试', complete: '训练与测试完成', stopped: '已停止',
};

$('simulation').hidden = isTraining;
$('training').hidden = !isTraining;
if (isTraining) document.title = '训练与报告 · G1 足式里程计';
document.querySelector(`nav a[href="${isTraining ? '/training' : '/odometry'}"]`).setAttribute('aria-current', 'page');

let messageTimer;
function message(text) {
  const toast = $('message');
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => { toast.hidden = true; }, 4500);
}

async function request(path, options) {
  const response = await fetch(path, { cache: 'no-store', ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function post(path, body = {}) {
  return request(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
}

function setStatus(text, tone = '') {
  const status = $('status');
  if (status.textContent !== text) status.textContent = text;
  status.dataset.tone = tone;
}

let state = {};
let connected = false;
let busy = false;
let commandsForSession = null;
let streamSession = null;
let streamFailed = false;
let queuedCommand = Promise.resolve();
let commandRequestId = 0;
let lastSimError;

function updateButtons() {
  const inactive = ['idle', 'stopped', 'fallen', 'error'].includes(state.status);
  const moving = state.status === 'running' || state.status === 'paused';
  const blocked = busy || !connected;
  $('start').disabled = blocked || !inactive;
  $('stop').disabled = blocked || !state.session || state.status === 'stopped';
  $('pause').disabled = blocked || !moving;
  $('pause').textContent = state.status === 'paused' ? '继续' : '暂停';
  $('reset').disabled = blocked || !(moving || state.status === 'fallen');
  $('zero').disabled = blocked || !moving;
  $('commandControls').disabled = blocked || !moving;
}

function setCommands(values) {
  commandIds.forEach((id, i) => {
    $(id).value = values[i];
    $(`${id}Value`).textContent = Number($(id).value).toFixed(2);
  });
}

async function simAction(work) {
  if (busy) return;
  busy = true;
  updateButtons();
  try {
    await queuedCommand;
    await work();
    await refreshState();
  } catch (error) {
    message(error.message);
  } finally {
    busy = false;
    updateButtons();
  }
}

$('start').onclick = () => simAction(async () => {
  await post('/api/sim/start');
  setCommands([0, 0, 0]);
});
$('stop').onclick = () => simAction(() => post('/api/sim/stop'));
$('pause').onclick = () => simAction(() => post('/api/sim/control', { paused: state.status !== 'paused' }));
$('reset').onclick = () => simAction(() => post('/api/sim/control', { reset: true }));
$('zero').onclick = () => simAction(async () => {
  await post('/api/sim/control', { command: [0, 0, 0] });
  setCommands([0, 0, 0]);
});
for (const id of commandIds) {
  const input = $(id);
  input.oninput = () => { $(`${id}Value`).textContent = Number(input.value).toFixed(2); };
  input.onchange = () => {
    const requestId = ++commandRequestId;
    const command = commandIds.map(key => Number($(key).value));
    queuedCommand = queuedCommand
      .then(() => post('/api/sim/control', { command }))
      .catch(error => {
        message(error.message);
        if (requestId === commandRequestId) commandsForSession = null;
      });
  };
}

function toggleFocus() {
  const focused = document.documentElement.classList.toggle('focus-view');
  $('hudToggle').textContent = focused ? '返回控制台' : '专注画面';
  $('hudToggle').setAttribute('aria-pressed', String(focused));
}
$('hudToggle').onclick = toggleFocus;
addEventListener('keydown', event => {
  if (!isTraining && event.key.toLowerCase() === 'h' && !event.repeat
      && !event.ctrlKey && !event.metaKey && !event.altKey && !event.target.matches('input, textarea, [contenteditable]')) {
    toggleFocus();
  }
});

const frame = $('frame');
frame.onload = () => {
  if (!streamSession || !frame.naturalWidth) return;
  frame.hidden = false;
  streamFailed = false;
  updateVideoNotice();
};
frame.onerror = () => {
  streamFailed = true;
  frame.hidden = true;
  updateVideoNotice();
};

function updateVideoNotice() {
  const live = !frame.hidden;
  $('videoStatus').textContent = live ? 'MuJoCo · 实时' : 'MuJoCo · 预览';
  $('videoStatus').dataset.live = String(live);
  const notes = {
    idle: '启动仿真后可调节步行和转向',
    starting: '正在启动仿真…', running: '正在接收画面…',
    stopped: '仿真已结束', paused: '仿真暂停',
    fallen: '机器人已摔倒，可重置仿真', error: '仿真运行异常',
  };
  const note = !connected ? '服务连接已断开'
    : streamSession && streamFailed ? '画面连接已断开，正在重连…'
    : live && state.status === 'running' ? '' : notes[state.status];
  $('videoNote').textContent = note || '';
  $('videoNote').hidden = !note;
}

function updateStream() {
  const next = ['starting', 'running', 'paused', 'fallen'].includes(state.status) ? state.session : null;
  if (next !== streamSession || (next && streamFailed)) {
    streamSession = next;
    frame.hidden = true;
    streamFailed = false;
    if (next) frame.src = `/api/stream?s=${encodeURIComponent(next)}&t=${Date.now()}`;
    else frame.removeAttribute('src');
  }
  updateVideoNotice();
}

const axesColor = '#92a4bb';
const gridColor = '#25354a';
function plot(canvas, series, { xy = false, circle, duration = 15 } = {}) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w < 115 || h < 95) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.round(w * ratio);
  const height = Math.round(h * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  canvas.nextElementSibling.hidden = series.some(line => line.points.length);

  const left = 49, right = w - 21, top = 16, bottom = h - 30;
  const pw = right - left, ph = bottom - top;
  const points = series.flatMap(line => line.points);
  if (circle) points.push([circle.x - circle.r, circle.y - circle.r], [circle.x + circle.r, circle.y + circle.r]);
  let x0 = 0, x1 = 0, y0 = 0, y1 = 0;
  for (const [x, y] of points) {
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  let dx, dy;
  if (xy) {
    const scale = 1.17 * Math.max((x1 - x0) / pw, (y1 - y0) / ph, 0.8 / Math.min(pw, ph));
    dx = scale * pw;
    dy = scale * ph;
    x0 = (x0 + x1 - dx) / 2;
    y0 = (y0 + y1 - dy) / 2;
  } else {
    dx = duration;
    x0 = Math.max(0, x1 - duration);
    dy = 1.16 * Math.max(y1 - y0, .05);
    y0 = (y0 + y1 - dy) / 2;
  }
  const X = x => left + (x - x0) * pw / dx;
  const Y = y => bottom - (y - y0) * ph / dy;
  const label = (value, places) => Number(value.toFixed(places)).toString();

  ctx.font = '11px monospace';
  ctx.fillStyle = axesColor;
  ctx.lineWidth = 1;
  ctx.strokeStyle = gridColor;
  const columns = w < 360 ? 4 : 5;
  for (let i = 0; i <= columns; i++) {
    const x = left + pw * i / columns;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(label(x0 + dx * i / columns, xy ? 2 : 1), x, bottom + 18);
  }
  for (let i = 0; i <= 4; i++) {
    const y = bottom - ph * i / 4;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(label(y0 + dy * i / 4, 2), left - 7, y + 4);
  }
  ctx.textAlign = 'right';
  ctx.fillText(xy ? 'x' : 's', w - 5, h - 3);
  if (xy) {
    ctx.textAlign = 'left';
    ctx.fillText('y', 8, 13);
  }

  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, pw, ph); ctx.clip();
  if (circle) {
    ctx.strokeStyle = colors.amber;
    ctx.fillStyle = '#f6bf7428';
    ctx.beginPath(); ctx.arc(X(circle.x), Y(circle.y), circle.r * pw / dx, 0, 2 * Math.PI);
    ctx.fill(); ctx.stroke();
  }
  ctx.lineJoin = 'round';
  for (const line of series) {
    if (!line.points.length) continue;
    ctx.strokeStyle = line.color;
    ctx.lineWidth = line.dash ? 1.5 : 2;
    ctx.setLineDash(line.dash || []);
    ctx.beginPath();
    line.points.forEach(([x, y], i) => {
      if (i) ctx.lineTo(X(x), Y(y));
      else ctx.moveTo(X(x), Y(y));
    });
    ctx.stroke();
    if (xy) {
      const [x, y] = line.points.at(-1);
      ctx.fillStyle = line.color;
      ctx.beginPath(); ctx.arc(X(x), Y(y), line.dash ? 3 : 4, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.restore();
  ctx.setLineDash([]);
}

const positionError = row => Math.hypot(row.pose[0] - row.truth[0], row.pose[1] - row.truth[1]);
const hasSigma = row => Number.isFinite(row.sigma_xy);
function drawPlots() {
  const rows = state.samples || [];
  const last = rows.at(-1);
  const trackPoint = row => [row.truth[0], row.truth[1], row.pose[0], row.pose[1]];
  const track = last ? (state.track || rows.map(trackPoint)).concat([trackPoint(last)]) : [];
  const circle = last && hasSigma(last) ? { x: last.pose[0], y: last.pose[1], r: 2 * last.sigma_xy } : null;
  plot($('trajectory'), [
    { color: colors.gray, dash: [4, 3], points: track.map(([x, y]) => [x, y]) },
    { color: colors.mint, points: track.map(([, , x, y]) => [x, y]) },
  ], { xy: true, circle });
  plot($('curves'), [
    { color: colors.mint, points: rows.map(row => [row.t, row.velocity[0]]) },
    { color: colors.lavender, points: rows.map(row => [row.t, row.velocity[1]]) },
  ]);
  plot($('errorCurve'), [
    { color: colors.rose, points: rows.map(row => [row.t, positionError(row)]) },
    { color: colors.amber, points: rows.filter(hasSigma).map(row => [row.t, 2 * row.sigma_xy]) },
  ]);
}

function renderSimulation() {
  const status = state.status;
  const tone = status === 'running' ? 'good' : ['starting', 'paused'].includes(status) ? 'warn'
    : ['error', 'fallen'].includes(status) ? 'bad' : '';
  setStatus(simLabels[status] || '就绪', tone);
  $('status').title = state.error || '';
  if (status === 'error' && state.error && state.error !== lastSimError) message(state.error);
  lastSimError = state.error;
  if (Array.isArray(state.command) && state.session !== commandsForSession) {
    commandsForSession = state.session;
    setCommands(state.command);
  }
  const row = state.samples?.at(-1);
  $('xy').textContent = row ? `${(positionError(row) * 100).toFixed(1)} cm` : '—';
  $('sigma').textContent = row && hasSigma(row) ? `${(row.sigma_xy * 100).toFixed(1)} cm` : '—';
  $('quality').textContent = qualityLabels[row?.quality] || '—';
  $('quality').className = row?.quality || '';
  $('time').textContent = row ? `${row.t.toFixed(1)} s` : '—';
  $('headingReference').textContent = state.heading_reference || '仿真采用理想 IMU 航向。';
  updateButtons();
  updateStream();
  drawPlots();
}

if (!isTraining) {
  const observer = new ResizeObserver(drawPlots);
  document.querySelectorAll('.plot').forEach(plotArea => observer.observe(plotArea));
}

function renderTraining() {
  setStatus('服务已连接', 'good');
  const data = state.data || {};
  const pipeline = state.pipeline || {};
  $('dataCount').textContent = data.total ? `${data.done} / ${data.total}` : '等待数据';
  $('dataBar').max = data.total || 1;
  $('dataBar').value = data.done || 0;
  $('trainStage').textContent = stages[pipeline.status] || pipeline.status || '等待流程';
  $('epoch').textContent = pipeline.epoch
    ? `窗口 ${pipeline.window} · 种子 ${pipeline.seed} · Epoch ${pipeline.epoch} / ${pipeline.epochs}` : '';
  $('record').textContent = pipeline.record ? JSON.stringify(pipeline.record, null, 2) : '当前没有正在训练的网络';
  $('models').textContent = state.released ? '已发布' : '未发布';
}

function trainingAction(id, work) {
  $(id).onclick = async () => {
    $('resume').disabled = $('stopTrain').disabled = true;
    try { message(await work()); }
    catch (error) { message(error.message); }
    finally { $('resume').disabled = $('stopTrain').disabled = false; }
  };
}
trainingAction('resume', async () => (await post('/api/training/start')).message || '流程已启动');
trainingAction('stopTrain', async () => {
  await post('/api/training/stop');
  return '流程已停止，可恢复';
});

let stateRequestId = 0;
async function refreshState() {
  const id = ++stateRequestId;
  try {
    const received = await request('/api/state', { signal: AbortSignal.timeout(4000) });
    if (id !== stateRequestId) return;
    state = received;
    connected = true;
    if (isTraining) renderTraining();
    else renderSimulation();
  } catch {
    if (id !== stateRequestId) return;
    connected = false;
    setStatus('连接已断开', 'bad');
    if (!isTraining) {
      updateButtons();
      updateVideoNotice();
    }
  }
}

async function poll() {
  await refreshState();
  setTimeout(poll, 500);
}

function element(tag, text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return node;
}

function reportTable(label, headers, rows) {
  const table = element('table');
  const head = table.createTHead().insertRow();
  for (const header of headers) {
    const cell = element('th', header);
    cell.scope = 'col';
    head.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
  const wrap = element('div');
  wrap.className = 'table-scroll';
  wrap.tabIndex = 0;
  wrap.setAttribute('role', 'region');
  wrap.setAttribute('aria-label', label);
  wrap.append(table);
  return wrap;
}

function reportSection(title, ...contents) {
  const section = element('section');
  section.className = 'report-section';
  section.append(element('h3', title), ...contents);
  return section;
}
const fixed = (value, digits) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const cm = value => Number.isFinite(value) ? (100 * value).toFixed(2) : '—';
const pct = value => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : '—';

function showReport(report) {
  if (!report.datasets) {
    $('modelHash').textContent = '三种子集成';
    $('report').replaceChildren(element('p', '当前部署模型没有对应的独立测试报告。'));
    return;
  }

  const datasets = Object.entries(report.datasets);
  const calibration = report.calibration || {};
  const detection = report.detection || {};
  $('modelHash').textContent = report.sha256 ? `SHA256 ${report.sha256.slice(0, 12)} · 三种子集成` : '三种子集成';
  const sections = [
    element('p', '终点误差与 ATE 对照仿真中的骨盆位置，仅做初始对齐。航向来自理想仿真 IMU。'),
    reportSection('轨迹精度', reportTable('轨迹精度',
      ['测试集', '轨迹／跌倒', '终点均值 (cm)', '终点 P95 (cm)', 'ATE (cm)', '5 m RPE (cm)', '无滞后补偿 (cm)'],
      datasets.map(([name, row]) => [
        name, `${row.episodes} / ${row.fell}`, cm(row.endpoint_xy_m?.mean), cm(row.endpoint_xy_m?.p95),
        cm(row.ate_xy_m?.mean), cm(row.rpe_5m), cm(row.no_lag_endpoint_mean_m),
      ]))),
    reportSection('不确定度',
      reportTable('不确定度',
        ['测试集', '速度 1σ 覆盖', '速度 2σ 覆盖', '位姿 2σ 覆盖', '位姿 NEES 均值', 'warn+alarm 帧'],
        datasets.map(([name, row]) => [
          name, pct(row.coverage_1sigma), pct(row.coverage_2sigma), pct(row.pose_coverage_2sigma),
          fixed(row.pose_nees_mean, 2), pct(row.warn_or_alarm),
        ])),
      element('p', `验证集校准 · 偶然 ×${fixed(calibration.aleatoric_scale, 3)} · 种子间 ×${fixed(calibration.epistemic_scale, 3)} · 相关时间 ${fixed(calibration.correlation_time_s, 3)} s · 偏置占比 ${fixed(calibration.bias_fraction, 3)} · 位姿缩放 ${fixed(calibration.pose_scale, 3)}`),
      element('p', `异常检出 AUROC · 分布外与分布内 ${fixed(detection.auroc_ood_vs_iid, 3)} · 高误差轨迹 ${fixed(detection.auroc_high_error_episodes, 3)}。参考值：位姿 NEES 均值 2，位姿 2σ 覆盖目标 ≥ 90%。`)),
  ];
  if (report.online) {
    sections.push(reportSection('90 秒在线回归', reportTable('90 秒在线回归',
      ['场景', '跌倒', '终点 (cm)', '终点 1σ (cm)', '终点 NEES', 'warn+alarm'],
      Object.entries(report.online).map(([name, row]) => [
        name, row.fell ? '是' : '否', cm(row.endpoint_xy_m), cm(row.endpoint_sigma_xy_m),
        fixed(row.endpoint_nees, 2), pct(row.quality?.warn + row.quality?.alarm),
      ]))));
  }
  $('report').replaceChildren(...sections);
}

let previousReport;
async function pollReport() {
  try {
    const report = await request('/api/reports', { signal: AbortSignal.timeout(4000) });
    const contents = JSON.stringify(report);
    if (contents !== previousReport) {
      showReport(report);
      previousReport = contents;
    }
  } catch {
    if (!previousReport) $('report').replaceChildren(element('p', '测试报告暂时无法读取，稍后会自动重试。'));
  }
  setTimeout(pollReport, 15000);
}

poll();
if (isTraining) pollReport();
