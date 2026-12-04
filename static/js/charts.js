/* Charts for Model Lab and Data Explorer. Palette validated for CVD separation on the dark surface. */
(() => {
  'use strict';
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  // Colour follows the model, never its rank.
  const COLORS = {
    Ensemble: v('--s-ens'), RandomForest: v('--s-rf'), SVM: v('--s-svm'),
    KNN: v('--s-knn'), NaiveBayes: v('--s-nb'), DecisionTree: v('--s-dt'),
  };
  const GRID = 'rgba(140, 200, 215, .08)';
  const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;

  Chart.defaults.color = v('--text-2');
  Chart.defaults.borderColor = GRID;
  Chart.defaults.font.family = "'Hanken Grotesk', system-ui, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.plugins.legend.display = false;
  Object.assign(Chart.defaults.plugins.tooltip, {
    backgroundColor: '#0a1620', borderColor: 'rgba(140, 200, 215, .22)', borderWidth: 1,
    padding: 10, cornerRadius: 10, titleColor: v('--text'), bodyColor: v('--text-2'),
    usePointStyle: true, boxPadding: 4,
  });
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) Chart.defaults.animation = false;

  const tip = document.getElementById('tip');
  const read = (id) => {
    const el = document.getElementById(id);
    return el ? JSON.parse(el.textContent) : null;
  };

  function bars(canvas, labels, values, { horizontal = true, fmt = (x) => x, xTitle, yTitle } = {}) {
    const valueAxis = { grid: { color: GRID }, border: { display: false }, ticks: { callback: fmt }, beginAtZero: true };
    const catAxis = { grid: { display: false }, ticks: { color: v('--text'), autoSkip: false } };
    if (xTitle) (horizontal ? valueAxis : catAxis).title = { display: true, text: xTitle };
    if (yTitle) (horizontal ? catAxis : valueAxis).title = { display: true, text: yTitle };
    return new Chart(canvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          data: values, backgroundColor: v('--s-ens'), hoverBackgroundColor: '#6aabf1',
          borderRadius: 4, borderSkipped: 'start', barPercentage: 0.78, categoryPercentage: 0.92,
        }],
      },
      options: {
        indexAxis: horizontal ? 'y' : 'x',
        maintainAspectRatio: false,
        scales: horizontal ? { x: valueAxis, y: catAxis } : { x: catAxis, y: valueAxis },
        plugins: { tooltip: { callbacks: { label: (c) => ` ${fmt(c.raw)}` } } },
      },
    });
  }

  function placeTip(e, lines) {
    tip.replaceChildren(...lines.map(([text, strong]) => {
      const div = document.createElement('div');
      div.textContent = text;
      if (strong) div.style.color = v('--text');
      return div;
    }));
    tip.classList.add('on');
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 10)}px`;
    tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 10)}px`;
  }

  /* ---------------- Model Lab ---------------- */
  const lab = read('lab-data');
  if (lab) {
    const series = lab.series;
    let metric = 'top1';
    const robust = new Chart(document.getElementById('robust'), {
      type: 'line',
      data: {
        labels: lab.keep_levels.map((k) => `${Math.round(k * 100)}%`),
        datasets: series.map((s) => ({
          label: s.label, data: s[metric], borderColor: COLORS[s.key], backgroundColor: COLORS[s.key],
          borderWidth: 2, pointRadius: 4, pointHoverRadius: 6, pointBorderColor: v('--surface'), pointBorderWidth: 2,
          tension: 0.25,
        })),
      },
      options: {
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          y: { min: 0, max: 1, grid: { color: GRID }, border: { display: false },
               ticks: { callback: (x) => `${Math.round(x * 100)}%` }, title: { display: true, text: 'Accuracy' } },
          x: { grid: { display: false }, title: { display: true, text: 'Share of symptoms the patient reported' } },
        },
        plugins: {
          tooltip: {
            itemSort: (a, b) => b.raw - a.raw,
            callbacks: { title: (items) => `${items[0].label} of symptoms reported`, label: (c) => ` ${c.dataset.label}: ${pct(c.raw)}` },
          },
        },
      },
    });

    const legend = document.querySelector('[data-legend]');
    legend.replaceChildren(...series.map((s) => {
      const item = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.style.background = COLORS[s.key];
      item.append(swatch, s.label);
      return item;
    }));

    const metricButtons = document.querySelectorAll('[data-metric]');
    metricButtons.forEach((btn) => btn.addEventListener('click', () => {
      metric = btn.dataset.metric;
      metricButtons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      robust.data.datasets.forEach((ds, i) => { ds.data = series[i][metric]; });
      robust.update();
    }));

    bars(document.getElementById('importance'), lab.importance.map((r) => r[0]), lab.importance.map((r) => r[1]),
      { fmt: (x) => Number(x).toFixed(3), xTitle: 'Gini importance' });

    // Confusion heatmap: a 41×41 grid is clearer drawn directly than through a chart library.
    const canvas = document.getElementById('confusion');
    const picker = document.querySelector('[data-cm-model]');
    const errorsOnly = document.querySelector('[data-errors-only]');
    const names = lab.classes;
    const n = names.length;
    const CELL = 14;
    const LEFT = 210;
    const TOP = 6;
    const W = LEFT + n * CELL + 6;
    const H = TOP + n * CELL + 30;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    // Sequential single-hue ramp (blue), near-surface → light.
    const LO = [30, 78, 140];
    const HI = [204, 227, 253];
    const ramp = (t) => `rgb(${LO.map((c, i) => Math.round(c + (HI[i] - c) * t)).join(',')})`;

    function drawHeat() {
      const m = lab.confusion[picker.value];
      const hideDiag = errorsOnly.checked;
      let max = 1;
      m.forEach((row, i) => row.forEach((x, j) => { if (!(hideDiag && i === j)) max = Math.max(max, x); }));
      ctx.clearRect(0, 0, W, H);
      ctx.font = "11px 'Hanken Grotesk', system-ui, sans-serif";
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      names.forEach((name, i) => {
        ctx.fillStyle = v('--text-2');
        ctx.fillText(name.length > 32 ? `${name.slice(0, 31)}…` : name, LEFT - 10, TOP + i * CELL + CELL / 2);
        m[i].forEach((x, j) => {
          const empty = x === 0 || (hideDiag && i === j);
          ctx.fillStyle = empty ? (i === j ? 'rgba(62, 224, 196, .07)' : 'rgba(140, 200, 215, .035)') : ramp(x / max);
          ctx.fillRect(LEFT + j * CELL, TOP + i * CELL, CELL - 2, CELL - 2);
        });
      });
      ctx.textAlign = 'center';
      ctx.fillStyle = v('--text-3');
      ctx.fillText('Predicted disease →   (rows: true disease)', LEFT + (n * CELL) / 2, TOP + n * CELL + 18);
    }

    canvas.addEventListener('mousemove', (e) => {
      const r = canvas.getBoundingClientRect();
      const j = Math.floor(((e.clientX - r.left) * (W / r.width) - LEFT) / CELL);
      const i = Math.floor(((e.clientY - r.top) * (H / r.height) - TOP) / CELL);
      if (i < 0 || j < 0 || i >= n || j >= n) { tip.classList.remove('on'); return; }
      const count = lab.confusion[picker.value][i][j];
      placeTip(e, [
        [`True: ${names[i]}`, true],
        [`Predicted: ${names[j]}`, true],
        [`${count} profile${count === 1 ? '' : 's'}${i === j ? ' · correct' : ''}`],
      ]);
    });
    canvas.addEventListener('mouseleave', () => tip.classList.remove('on'));
    picker.addEventListener('change', () => {
      document.querySelectorAll('[data-pairs]').forEach((ol) => { ol.hidden = ol.dataset.pairs !== picker.value; });
      drawHeat();
    });
    errorsOnly.addEventListener('change', drawHeat);
    drawHeat();
    document.fonts?.ready.then(drawHeat);
  }

  /* ---------------- Data Explorer ---------------- */
  const data = read('data-data');
  if (data) {
    const hist = Object.entries(data.hist);
    bars(document.getElementById('hist'), hist.map((h) => h[0]), hist.map((h) => h[1]),
      { horizontal: false, xTitle: 'Symptoms in profile', yTitle: 'Profiles' });
    bars(document.getElementById('topsym'), data.top_symptoms.map((r) => r[0]), data.top_symptoms.map((r) => r[1]),
      { xTitle: 'Unique profiles containing it' });
    bars(document.getElementById('profiles'), data.profiles.map((r) => r[0]), data.profiles.map((r) => r[1]),
      { xTitle: 'Unique profiles' });

    const select = document.querySelector('[data-lookup]');
    const out = document.querySelector('[data-lookup-out]');
    const showLookup = () => {
      const rows = data.lookup[select.value] || [];
      const head = document.createElement('p');
      head.className = 'dim';
      head.style.cssText = 'font-size:14px;margin-bottom:8px';
      head.textContent = `${rows.length} disease${rows.length === 1 ? '' : 's'} list "${select.options[select.selectedIndex].text}". Bar = share of that disease's profiles that include it.`;
      out.replaceChildren(head, ...rows.map(([name, share]) => {
        const row = document.createElement('div');
        row.className = 'bar-row';
        const link = document.createElement('a');
        link.className = 'name';
        link.style.color = 'var(--text)';
        link.href = `${out.dataset.base}${data.slugs[name]}/`;
        link.textContent = name;
        const bar = document.createElement('div');
        bar.className = 'bar';
        const fill = document.createElement('span');
        fill.style.width = `${share * 100}%`;
        bar.append(fill);
        const val = document.createElement('span');
        val.className = 'val';
        val.textContent = pct(share, 0);
        row.append(link, bar, val);
        return row;
      }));
    };
    select.addEventListener('change', showLookup);
    showLookup();
  }
})();
