/* Symptoscope UI: nav, symptom picker, library filter, report actions. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  window.lucide?.createIcons();

  const nav = $('#nav');
  const toggle = $('.nav-toggle');
  toggle?.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', nav.classList.toggle('open'));
  });

  document.addEventListener('submit', (e) => {
    const msg = e.target.dataset.confirm;
    if (msg && !window.confirm(msg)) e.preventDefault();
  });

  $('[data-print]')?.addEventListener('click', () => window.print());
  $$('[data-copy]').forEach((btn) => btn.addEventListener('click', async () => {
    const label = $('span', btn);
    try {
      await navigator.clipboard.writeText(btn.dataset.copy);
      label.textContent = 'Copied!';
    } catch {
      label.textContent = 'Copy failed';
    }
    setTimeout(() => { label.textContent = 'Copy link'; }, 1800);
  }));

  const predictForm = $('[data-predict]');
  if (predictForm) initPredict(predictForm);
  const libraryGrid = $('[data-filter-grid]');
  if (libraryGrid) initLibrary(libraryGrid);

  function initPredict(form) {
    const boxes = $$('input[name=symptoms]', form);
    const byKey = Object.fromEntries(boxes.map((b) => [b.value, b]));
    const tray = $('[data-tray]', form);
    const count = $('[data-count]', form);
    const search = $('[data-search]', form);
    const noMatch = $('[data-nomatch]', form);
    const panel = $('[data-narrow]', form);
    const remaining = $('[data-remaining]', form);
    const total = $('[data-total]', form);
    const bar = $('[data-remaining-bar]', form);
    const candidates = $('[data-candidates]', form);
    const suggestions = $('[data-suggestions]', form);
    let seq = 0;
    let timer;

    const selected = () => boxes.filter((b) => b.checked);
    const hint = (text) => {
      const span = document.createElement('span');
      span.className = 'dim';
      span.style.fontSize = '13px';
      span.textContent = text;
      return span;
    };

    function renderTray() {
      tray.replaceChildren(...selected().map((box) => {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'chip';
        chip.textContent = box.dataset.label;
        chip.setAttribute('aria-label', `Remove ${box.dataset.label}`);
        chip.addEventListener('click', () => { box.checked = false; update(); });
        return chip;
      }));
      count.textContent = selected().length;
    }

    async function refresh() {
      const id = ++seq;
      const chosen = selected();
      panel.classList.add('loading');
      try {
        const query = new URLSearchParams(chosen.map((b) => ['s', b.value]));
        const res = await fetch(`${form.dataset.suggestUrl}?${query}`);
        const d = await res.json();
        if (id !== seq) return; // a newer request superseded this one
        remaining.textContent = d.remaining;
        total.textContent = d.total;
        bar.style.width = `${(d.remaining / d.total) * 100}%`;
        candidates.textContent = !chosen.length ? ''
          : d.remaining === 0 ? 'No recorded profile has all of these together. The models will still rank the closest matches.'
            : d.remaining <= 6 ? d.candidates.join(' · ') : '';
        const chips = chosen.length ? d.suggestions.map((s) => {
          const chip = document.createElement('button');
          chip.type = 'button';
          chip.className = 'chip chip-add';
          chip.textContent = s.name;
          chip.addEventListener('click', () => { byKey[s.key].checked = true; update(); });
          return chip;
        }) : [];
        suggestions.replaceChildren(...(chips.length ? chips
          : [hint(chosen.length ? 'No further co-occurring symptoms.' : 'Pick a symptom to get suggestions.')]));
      } catch {
        /* suggestions are a nicety; the form works without them */
      } finally {
        if (id === seq) panel.classList.remove('loading');
      }
    }

    function update() {
      renderTray();
      tray.style.borderColor = '';
      clearTimeout(timer);
      timer = setTimeout(refresh, 150);
    }

    function filter() {
      const q = search.value.trim().toLowerCase();
      let shown = 0;
      boxes.forEach((b) => {
        const chip = b.closest('.chip');
        const hit = !q || chip.dataset.name.includes(q);
        chip.classList.toggle('is-hidden', !hit);
        shown += hit;
      });
      noMatch.hidden = shown > 0;
    }

    boxes.forEach((b) => b.addEventListener('change', update));
    search.addEventListener('input', filter);
    search.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      e.preventDefault(); // Enter in search must not submit the form
      const visible = boxes.filter((b) => !b.closest('.chip').classList.contains('is-hidden'));
      if (visible.length === 1) {
        visible[0].checked = !visible[0].checked;
        search.value = '';
        filter();
        update();
      }
    });
    form.addEventListener('submit', (e) => {
      if (selected().length) return;
      e.preventDefault();
      tray.dataset.empty = 'Pick at least one symptom first.';
      tray.style.borderColor = 'var(--critical)';
      tray.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
    update();
  }

  function initLibrary(grid) {
    const cards = $$('[data-cat]', grid);
    const search = $('[data-filter-search]');
    const buttons = $$('[data-filter-cat]');
    const counter = $('[data-filter-count]');
    const empty = $('[data-filter-empty]');
    let category = '';

    function apply() {
      const q = search.value.trim().toLowerCase();
      let shown = 0;
      cards.forEach((card) => {
        const hit = (!category || card.dataset.cat === category) && (!q || card.dataset.name.includes(q));
        card.hidden = !hit;
        shown += hit;
      });
      counter.textContent = `Showing ${shown} of ${cards.length}`;
      empty.hidden = shown > 0;
    }

    search.addEventListener('input', apply);
    buttons.forEach((btn) => btn.addEventListener('click', () => {
      category = btn.dataset.filterCat;
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      apply();
    }));
  }
})();
