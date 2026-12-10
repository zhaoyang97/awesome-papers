(() => {
  const dialog = document.querySelector('#quick-search');
  const toggle = document.querySelector('.quick-search-toggle');
  if (!dialog || !toggle) return;
  const script = document.currentScript;
  const index = new URL('quick-search.json', script.src);
  const site = new URL('../', index);
  toggle.hidden = false;
  const input = dialog.querySelector('input');
  const results = dialog.querySelector('ul');
  const status = dialog.querySelector('[role=status]');
  const zh = dialog.lang === 'zh';
  const normalize = value => value.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  let catalog, loading;

  function render() {
    const query = normalize(input.value);
    results.replaceChildren();
    if (!catalog) return;
    const terms = query.split(' ');
    const matches = query ? catalog.map(row => {
      const {aliases, title, formal, text} = row;
      const score = aliases.includes(query) || title === query || formal === query ? 0
        : aliases.some(alias => alias.startsWith(query)) || title.startsWith(query) ? 1
        : terms.every(term => title.includes(term) || formal.includes(term) || aliases.some(alias => alias.includes(term))) ? 2
        : terms.every(term => text.includes(term) || title.includes(term) || formal.includes(term)) ? 3 : -1;
      return {row, score};
    }).filter(({score}) => score >= 0).sort((a, b) => a.score - b.score) : [];
    status.textContent = !query ? '' : matches.length
      ? (zh ? matches.length + ' 条结果' : matches.length + ' results')
      : (zh ? '没找到匹配的论文' : 'No matching papers');
    for (const {row: {url, label}} of matches.slice(0, 8)) {
      const li = document.createElement('li');
      const a = document.createElement('a');
      a.href = new URL(url, site);
      a.textContent = label;
      li.append(a);
      results.append(li);
    }
  }

  function open() {
    dialog.showModal();
    input.focus();
    if (catalog) return render();
    status.textContent = zh ? '正在加载…' : 'Loading…';
    loading ||= fetch(index).then(response => {
      if (!response.ok) throw new Error('Search catalog unavailable');
      return response.json();
    }).then(rows => {
      catalog = rows.map(([url, label, aliases, formal, text]) => ({
        url, label, aliases: aliases.map(normalize), title: normalize(label), formal: normalize(formal), text: normalize(text),
      }));
      render();
    }).catch(() => {
      loading = null;
      status.textContent = zh ? '加载失败，请关闭后重试' : 'Could not load search. Close and try again.';
    });
  }

  toggle.addEventListener('click', open);
  input.addEventListener('input', render);
  dialog.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !event.isComposing) {
      event.preventDefault();
      event.stopPropagation();
      dialog.close();
    }
  }, true);
  input.addEventListener('keydown', event => {
    if (event.isComposing) return;
    const first = results.querySelector('a');
    if (event.key === 'Enter') first?.click();
    if (event.key === 'ArrowDown' && first) {
      event.preventDefault();
      first.focus();
    }
  });
  results.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  const initialQuery = new URLSearchParams(location.search).get('q');
  if (initialQuery) {
    input.value = initialQuery;
    open();
  }
})();
