// The answer formatter of the site (web/index.html). The model asks for "(date, p.X)"
// citations but also writes "f.10", "faqja 10" or several in one bracket, and sometimes
// answers in Markdown. formatAnswer turns that into safe HTML: paragraphs, lists,
// <strong>/<em>, and every citation that names a returned source handed to
// cite(index, date, page, text), which returns the design's own link markup.
(function () {
  const CITE = /(\d{4}-\d{2}-\d{2})\s*,\s*(?:p|f|faqja|faqe|page)\.?\s*(\d+)/g;

  function esc(s) {
    return s.replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  }

  function inline(line, sources, cite) {
    let html = esc(line)
      .replace(/\*\*(.+?)\*\*|__(.+?)__/g, (_, a, b) => `<strong>${a || b}</strong>`)
      .replace(/(^|[^\w*])\*(?!\s)([^*]+?)\*(?![\w*])/g, '$1<em>$2</em>')
      .replace(/\*+/g, '');
    return html.replace(/\(([^()]*)\)/g, (group, inner) => '(' + inner.replace(CITE, (whole, date, page) => {
      const i = sources.findIndex(s => s.date === date && Number(s.page) === Number(page));
      return i < 0 ? whole : cite(i, date, page, whole);
    }) + ')');
  }

  window.formatAnswer = function (text, sources, cite) {
    sources = Array.isArray(sources) ? sources : [];
    const blocks = [];
    let para = [], list = null;
    const flush = () => {
      if (para.length) blocks.push(`<p>${para.join('<br>')}</p>`);
      if (list) blocks.push(`<${list.tag}>${list.items.map(i => `<li>${i}</li>`).join('')}</${list.tag}>`);
      para = []; list = null;
    };
    for (const raw of String(text || '').split(/\r?\n/)) {
      const line = raw.trim();
      const item = line.match(/^(?:([-*•])|\d+[.)])\s+(.*)$/);
      if (!line) { flush(); continue; }
      if (item) {
        const tag = item[1] ? 'ul' : 'ol';
        if (para.length || (list && list.tag !== tag)) flush();
        list = list || {tag, items: []};
        list.items.push(inline(item[2], sources, cite));
        continue;
      }
      if (list) flush();
      const heading = line.match(/^#{1,6}\s+(.*)$/);
      if (heading) { flush(); blocks.push(`<p><strong>${inline(heading[1], sources, cite)}</strong></p>`); continue; }
      para.push(inline(line, sources, cite));
    }
    flush();
    return blocks.join('');
  };
})();
