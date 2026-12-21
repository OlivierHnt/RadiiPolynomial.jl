// How-to pages that go by pair: the same step for a sequence and for a linear operator.
// On such a page, a switch shows the sequence page, the operator page, or both side by side.
// Side by side, the other page is loaded in a frame and the sections with the same title are
// put at the same height. The two pages talk with `postMessage`, which also works from `file://`.
(function () {
  "use strict";

  var PAIRS = [ // [sequence page, operator page]
    ["sequences", "matrices"],
    ["norms", "opnorm"],
    ["infinite_sequence", "infinite_linear_operator"],
    ["product", "multiplication"]
  ];
  var KEY = "rp-howto-side-by-side";

  var m = location.pathname.match(/\/howto\/([a-z_]+)(\.html|\/(index\.html)?)$/);
  if (!m) return;
  var name = m[1], pair = null, isSeq = true;
  PAIRS.forEach(function (p) {
    if (p[0] === name) { pair = p; isSeq = true; }
    if (p[1] === name) { pair = p; isSeq = false; }
  });
  if (!pair) return;

  var embedded = window.self !== window.top && /[?&]rp-embed/.test(location.search);
  function url(page, embed) {
    return location.pathname.replace(/\/howto\/[a-z_]+(\.html|\/(index\.html)?)$/, "/howto/" + page + "$1") + (embed ? "?rp-embed" : "");
  }
  function stored() {
    if (/[?&]rp-both/.test(location.search)) return true; // a link can ask for both
    // side by side unless the reader chose one page, or the window is too narrow for two
    var wide = window.innerWidth >= 1300;
    try { var v = sessionStorage.getItem(KEY); return v === null ? wide : v === "1"; } catch (e) { return wide; }
  }
  function store(v) { try { sessionStorage.setItem(KEY, v ? "1" : "0"); } catch (e) {} }

  // the headings of a page and the height of the section under each
  function headings() {
    return Array.prototype.slice.call(document.querySelectorAll("#documenter-page h1, #documenter-page h2, #documenter-page h3"));
  }
  // "Choose the space" and "Choose the spaces" are the same section
  function title(h) { return h.tagName + ":" + h.textContent.trim().toLowerCase().replace(/s\b/g, ""); }
  // The heights are those of the page without the space added by `pad`: that space is
  // subtracted and not removed, so that measuring does not change the page.
  function measure() {
    var hs = headings();
    var top0 = hs.length ? hs[0].getBoundingClientRect().top : 0; // heights from the title
    var added = 0;
    return {
      titles: hs.map(title),
      tops: hs.map(function (h) {
        var top = h.getBoundingClientRect().top - top0 - added;
        added += parseFloat(h.style.paddingTop) || 0;
        return top;
      })
    };
  }
  function pad(pads) {
    headings().forEach(function (h, i) {
      var p = pads[i] ? Math.round(pads[i]) + "px" : "";
      if (h.style.paddingTop !== p) h.style.paddingTop = p;
    });
  }
  // The page keeps changing height after it is loaded (mathematics, fonts, line numbers of the
  // code, a block that is unfolded): `f` is called again each time, at most every 100 ms.
  function watch(el, f) {
    var timer = null;
    function later() { clearTimeout(timer); timer = setTimeout(f, 100); }
    if (window.ResizeObserver) new ResizeObserver(later).observe(el);
    window.addEventListener("resize", later);
    window.addEventListener("load", function () { setTimeout(f, 300); setTimeout(f, 1500); });
  }

  // The theme is a choice kept in `localStorage`, which a frame opened from `file://` cannot
  // read: the page gives its theme to the page in the frame.
  function themeLinks() { return Array.prototype.slice.call(document.querySelectorAll("link[data-theme-name]")); }
  function getTheme() {
    var on = themeLinks().filter(function (l) { return l.sheet && !l.sheet.disabled; })[0];
    return on ? on.getAttribute("data-theme-name") : null;
  }
  function setTheme(theme) {
    var found = false, primary = false;
    themeLinks().forEach(function (l) {
      if (l.getAttribute("data-theme-name") === theme) { found = true; primary = l.hasAttribute("data-theme-primary"); }
    });
    if (!found) return;
    themeLinks().forEach(function (l) { if (l.sheet) l.sheet.disabled = l.getAttribute("data-theme-name") !== theme; });
    document.documentElement.className = (primary ? "" : "theme--" + theme + " ") + "rp-embed";
  }

  if (embedded) {
    document.documentElement.classList.add("rp-embed");
    var asked = location.search.match(/[?&]rp-theme=([a-z-]+)/);
    if (asked) setTheme(asked[1]);
    var base = document.createElement("base");
    base.target = "_top";
    document.head.appendChild(base);
    var report = function () {
      var page = document.getElementById("documenter-page");
      if (page) parent.postMessage({ rp: "measure", data: measure() }, "*");
    };
    window.addEventListener("message", function (e) {
      if (!e.data) return;
      if (e.data.rp === "pad") {
        pad(e.data.pads);
        parent.postMessage({ rp: "height", height: document.getElementById("documenter-page").scrollHeight }, "*");
      }
      if (e.data.rp === "report") report();
      if (e.data.rp === "theme") { setTheme(e.data.theme); setTimeout(report, 100); }
    });
    function ready() { watch(document.getElementById("documenter-page"), report); report(); }
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready); else ready();
    return;
  }

  function start() {
    var page = document.getElementById("documenter-page");
    if (!page) return;

    // The menu has one entry per pair, which links to the sequence page; the operator page is
    // hidden from the menu (`hide` in `make.jl`) and Documenter adds it back while it is open.
    // On the operator page, keep that entry alone, under the name of the pair.
    if (!isSeq) {
      var active = document.querySelector(".docs-menu li.is-active > a.tocitem");
      Array.prototype.forEach.call(document.querySelectorAll(".docs-menu a.tocitem"), function (a) {
        if (active && a !== active && a.pathname === url(pair[0])) {
          active.textContent = a.textContent;
          a.parentNode.parentNode.removeChild(a.parentNode);
        }
      });
    }

    var bar = document.createElement("div");
    bar.className = "rp-pair-switch";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Object");
    function item(label, href, current) {
      var a = document.createElement(href ? "a" : "button");
      a.textContent = label;
      if (href) a.href = href; else a.type = "button";
      a.setAttribute("aria-pressed", String(current));
      bar.appendChild(a);
      return a;
    }
    var bb = item("Side by side", null, false);
    var bs = item("Sequence", url(pair[0]), false);
    var bo = item("Operator", url(pair[1]), false);
    (isSeq ? bs : bo).className = "rp-current"; // shown as chosen where the window is too narrow for two pages
    page.insertBefore(bar, page.firstChild);

    var own = document.createElement("div");
    own.className = "rp-pane " + (isSeq ? "rp-pane-seq" : "rp-pane-op");
    while (bar.nextSibling) own.appendChild(bar.nextSibling);
    page.appendChild(own);

    var other = null, frame = null;
    function align(theirs) {
      var mine = measure();
      // sections with the same title, in the same order, start at the same height
      var padsMine = mine.titles.map(function () { return 0; });
      var padsTheirs = theirs.titles.map(function () { return 0; });
      var j0 = 0, shiftMine = 0, shiftTheirs = 0;
      mine.titles.forEach(function (t, i) {
        if (i === 0) return; // the two h1 are both at the top
        var j = theirs.titles.indexOf(t, j0);
        if (t.slice(0, 2) === "H1" || j < 0) return;
        j0 = j + 1;
        var a = mine.tops[i] + shiftMine, b = theirs.tops[j] + shiftTheirs;
        if (a < b) { padsMine[i] = b - a; shiftMine += b - a; }
        else if (b < a) { padsTheirs[j] = a - b; shiftTheirs += a - b; }
      });
      pad(padsMine);
      frame.contentWindow.postMessage({ rp: "pad", pads: padsTheirs }, "*");
    }
    window.addEventListener("message", function (e) {
      if (!frame || e.source !== frame.contentWindow || !e.data) return;
      if (e.data.rp === "measure") align(e.data.data);
      if (e.data.rp === "height") frame.style.height = (e.data.height + 16) + "px";
    });
    watch(own, function () {
      if (frame && frame.contentWindow && mode) frame.contentWindow.postMessage({ rp: "report" }, "*");
    });

    // changing the theme rewrites the classes of the page: put ours back and tell the frame
    var mode = false;
    new MutationObserver(function () {
      if (mode && !document.documentElement.classList.contains("rp-side-by-side")) document.documentElement.classList.add("rp-side-by-side");
      if (frame && frame.contentWindow) frame.contentWindow.postMessage({ rp: "theme", theme: getTheme() }, "*");
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    function show(both) {
      mode = both;
      document.documentElement.classList.toggle("rp-side-by-side", both);
      bs.setAttribute("aria-pressed", String(!both && isSeq));
      bo.setAttribute("aria-pressed", String(!both && !isSeq));
      bb.setAttribute("aria-pressed", String(both));
      if (both && !other) {
        other = document.createElement("div");
        other.className = "rp-pane " + (isSeq ? "rp-pane-op" : "rp-pane-seq");
        frame = document.createElement("iframe");
        frame.title = isSeq ? "Operator page" : "Sequence page";
        frame.setAttribute("scrolling", "no"); // the frame is as high as its page: the window scrolls
        frame.src = url(isSeq ? pair[1] : pair[0], true) + "&rp-theme=" + (getTheme() || "");
        frame.addEventListener("load", function () {
          setTimeout(function () { frame.contentWindow.postMessage({ rp: "report" }, "*"); }, 1000);
        });
        other.appendChild(frame);
        if (isSeq) page.appendChild(other); else page.insertBefore(other, own);
      }
      if (other) other.hidden = !both;
      if (!both) pad([]);
      else if (frame.contentWindow) frame.contentWindow.postMessage({ rp: "report" }, "*");
    }
    bb.addEventListener("click", function () { store(true); show(true); });
    // the two other buttons leave "Side by side"; the one of the current page does not reload it
    (isSeq ? bs : bo).addEventListener("click", function (e) { e.preventDefault(); store(false); show(false); });
    (isSeq ? bo : bs).addEventListener("click", function () { store(false); });
    show(stored());
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
