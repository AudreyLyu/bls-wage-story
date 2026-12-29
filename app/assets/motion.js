/* Behind the Average · motion layer
 *
 * Progressive enhancement: content is visible without this file, and nothing animates when the reader asks the OS
 * for reduced motion (Plotly's own tweens are switched off too). Dash renders pages client-side, so a
 * MutationObserver picks up new cards, charts and numbers as pages change; an IntersectionObserver starts each
 * effect the first time its element scrolls into view.
 *
 *   1. scroll progress, back-to-top, focus moves to the content after in-app navigation
 *   2. cards fade up as they enter the viewport (with a failsafe sweep: nothing can stay hidden)
 *   3. chart entrance: lines draw themselves, bars grow from their baseline, markers fade in
 *   4. headline numbers count up; the prediction tool's value tweens to each new prediction
 *   5. the Act 1 bar race plays automatically the first time it is seen
 *   6. the overview hero cycles through the sectors until the reader picks one
 *   7. the Act 2 filter bar compacts once it sticks; phone-width tweaks for crowded charts
 */
(function () {
  "use strict";
  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var HAS_IO = "IntersectionObserver" in window;
  var EASE = "cubic-bezier(.2,.7,.2,1)";
  var NARROW = function () { return window.innerWidth < 640; };

  /* ---------------------------------------------------------------- Plotly: no tweens under reduced motion */
  (function wrapPlotly(tries) {
    if (!window.Plotly) { if (tries < 100) setTimeout(function () { wrapPlotly(tries + 1); }, 50); return; }
    if (!REDUCE || window.Plotly.__reduced) return;
    var react = window.Plotly.react, animate = window.Plotly.animate;
    window.Plotly.react = function (gd, data, layout) {
      if (data && data.layout) data.layout.transition = { duration: 0 };
      else if (layout) layout.transition = { duration: 0 };
      return react.apply(this, arguments);
    };
    window.Plotly.animate = function (gd, frames, opts) {  // dcc.Graph(animate=True) and the race: no tween
      opts = Object.assign({}, opts || {}, { transition: { duration: 0 }, frame: Object.assign({}, (opts || {}).frame, { duration: 0 }) });
      return animate.call(this, gd, frames, opts);
    };
    window.Plotly.__reduced = true;
  })(0);

  /* ---------------------------------------------------------------- 1. progress, back to top, focus */
  function onScroll() {
    var h = document.documentElement;
    var p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
    var bar = document.querySelector(".scroll-progress");
    if (bar) bar.style.transform = "scaleX(" + Math.min(1, Math.max(0, p)) + ")";
    var top = document.querySelector(".to-top");
    if (top) top.classList.toggle("show", h.scrollTop > 900);
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  document.addEventListener("click", function (e) {
    if (e.target.closest && e.target.closest(".to-top")) window.scrollTo({ top: 0, behavior: REDUCE ? "auto" : "smooth" });
  });
  var lastPath = location.pathname;
  setInterval(function () {  // Dash pages change the URL without a reload: hand focus to the new content
    if (location.pathname === lastPath) return;
    lastPath = location.pathname;
    var main = document.getElementById("main");
    if (main) { main.setAttribute("tabindex", "-1"); main.focus({ preventScroll: true }); }
    setTimeout(function () {  // phones: the nav row scrolls sideways, so bring the current page's link into view
      var a = document.querySelector(".navlinks .active");
      if (a && a.scrollIntoView) a.scrollIntoView({ inline: "center", block: "nearest" });
    }, 120);
  }, 300);

  /* ---------------------------------------------------------------- 7a. phone-width chart tweaks (always) */
  function done(gd) { return function () { gd.__narrowing = false; }; }
  function narrowPatch(gd) {
    if (!NARROW() || !window.Plotly || !gd || !gd._fullLayout || gd.__narrowing) return;
    var fl = gd._fullLayout, fd = gd._fullData || [], upd = {}, n = 0;
    if (fd.some(function (t) { return t.type === "choropleth"; })) {  // map: shorter, colour bar is already below it
      if (fl.height > 360) { gd.__narrowing = true; window.Plotly.relayout(gd, { height: 340 }).then(done(gd), done(gd)); }
      return;
    }
    var hbars = fd.filter(function (t) { return t.type === "bar" && t.orientation === "h"; });
    if (hbars.length && fl.yaxis && fl.yaxis.tickfont && fl.yaxis.tickfont.size > 10) { upd["yaxis.tickfont.size"] = 10; n++; }
    if (fd.some(function (t) { return t.type === "bar" && t.textposition === "outside"; }) && (fl.margin.r || 0) < 56) {
      upd["margin.r"] = 56; n++;
    }
    if (n) { gd.__narrowing = true; window.Plotly.relayout(gd, upd).then(done(gd), done(gd)); }
  }
  function hookNarrow(gd) {
    if (!gd || gd.__narrowHooked || !gd.on) return;
    gd.__narrowHooked = true;
    gd.on("plotly_afterplot", function () { narrowPatch(gd); });
    narrowPatch(gd);
  }

  if (REDUCE || !HAS_IO) {
    setInterval(function () { onScroll(); document.querySelectorAll(".js-plotly-plot").forEach(hookNarrow); }, 1000);
    return;
  }
  document.documentElement.classList.add("motion-ok");  // CSS hides plot areas until their entrance starts

  /* ---------------------------------------------------------------- helpers */
  function parseNumber(text) {  // "+174%" -> {pre:"+", num:174, dec:0, post:"%"}; "$1,791"; "7 counties"; "0.78"
    var m = /^([^0-9]*?)([0-9][0-9,]*\.?[0-9]*)(.*)$/.exec(text.trim());
    if (!m) return null;
    var raw = m[2].replace(/,/g, "");
    var dec = raw.indexOf(".") >= 0 ? raw.length - raw.indexOf(".") - 1 : 0;
    return { pre: m[1], num: parseFloat(raw), dec: dec, comma: m[2].indexOf(",") >= 0, post: m[3] };
  }
  function fmt(p, v) {
    var s = v.toFixed(p.dec);
    if (p.comma) s = Number(s).toLocaleString("en-US", { minimumFractionDigits: p.dec, maximumFractionDigits: p.dec });
    return p.pre + s + p.post;
  }
  function tween(el, from, to, p, ms, cb) {
    var t0 = performance.now();
    el.dataset.tweening = "1";
    function step(t) {
      var k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmt(p, from + (to - from) * e);
      if (k < 1) requestAnimationFrame(step);
      else { el.textContent = fmt(p, to); delete el.dataset.tweening; if (cb) cb(); }
    }
    requestAnimationFrame(step);
  }

  /* ---------------------------------------------------------------- 2. reveal */
  var REVEAL = ".chart-card, .prose-card, .stat-tile, .act-link, .rq, .conclusion, .next-act, .explore-bar, .hero-figure";
  var revealIO = new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (!en.isIntersecting) return;
      var el = en.target;
      revealIO.unobserve(el);
      var sibs = el.parentElement ? Array.prototype.indexOf.call(el.parentElement.children, el) : 0;
      el.style.transitionDelay = Math.min(sibs, 4) * 70 + "ms";
      el.classList.add("reveal-in");
      el.classList.remove("reveal-init");
      setTimeout(function () { el.style.transitionDelay = ""; }, 1200);
    });
  }, { rootMargin: "0px 0px -6% 0px", threshold: 0.06 });
  function registerReveal(el) {
    if (el.dataset.reveal) return;
    el.dataset.reveal = "1";
    el.classList.add("reveal-init");
    requestAnimationFrame(function () { revealIO.observe(el); });
  }
  function sweep() {  // failsafe: anything at or above the viewport bottom is shown, and no plot stays hidden
    document.querySelectorAll(".reveal-init").forEach(function (el) {
      if (el.getBoundingClientRect().top < window.innerHeight) { el.classList.add("reveal-in"); el.classList.remove("reveal-init"); }
    });
    document.querySelectorAll(".chart-card:not(.entered), .hero-figure:not(.entered)").forEach(function (c) {
      if (c.dataset.seenAt && Date.now() - c.dataset.seenAt > 5000) c.classList.add("entered");
    });
  }
  var sweepT = null;
  window.addEventListener("scroll", function () { clearTimeout(sweepT); sweepT = setTimeout(sweep, 250); }, { passive: true });
  setInterval(sweep, 1500);

  /* ---------------------------------------------------------------- 3. chart entrance */
  function animateBars(gd) {
    var fl = gd._fullLayout, fd = gd._fullData || [];
    var bars = fd.filter(function (t) { return t.type === "bar" && t.visible !== false; });
    gd.querySelectorAll(".barlayer .trace").forEach(function (tr, ti) {
      var t = bars[ti] || {}, horiz = t.orientation === "h";
      var axis = horiz ? fl[(t.xaxis || "x").replace("x", "xaxis")] : fl[(t.yaxis || "y").replace("y", "yaxis")];
      var zero = axis && axis.type !== "log" && axis.l2p ? axis.l2p(0) : null;
      tr.querySelectorAll(".point path").forEach(function (p, i) {
        var bb; try { bb = p.getBBox(); } catch (e) { return; }
        if (!bb.width && !bb.height) return;
        var origin = horiz
          ? (zero !== null && Math.abs(bb.x + bb.width - zero) < Math.abs(bb.x - zero) ? "100% 50%" : "0% 50%")
          : (zero !== null && Math.abs(bb.y - zero) < Math.abs(bb.y + bb.height - zero) ? "50% 0%" : "50% 100%");
        p.style.transformBox = "fill-box";
        p.style.transformOrigin = origin;
        p.animate([{ transform: horiz ? "scaleX(0)" : "scaleY(0)" }, { transform: "none" }],
                  { duration: 900, delay: 120 + i * 45 + ti * 30, easing: EASE, fill: "backwards" });
      });
    });
  }
  function animateLines(gd) {
    gd.querySelectorAll(".scatterlayer .js-line").forEach(function (p, i) {
      var dash = p.style.strokeDasharray || p.getAttribute("stroke-dasharray");
      if (dash && dash !== "none" && dash !== "0px") return;  // dashed reference lines stay as they are
      var L; try { L = p.getTotalLength(); } catch (e) { return; }
      if (!L || L < 20) return;
      p.animate([{ strokeDasharray: L + " " + L, strokeDashoffset: L }, { strokeDasharray: L + " " + L, strokeDashoffset: 0 }],
                { duration: 1500, delay: 100 + i * 140, easing: "cubic-bezier(.45,.05,.25,1)" });
    });
  }
  function animateMarkers(gd) {
    var pts = gd.querySelectorAll(".scatterlayer .points path, .scatterlayer .points .point");
    var n = pts.length;
    if (!n || n > 4000) return;
    var spread = Math.min(900, 18 * n);
    pts.forEach(function (p, i) {
      p.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 500, delay: 150 + (spread * i) / n, easing: "ease-out", fill: "backwards" });
    });
  }
  function animateFills(gd) {
    gd.querySelectorAll(".heatmaplayer, .choroplethlayer, .violinlayer, .boxlayer, .scatterlayer .fills").forEach(function (g, i) {
      g.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 900, delay: 100 + i * 80, easing: "ease-out", fill: "backwards" });
    });
  }
  function hasData(gd) {
    return gd.querySelector(".scatterlayer .trace, .barlayer .trace, .heatmaplayer, .choroplethlayer path, .violinlayer path, .boxlayer path");
  }
  function entrance(card, tries) {
    if (card.classList.contains("entered")) return;
    var gd = card.querySelector(".js-plotly-plot");
    if (!gd || !hasData(gd)) {
      if ((tries || 0) < 80) setTimeout(function () { entrance(card, (tries || 0) + 1); }, 60);
      else card.classList.add("entered");
      return;
    }
    var isRace = !!card.querySelector("#A6-graph");
    try {
      animateLines(gd);
      if (!isRace) animateBars(gd);  // the race plays its own animation; growing its final frame first would clash
      animateMarkers(gd); animateFills(gd);
    } catch (e) { /* never block the chart */ }
    card.classList.add("entered");  // reveals the plot area hidden by CSS (no flash of the finished chart)
    if (isRace) autoplayRace(gd);
    if (card.classList.contains("hero-figure")) startHeroCycle(card);
  }
  var chartIO = new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (!en.isIntersecting) return;
      chartIO.unobserve(en.target);
      en.target.dataset.seenAt = Date.now();
      entrance(en.target, 0);
    });
  }, { threshold: 0.2 });

  /* ---------------------------------------------------------------- 5. bar race autoplay */
  function autoplayRace(gd) {
    if (!window.Plotly || !gd._transitionData || !(gd._transitionData._frames || []).length) return;
    setTimeout(function () {
      window.Plotly.animate(gd, null, { frame: { duration: 130, redraw: false }, transition: { duration: 120, easing: "linear" },
                                        fromcurrent: false, mode: "immediate" });
    }, 250);
  }

  /* ---------------------------------------------------------------- 6. hero sector cycle */
  function startHeroCycle(card) {
    var group = document.getElementById("hero-sector");
    if (!group || group.dataset.cycle) return;
    group.dataset.cycle = "1";
    var stop = false, step = 0;
    ["pointerdown", "keydown", "focusin"].forEach(function (ev) {
      card.addEventListener(ev, function () { stop = true; }, { once: true });
    });
    var timer = setInterval(function () {
      var opts = group.querySelectorAll("input[type=radio]");
      if (stop || !document.body.contains(group) || !opts.length || step >= opts.length) { clearInterval(timer); return; }
      var r = card.getBoundingClientRect();
      if (r.bottom < 0 || r.top > window.innerHeight) return;  // only while visible
      step += 1;
      opts[step % opts.length].click();  // one full cycle, ending back on the first sector
    }, 4200);
  }

  /* ---------------------------------------------------------------- 4. numbers */
  var countIO = new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (!en.isIntersecting) return;
      var el = en.target;
      countIO.unobserve(el);
      var p = parseNumber(el.dataset.final || el.textContent);  // "+9.5% vs −1.2%": only the first number counts
      if (!p || !isFinite(p.num)) return;
      tween(el, 0, p.num, p, 1500, function () { el.textContent = el.dataset.final; });
    });
  }, { threshold: 0.6 });
  function registerCount(el) {
    if (el.dataset.count) return;
    el.dataset.count = "1";
    el.dataset.final = el.textContent;
    countIO.observe(el);
  }
  var toolObs = new MutationObserver(function (muts) {
    muts.forEach(function (m) {
      var el = m.target.nodeType === 3 ? m.target.parentElement : m.target;
      if (!el || !el.classList || !el.classList.contains("tool-value") || el.dataset.tweening) return;
      var next = parseNumber(el.textContent), prev = el.dataset.prev ? parseNumber(el.dataset.prev) : null;
      el.dataset.prev = el.textContent;
      if (next && prev && isFinite(prev.num) && prev.num !== next.num) {
        var target = el.textContent;
        tween(el, prev.num, next.num, next, 700, function () { el.textContent = target; el.dataset.prev = target; });
      }
    });
  });
  var readObs = new MutationObserver(function (muts) {  // reading lines flash when a control changes them
    muts.forEach(function (m) {
      var el = m.target.nodeType === 3 ? m.target.parentElement : m.target;
      if (!el || !el.classList || !el.classList.contains("chart-reading")) return;
      if (!el.dataset.seen) { el.dataset.seen = "1"; return; }
      el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
    });
  });

  /* ---------------------------------------------------------------- 7b. sticky filter bar */
  var stickIO = new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      var bar = en.target.nextElementSibling;
      if (!bar || !bar.classList.contains("explore-bar")) return;
      var stuck = !en.isIntersecting && en.boundingClientRect.top < 80;
      if (stuck === bar.classList.contains("is-stuck")) return;
      if (stuck) {  // keep the page from jumping: the space the bar gives up is kept as margin below it
        var h0 = bar.offsetHeight;
        bar.classList.add("is-stuck");
        bar.style.marginBottom = (h0 - bar.offsetHeight) + "px";
      } else {
        bar.classList.remove("is-stuck");
        bar.style.marginBottom = "";
      }
    });
  }, { rootMargin: "-66px 0px 0px 0px", threshold: 0 });

  /* ---------------------------------------------------------------- wiring */
  function scan() {
    document.querySelectorAll(REVEAL).forEach(registerReveal);
    document.querySelectorAll(".stat-value, .countup").forEach(registerCount);
    document.querySelectorAll(".chart-card, .hero-figure").forEach(function (c) {
      if (c.dataset.chartObs) return;
      c.dataset.chartObs = "1";
      chartIO.observe(c);
    });
    document.querySelectorAll(".tool-value").forEach(function (el) {
      if (el.dataset.toolObs) return;
      el.dataset.toolObs = "1";
      el.dataset.prev = el.textContent;
      toolObs.observe(el, { childList: true, characterData: true, subtree: true });
    });
    document.querySelectorAll(".chart-reading").forEach(function (el) {
      if (el.dataset.readObs) return;
      el.dataset.readObs = "1";
      readObs.observe(el, { childList: true, characterData: true, subtree: true });
    });
    document.querySelectorAll(".explore-sentinel").forEach(function (el) {
      if (el.dataset.stickObs) return;
      el.dataset.stickObs = "1";
      stickIO.observe(el);
    });
    document.querySelectorAll(".js-plotly-plot").forEach(hookNarrow);
  }
  var pending = false;
  new MutationObserver(function () {
    if (pending) return;
    pending = true;
    requestAnimationFrame(function () { pending = false; scan(); onScroll(); });
  }).observe(document.documentElement, { childList: true, subtree: true });
  document.addEventListener("DOMContentLoaded", function () { scan(); onScroll(); });
})();
