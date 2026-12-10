// 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
/* liquidus chart: candles (lightweight-charts) with the liquidation heatmap drawn behind them.

Panes: 0 price + heatmap, 1 volume, 2 liquidations (real bars, model line; longs below zero, shorts above).
Overlays on pane 0: liquidation profile (right edge), info box (top left), ruler.

Indicators are plug-ins: window.liquidus.registerIndicator({...}); see indicators/basic.js.
*/
(() => {
  "use strict";
  const LC = window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const params = new URLSearchParams(location.search);
  const state = {
    symbol: (params.get("symbol") || "BTCUSDT").toUpperCase(), tf: params.get("tf") || "1h",
    side: "both", layers: ["short", "mid", "long"], gamma: 2, profOn: true,
    hover: null, cy: null, pane: null, profiles: new Map(), dirty: true,
  };
  const LAYERS = ["short", "mid", "long"];
  const VISIBLE = { "1h": 24 * 21, "4h": 6 * 60, "12h": 2 * 120, "1d": 200 };
  let meta = null, data = null, chart = null, candle = null, colored = null, lutCur = null, scale = null, N = 0;
  const SER = {};

  // ------------------------------------------------------------------ formatting
  const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
  const num = (v) => (v == null || Number.isNaN(v) ? "-" : v >= 1e3 ? compact.format(v) : v.toFixed(v >= 10 ? 0 : v >= 1 ? 1 : 2));
  const usd = (v) => (v == null || Number.isNaN(v) ? "-" : "$" + compact.format(v));
  const unit = () => state.symbol.replace(/USDT$/, "");
  const px = (v) => v.toLocaleString("en-US", { maximumFractionDigits: data ? data.decimals : 2 });
  const barLabel = (t, full) => {
    const d = new Date(t * 1000), p2 = (x) => String(x).padStart(2, "0");
    const day = `${p2(d.getUTCDate())}/${p2(d.getUTCMonth() + 1)}`;
    if (state.tf === "1d") return full ? `${day}/${d.getUTCFullYear()}` : day;
    return full ? `${day} ${p2(d.getUTCHours())}:00` : `${p2(d.getUTCHours())}:00`;
  };

  // ------------------------------------------------------------------ colour table (grey image -> colours)
  const STOPS = [[0, [20, 10, 60]], [0.2, [40, 80, 190]], [0.4, [30, 170, 200]], [0.6, [80, 210, 110]],
                 [0.8, [245, 200, 50]], [1, [250, 70, 40]]];
  function lut(gamma) {
    const out = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const v = Math.pow(i / 255, gamma);
      let k = 0;
      while (k < STOPS.length - 2 && v > STOPS[k + 1][0]) k++;
      const [a, ca] = STOPS[k], [b, cb] = STOPS[k + 1];
      const f = Math.min(1, Math.max(0, (v - a) / (b - a)));
      for (let c = 0; c < 3; c++) out[i * 4 + c] = ca[c] + (cb[c] - ca[c]) * f;
      out[i * 4 + 3] = v < 0.12 ? 0 : Math.min(255, 255 * Math.pow((v - 0.12) / 0.88, 0.7));  // faint = transparent
    }
    return out;
  }

  // ------------------------------------------------------------------ server
  const q = (extra = "") => `symbol=${state.symbol}&tf=${state.tf}${extra}`;
  async function api(path, raw = false) {
    for (;;) {
      const r = await fetch(path);
      if (r.status === 503) {
        $("loading").textContent = `Building the ${state.symbol} model (first time: about a minute)...`;
        await new Promise((res) => setTimeout(res, 3000));
        continue;
      }
      if (!r.ok) {
        const msg = await r.json().catch(() => ({}));
        throw new Error(msg.error || r.statusText);
      }
      return raw ? r : r.json();
    }
  }

  let gray = null;
  async function loadHeatmap() {
    const side = state.side, layers = state.layers.join(",");
    const r = await api(`/api/heatmap?${q(`&side=${side}&layers=${layers}`)}`, true);
    const w = +r.headers.get("X-Width"), h = +r.headers.get("X-Height");
    const [med, top] = r.headers.get("X-Scale").split(",").map(Number);
    gray = { w, h, px: new Uint8Array(await r.arrayBuffer()) };
    scale = { med, top };
    recolor();
  }
  function recolor() {
    if (!gray) return;
    const L = lut(state.gamma), img = new ImageData(gray.w, gray.h), d = img.data, s = gray.px;
    for (let i = 0; i < s.length; i++) {
      const v = s[i] * 4;
      d[i * 4] = L[v]; d[i * 4 + 1] = L[v + 1]; d[i * 4 + 2] = L[v + 2]; d[i * 4 + 3] = L[v + 3];
    }
    const c = document.createElement("canvas");
    c.width = gray.w; c.height = gray.h;
    c.getContext("2d").putImageData(img, 0, 0);
    colored = c; lutCur = L; state.dirty = true;
  }

  async function getProfile(i) {
    if (state.profiles.has(i)) return state.profiles.get(i);
    state.profiles.set(i, null);
    try {
      const p = await api(`/api/profile?${q(`&i=${i}`)}`);
      state.profiles.set(i, p);
      if (state.profiles.size > 300) state.profiles.delete(state.profiles.keys().next().value);
      state.dirty = true;
      return p;
    } catch (e) { state.profiles.delete(i); return null; }
  }

  // ------------------------------------------------------------------ chart
  function buildChart() {
    chart = LC.createChart($("chart"), {
      autoSize: true,
      layout: { background: { type: "solid", color: "transparent" }, textColor: css("--muted"), fontSize: 12,
                panes: { separatorColor: css("--border"), enableResize: true } },
      grid: { vertLines: { color: css("--grid") }, horzLines: { color: css("--grid") } },
      rightPriceScale: { mode: LC.PriceScaleMode.Logarithmic, borderColor: css("--border") },
      timeScale: { timeVisible: true, secondsVisible: false, rightOffset: 12, borderColor: css("--border") },
      crosshair: { mode: LC.CrosshairMode.Normal },
      localization: { locale: "en-US" },
    });
    candle = chart.addSeries(LC.CandlestickSeries, {
      upColor: css("--up"), downColor: css("--down"), wickUpColor: css("--up"), wickDownColor: css("--down"), borderVisible: false,
      priceFormat: { type: "price", precision: data.decimals, minMove: Math.pow(10, -data.decimals) },
    }, 0);
    SER.vol = chart.addSeries(LC.HistogramSeries, { color: "rgba(139,147,167,0.5)", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false }, 1);
    SER.liqL = chart.addSeries(LC.HistogramSeries, { color: css("--long"), priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false }, 2);
    SER.liqS = chart.addSeries(LC.HistogramSeries, { color: css("--short"), priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false }, 2);
    SER.predL = chart.addSeries(LC.LineSeries, { color: css("--model"), lineWidth: 1, lastValueVisible: false, priceLineVisible: false }, 2);
    SER.predS = chart.addSeries(LC.LineSeries, { color: css("--model"), lineWidth: 1, lastValueVisible: false, priceLineVisible: false }, 2);
    for (const k of ["vol", "liqL"]) SER[k].priceScale().applyOptions({ mode: LC.PriceScaleMode.Normal });
    const panes = chart.panes();
    panes[0].setStretchFactor(6); panes[1].setStretchFactor(1); panes[2].setStretchFactor(1.6);
    chart.subscribeCrosshairMove((p) => {
      const i = p && p.logical != null ? Math.round(p.logical) : null;
      state.hover = i != null && i >= 0 && i < N ? i : null;
      state.cy = p && p.point ? p.point.y : null;
      state.pane = p ? p.paneIndex : null;
      state.dirty = true;
    });
  }

  function applyData() {
    const t = data.t, ok = (v) => v != null;
    candle.setData(t.map((x, i) => ({ time: x, open: data.o[i], high: data.h[i], low: data.l[i], close: data.c[i] })));
    SER.vol.setData(t.map((x, i) => ({ time: x, value: data.v[i] })));
    SER.liqL.setData(t.map((x, i) => (ok(data.liqL[i]) ? { time: x, value: -data.liqL[i] } : { time: x })));
    SER.liqS.setData(t.map((x, i) => (ok(data.liqS[i]) ? { time: x, value: data.liqS[i] } : { time: x })));
    SER.predL.setData(t.map((x, i) => (ok(data.predL[i]) ? { time: x, value: -data.predL[i] } : { time: x })));
    SER.predS.setData(t.map((x, i) => (ok(data.predS[i]) ? { time: x, value: data.predS[i] } : { time: x })));
    applyIndicators();
  }

  // ------------------------------------------------------------------ heatmap on pane 0
  const paneRect = () => { const s = chart.paneSize(0); return { w: s.width, h: s.height }; };
  const rowOfPrice = (p) => meta.rows - (Math.log(p) - meta.x0) / meta.dx;   // image row (0 = top), fractional
  function fitCanvas(cv, w, h) {
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      cv.style.width = w + "px"; cv.style.height = h + "px";
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }
  function drawHeatmap() {
    const { w, h } = paneRect(), ctx = fitCanvas($("hm"), w, h);
    ctx.clearRect(0, 0, w, h);
    if (!colored) return;
    const ts = chart.timeScale(), lr = ts.getVisibleLogicalRange();
    if (!lr) return;
    const i0 = Math.max(0, Math.floor(lr.from) - 1), i1 = Math.min(colored.width - 1, Math.ceil(lr.to) + 1);
    if (i1 < i0) return;
    const ca = ts.logicalToCoordinate(i0), cb = ts.logicalToCoordinate(i1);
    if (ca == null || cb == null) return;
    const half = i1 > i0 ? (cb - ca) / (i1 - i0) / 2 : 2, xa = ca - half, xb = cb + half;
    ctx.imageSmoothingEnabled = (xb - xa) / (i1 - i0 + 1) < 2;
    const strips = 48;                       // vertical: strips, so the log price axis maps exactly enough
    for (let k = 0; k < strips; k++) {
      const ya = (h * k) / strips, yb = (h * (k + 1)) / strips;
      const pa = candle.coordinateToPrice(ya), pb = candle.coordinateToPrice(yb);
      if (pa == null || pb == null || pa <= 0 || pb <= 0) continue;
      const ra = rowOfPrice(pa), rb = rowOfPrice(pb), r0 = Math.max(0, ra), r1 = Math.min(meta.rows, rb);
      if (r1 <= r0) continue;
      const y0 = ya + ((r0 - ra) / (rb - ra)) * (yb - ya), y1 = ya + ((r1 - ra) / (rb - ra)) * (yb - ya);
      ctx.drawImage(colored, i0, r0, i1 - i0 + 1, r1 - r0, xa, y0, xb - xa, y1 - y0);
    }
  }

  // ------------------------------------------------------------------ amounts from a profile
  // p[side_layer]: coins per row at the constant display scale; p.k[side]: factor to the bar's calibrated coins.
  const sidesShown = () => (state.side === "both" ? ["long", "short"] : [state.side]);
  function sumRange(p, side, layers, a, b, withUsd) {   // rows whose centre is in [a, b) (ln price)
    let C = 0, U = 0;
    for (const L of layers) {
      const arr = p[`${side}_${L}`];
      for (let r = 0; r < arr.length; r++) {
        const x = p.x0 + (r + 0.5) * p.dx;
        if (x >= a && x < b) { C += arr[r]; if (withUsd) U += arr[r] * Math.exp(x); }
      }
    }
    return { C, U };
  }
  // liquidations if price moved from the bar's close to `price` (all layers), calibrated; null if uncalibrated
  function sweptTo(p, price) {
    const side = price < p.price ? "long" : "short", k = p.k[side];
    if (k == null || price === p.price) return null;
    const a = Math.log(Math.min(price, p.price)), b = Math.log(Math.max(price, p.price));
    const { C, U } = sumRange(p, side, LAYERS, a, b, true);
    return { side, coins: C * k, usd: U * k };
  }
  function cellColor(v) {                     // v: display coins per row -> colour of the same value on the map
    if (!lutCur || !scale || !(v > 0)) return null;
    const g = Math.max(0, Math.min(255, Math.round((Math.log1p(v / scale.med) / scale.top) * 255)));
    const a = lutCur[g * 4 + 3] / 255;
    if (a < 0.15) return null;
    const base = [23, 26, 33], c = [0, 1, 2].map((j) => Math.round(lutCur[g * 4 + j] * a + base[j] * (1 - a)));
    return { bg: `rgb(${c.join(",")})`, fg: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 140 ? "#0b0d12" : "#fff" };
  }
  function niceStep(x) {
    const e = Math.pow(10, Math.floor(Math.log10(x))), f = x / e;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * e;
  }

  // ------------------------------------------------------------------ info box
  function tipHTML() {
    const i = state.hover != null ? state.hover : N - 1, p = state.profiles.get(i);
    const close = data.c[i], chg = (close / data.o[i] - 1) * 100;
    let h = `<div class="tip-h"><span>${barLabel(data.t[i], true)} UTC</span><span class="${chg >= 0 ? "up" : "down"}">Close ${px(close)} ${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%</span></div>`;
    const cur = state.pane === 0 && state.cy != null ? candle.coordinateToPrice(state.cy) : null;
    const price = cur && cur > 0 ? cur : close;
    for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < N && !state.profiles.has(j)) getProfile(j);
    if (p) {
      // grid: 5 bars x 7 price rows of a round dollar step; cell = calibrated coins of the selected sides / layers
      const yA = candle.priceToCoordinate(price), yB = candle.priceToCoordinate(price * Math.exp(p.dx));
      const m = yA == null || yB == null ? 1 : Math.max(1, Math.round(10 / Math.max(0.01, Math.abs(yA - yB))));
      const step = niceStep(price * (Math.exp(m * p.dx) - 1)), kc = Math.floor(price / step);
      const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
      const sp = (x) => x.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
      h += `<div class="tip-sub"><span>${state.tf} per column</span><span>Price step ${sp(step)}</span></div><div class="tip-grid">`;
      for (let j = i - 2; j <= i + 2; j++) h += `<span class="hd${j === i ? " cur" : ""}">${j >= 0 && j < N ? barLabel(data.t[j], false) : ""}</span>`;
      h += "<span></span>";
      for (let g = 3; g >= -3; g--) {
        const lo = (kc + g) * step, hi = lo + step;
        for (let j = i - 2; j <= i + 2; j++) {
          const pj = j >= 0 && j < N ? state.profiles.get(j) : undefined;
          if (j < 0 || j >= N || lo <= 0) { h += `<span class="c empty"></span>`; continue; }
          if (!pj) { h += `<span class="c">...</span>`; continue; }
          let coins = 0, disp = 0;
          const a = Math.log(lo), b = Math.log(hi), rows = (b - a) / pj.dx;
          for (const sd of sidesShown()) {
            const s = sumRange(pj, sd, state.layers, a, b, false).C;
            disp += s; coins += pj.k[sd] == null ? NaN : s * pj.k[sd];
          }
          const col = cellColor(disp / Math.max(1e-9, rows));
          const st = col ? ` style="background:${col.bg};color:${col.fg}"` : "";
          h += `<span class="c${j === i && g === 0 ? " cur" : ""}"${st}>${!(coins >= 0.005) ? "" : num(coins)}</span>`;
        }
        h += `<span class="px${g === 0 ? " cur" : ""}">${lo > 0 ? sp(lo) : ""}</span>`;
      }
      h += "</div>";
    }
    h += `<div class="tip-row"><span><span class="l">Long liq.</span> <span class="k">actual / model</span></span><span>${num(data.liqL[i])} / ${num(data.predL[i])} ${unit()}</span></div>`;
    h += `<div class="tip-row"><span class="s">Short liq.</span><span>${num(data.liqS[i])} / ${num(data.predS[i])} ${unit()}</span></div>`;
    h += `<div class="tip-row"><span class="k">Volume</span><span>${compact.format(data.v[i])} ${unit()}</span></div>`;
    for (const ind of activeIndicators()) {
      const vals = IND_VALUES[ind.id];
      if (!vals) continue;
      const txt = Object.values(vals).map((arr) => (arr[i] == null ? "-" : px(arr[i]))).join(" / ");
      h += `<div class="tip-row"><span style="color:${ind.color}">${ind.name}</span><span>${txt}</span></div>`;
    }
    h += "<hr>";
    const d = (price / close - 1) * 100;
    h += `<div class="tip-row"><span class="k">${cur ? "Cursor" : "Price"} ${px(price)}</span><span>${d >= 0 ? "+" : ""}${d.toFixed(2)}% from close</span></div>`;
    const sw = p && cur ? sweptTo(p, price) : null;
    h += `<div class="tip-row"><span class="k">Swept to here</span><span>${sw ? `<span class="${sw.side === "long" ? "l" : "s"}">${num(sw.coins)} ${unit()} / ${usd(sw.usd)}</span>` : "-"}</span></div>`;
    if (p) {
      const at = (f) => { const s = sweptTo(p, p.price * (1 + f)); return s ? num(s.coins) : "-"; };
      h += `<div class="tip-row"><span class="l">At -1 / -2 / -5 %</span><span>${at(-0.01)} / ${at(-0.02)} / ${at(-0.05)} ${unit()}</span></div>`;
      h += `<div class="tip-row"><span class="s">At +1 / +2 / +5 %</span><span>${at(0.01)} / ${at(0.02)} / ${at(0.05)} ${unit()}</span></div>`;
      h += `<div class="tip-note">${p.k.long == null ? "No calibration for this bar (not enough liquidation history before it): amounts unavailable." : "Amounts: model map in coins, calibrated on the 120 days before the bar's day."}</div>`;
    }
    return h;
  }
  function drawTip() { const el = $("tip"); el.innerHTML = tipHTML(); el.hidden = false; }

  // ------------------------------------------------------------------ profile (right edge of pane 0)
  function drawProfile() {
    const { w, h } = paneRect(), ctx = fitCanvas($("prof"), w, h);
    ctx.clearRect(0, 0, w, h);
    const i = state.hover != null ? state.hover : N - 1, p = state.profiles.get(i);
    if (p === undefined) getProfile(i);
    drawTip();
    if (!state.profOn || !p || !scale) return;
    const W = Math.min(150, w * 0.22), x0 = w - W, n = p.display_long_short.length;
    const full = scale.med * Math.expm1(scale.top);   // value drawn at full length = brightest colour on the map
    const grd = ctx.createLinearGradient(x0 - 14, 0, x0, 0);   // dark backing so the bars read over the heatmap
    grd.addColorStop(0, "rgba(15,17,21,0)"); grd.addColorStop(1, "rgba(15,17,21,0.6)");
    ctx.fillStyle = grd; ctx.fillRect(x0 - 14, 0, 14, h);
    ctx.fillStyle = "rgba(15,17,21,0.6)"; ctx.fillRect(x0, 0, W, h); ctx.globalAlpha = 0.85;
    for (const sd of sidesShown()) {
      ctx.fillStyle = css(sd === "long" ? "--long" : "--short");
      for (let r = 0; r < n; r++) {
        let v = 0;
        for (const L of state.layers) v += p[`display_${sd}_${L}`][r];
        if (!(v > 0)) continue;
        const ya = candle.priceToCoordinate(Math.exp(p.x0 + (r + 1) * p.dx)), yb = candle.priceToCoordinate(Math.exp(p.x0 + r * p.dx));
        if (ya == null || yb == null || yb < 0 || ya > h) continue;
        const len = Math.min(1, v / full) * W;
        ctx.fillRect(w - len, ya, len, Math.max(1, yb - ya));
      }
    }
    ctx.globalAlpha = 1;
    const yp = candle.priceToCoordinate(p.price);
    if (yp != null) { ctx.strokeStyle = css("--accent"); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x0, yp); ctx.lineTo(w, yp); ctx.stroke(); ctx.setLineDash([]); }
  }

  // ------------------------------------------------------------------ ruler
  const ruler = { on: false, i: null, a: null, b: null, drag: false };
  function rangeLiq(p, lo, hi) {                 // liquidations between two prices, per side, calibrated
    const out = {};
    for (const side of ["long", "short"]) {
      const a = side === "long" ? Math.log(lo) : Math.log(Math.max(lo, p.price));
      const b = side === "long" ? Math.log(Math.min(hi, p.price)) : Math.log(hi);
      if (b <= a) continue;
      const k = p.k[side];
      if (k == null) { out[side] = null; continue; }
      const { C, U } = sumRange(p, side, LAYERS, a, b, true);
      out[side] = { coins: C * k, usd: U * k };
    }
    return out;
  }
  function drawRuler() {
    const { w, h } = paneRect(), ctx = fitCanvas($("ruler"), w, h), box = $("rulerBox");
    ctx.clearRect(0, 0, w, h);
    $("chart").classList.toggle("ruler-on", ruler.on);
    if (ruler.i == null || ruler.a == null || ruler.b == null || ruler.a === ruler.b) { box.hidden = true; return; }
    const x = chart.timeScale().logicalToCoordinate(ruler.i);
    const ya = candle.priceToCoordinate(ruler.a), yb = candle.priceToCoordinate(ruler.b);
    if (x == null || ya == null || yb == null) { box.hidden = true; return; }
    const lo = Math.min(ruler.a, ruler.b), hi = Math.max(ruler.a, ruler.b), p = state.profiles.get(ruler.i);
    if (p === undefined) getProfile(ruler.i);
    const close = data.c[ruler.i], yc = candle.priceToCoordinate(close);
    const yLo = candle.priceToCoordinate(lo), yHi = candle.priceToCoordinate(hi);
    const seg = (y0, y1, col) => { ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke(); };
    ctx.lineWidth = 2;
    if (yc != null && close > lo && close < hi) { seg(yHi, yc, css("--short")); seg(yc, yLo, css("--long")); }
    else seg(yHi, yLo, css(hi <= close ? "--long" : "--short"));
    ctx.strokeStyle = css("--text"); ctx.lineWidth = 1.5;
    for (const y of [ya, yb]) { ctx.beginPath(); ctx.moveTo(x - 8, y); ctx.lineTo(x + 8, y); ctx.stroke(); }
    const d = (ruler.b / ruler.a - 1) * 100;
    let html = `<div class="tip-h"><span>${px(ruler.a)} &rarr; ${px(ruler.b)}</span><span class="muted">${d >= 0 ? "+" : ""}${d.toFixed(2)} %</span></div>`;
    if (!p) html += `<div class="muted">Loading...</div>`;
    else {
      const r = rangeLiq(p, lo, hi);
      const row = (sd, lab) => (r[sd] === undefined ? "" : r[sd] === null
        ? `<div class="tip-row"><span class="${sd[0]}">${lab}</span><span class="muted">no calibration</span></div>`
        : `<div class="tip-row"><span class="${sd[0]}">${lab}</span><span><b>${num(r[sd].coins)} ${unit()}</b> / ${usd(r[sd].usd)}</span></div>`);
      html += row("long", "Longs") + row("short", "Shorts");
      if (r.long && r.short) html += `<div class="tip-row"><span class="k">Total</span><span><b>${num(r.long.coins + r.short.coins)} ${unit()}</b> / ${usd(r.long.usd + r.short.usd)}</span></div>`;
      html += `<div class="tip-note">Liquidations if price moved through this range, from the map of the bar at ${barLabel(data.t[ruler.i], true)} UTC (all layers).</div>`;
    }
    box.innerHTML = html; box.hidden = false;
    const bw = box.offsetWidth, bh = box.offsetHeight;
    box.style.left = (x + 14 + bw < w ? x + 14 : Math.max(4, x - 14 - bw)) + "px";
    box.style.top = Math.max(4, Math.min(h - bh - 4, (ya + yb) / 2 - bh / 2)) + "px";
  }
  function setRuler(on) {
    ruler.on = on; $("rulerBtn").classList.toggle("on", on);
    if (!on) Object.assign(ruler, { i: null, a: null, b: null, drag: false });
    state.dirty = true;
  }
  function setupRuler() {
    // The ruler canvas never captures the mouse: wheel zoom and the crosshair keep working. Only press and drag
    // are taken in the capture phase while the ruler is on, so the chart does not scroll.
    const host = $("chart"), cv = $("ruler");
    const at = (e) => {
      const r = cv.getBoundingClientRect(), xx = e.clientX - r.left, yy = e.clientY - r.top;
      if (xx < 0 || yy < 0 || xx > r.width || yy > r.height) return null;
      const lg = chart.timeScale().coordinateToLogical(xx), pr = candle.coordinateToPrice(yy);
      return lg == null || !(pr > 0) ? null : { i: Math.max(0, Math.min(N - 1, Math.round(lg))), price: pr };
    };
    host.addEventListener("mousedown", (e) => { if (ruler.on && (ruler.drag || at(e))) e.stopPropagation(); }, true);
    host.addEventListener("pointerdown", (e) => {
      if (!ruler.on) return;
      const qq = at(e);
      if (!qq) return;
      e.stopPropagation(); e.preventDefault(); host.setPointerCapture(e.pointerId);
      Object.assign(ruler, { i: qq.i, a: qq.price, b: qq.price, drag: true }); state.dirty = true;
    }, true);
    host.addEventListener("pointermove", (e) => {
      if (!ruler.on || !ruler.drag) return;
      e.stopPropagation();
      const r = cv.getBoundingClientRect(), pr = candle.coordinateToPrice(Math.max(0, Math.min(r.height, e.clientY - r.top)));
      if (pr > 0) { ruler.b = pr; state.dirty = true; }
    }, true);
    const end = (e) => { if (ruler.drag) { ruler.drag = false; if (host.hasPointerCapture(e.pointerId)) host.releasePointerCapture(e.pointerId); } };
    host.addEventListener("pointerup", end, true);
    host.addEventListener("pointercancel", end, true);
    $("rulerBtn").onclick = () => setRuler(!ruler.on);
    document.addEventListener("keydown", (e) => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test((document.activeElement || {}).tagName || "")) return;
      if (e.key === "Escape" && ruler.on) setRuler(false);
      else if ((e.key === "r" || e.key === "R") && !e.ctrlKey && !e.metaKey && !e.altKey) setRuler(!ruler.on);
    });
  }

  // ------------------------------------------------------------------ indicator plug-ins
  // registerIndicator({ id, name, color, colors?: { lineName: color }, pane: "price" | "own",
  //                     compute(data) -> values[] | { lineName: values[] } })
  // data: { t, o, h, l, c, v, liqL, liqS, predL, predS } (arrays, one value per bar; null where unknown).
  const INDICATORS = [], IND_VALUES = {}, IND_SERIES = {};
  const IND_KEY = "liquidus.indicators";
  const enabled = new Set(JSON.parse(localStorage.getItem(IND_KEY) || "[]"));
  const activeIndicators = () => INDICATORS.filter((d) => enabled.has(d.id));
  function registerIndicator(def) {
    if (!def || !def.id || typeof def.compute !== "function") throw new Error("indicator needs id and compute()");
    if (INDICATORS.some((d) => d.id === def.id)) return;
    INDICATORS.push({ name: def.id, color: "#fbbf24", pane: "price", ...def });
    renderIndMenu();
    if (data && chart) applyIndicators();
  }
  function applyIndicators() {
    for (const id of Object.keys(IND_SERIES)) {
      for (const s of IND_SERIES[id]) chart.removeSeries(s);
      delete IND_SERIES[id]; delete IND_VALUES[id];
    }
    let own = 3;
    for (const k of Object.keys(IND_PANE)) delete IND_PANE[k];
    for (const ind of activeIndicators()) {
      let vals;
      try { vals = ind.compute(data); } catch (e) { console.error(ind.id, e); continue; }
      if (Array.isArray(vals)) vals = { [ind.name]: vals };
      IND_VALUES[ind.id] = vals;
      const pane = ind.pane === "own" ? own++ : 0;
      if (pane > 0) IND_PANE[ind.id] = pane;
      IND_SERIES[ind.id] = Object.entries(vals).map(([line, arr]) => {
        const color = (ind.colors && ind.colors[line]) || ind.color;
        const s = chart.addSeries(LC.LineSeries, { color, lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false }, pane);
        s.setData(data.t.map((x, i) => (arr[i] == null || Number.isNaN(arr[i]) ? { time: x } : { time: x, value: arr[i] })));
        if (pane > 0) s.priceScale().applyOptions({ mode: LC.PriceScaleMode.Normal });
        return s;
      });
    }
    renderPaneLabels();
    state.dirty = true;
  }

  // ------------------------------------------------------------------ pane labels (top left of each lower pane)
  const IND_PANE = {};
  function renderPaneLabels() {
    const box = $("paneLabels");
    box.innerHTML = "";
    const add = (pane, html) => {
      const el = document.createElement("div");
      el.className = "pane-label"; el.dataset.pane = pane; el.innerHTML = html;
      box.appendChild(el);
    };
    add(1, `<b>Volume</b><span class="pv" data-v="vol"></span>`);
    add(2, `<b>Liquidations</b><span class="k">actual / estimated</span><span class="pv" data-v="liq"></span>`);
    for (const ind of activeIndicators()) {
      if (IND_PANE[ind.id]) add(IND_PANE[ind.id], `<b style="color:${ind.color}">${ind.name}</b><span class="pv" data-v="ind:${ind.id}"></span>`);
    }
    updatePaneLabels();
  }
  function updatePaneLabels() {
    if (!chart || !data) return;
    const i = state.hover != null ? state.hover : N - 1, u = unit();
    const wrapTop = $("wrap").getBoundingClientRect().top, ps = chart.panes();
    const bottom = ps.reduce((a, q) => a + q.getHeight() + 1, 0);
    for (const el of $("paneLabels").children) {
      const k = Number(el.dataset.pane);
      if (!ps[k]) { el.hidden = true; continue; }
      el.hidden = false;
      const he = ps[k].getHTMLElement();
      const top = he ? he.getBoundingClientRect().top - wrapTop : ps.slice(0, k).reduce((a, q) => a + q.getHeight() + 1, 0);
      el.style.top = Math.round(top + 4) + "px";
      el.style.left = top + 20 > bottom - 42 ? "52px" : "";   // keep clear of the library's attribution logo
      const v = el.querySelector(".pv"), key = v.dataset.v;
      if (key === "vol") v.textContent = `${compact.format(data.v[i])} ${u}`;
      else if (key === "liq") v.innerHTML = `<span class="l">Long ${num(data.liqL[i])}</span> <span class="m">/ ${num(data.predL[i])}</span>` +
        `  <span class="s">Short ${num(data.liqS[i])}</span> <span class="m">/ ${num(data.predS[i])}</span> ${u}`;
      else {
        const vals = IND_VALUES[key.slice(4)];
        v.textContent = vals ? Object.values(vals).map((arr) => (arr[i] == null ? "-" : num(arr[i]))).join(" / ") : "";
      }
    }
  }
  function renderIndMenu() {
    const el = $("indMenu");
    el.innerHTML = INDICATORS.length ? "" : `<span class="muted">No indicators registered</span>`;
    for (const ind of INDICATORS) {
      const lab = document.createElement("label");
      lab.innerHTML = `<input type="checkbox" ${enabled.has(ind.id) ? "checked" : ""}><i class="sw" style="background:${ind.color}"></i>${ind.name}`;
      lab.querySelector("input").onchange = (e) => {
        if (e.target.checked) enabled.add(ind.id); else enabled.delete(ind.id);
        localStorage.setItem(IND_KEY, JSON.stringify([...enabled]));
        if (data && chart) applyIndicators();
      };
      el.appendChild(lab);
    }
  }
  window.liquidus = { registerIndicator, get data() { return data; }, get symbol() { return state.symbol; } };

  // ------------------------------------------------------------------ controls and loop
  function setupControls(symbols) {
    const sel = $("symbol");
    for (const s of symbols.includes(state.symbol) ? symbols : [state.symbol, ...symbols]) sel.add(new Option(s, s, false, s === state.symbol));
    sel.onchange = () => { location.search = `?symbol=${sel.value}&tf=${state.tf}`; };
    for (const b of document.querySelectorAll("#tf button")) {
      b.classList.toggle("on", b.dataset.v === state.tf);
      b.onclick = () => { location.search = `?symbol=${state.symbol}&tf=${b.dataset.v}`; };
    }
    for (const b of document.querySelectorAll("#side button")) b.onclick = () => {
      state.side = b.dataset.v;
      for (const x of document.querySelectorAll("#side button")) x.classList.toggle("on", x === b);
      loadHeatmap();
    };
    for (const b of document.querySelectorAll("#layers button")) b.onclick = () => {
      const on = !b.classList.contains("on");
      if (!on && state.layers.length === 1) return;   // keep at least one layer
      b.classList.toggle("on", on);
      state.layers = LAYERS.filter((L) => document.querySelector(`#layers button[data-v="${L}"]`).classList.contains("on"));
      loadHeatmap();
    };
    $("gamma").oninput = (e) => { state.gamma = 2 / Math.pow(4, +e.target.value); recolor(); };   // slider -1..1: intensity 0.125..2
    $("profBtn").onclick = () => { state.profOn = !state.profOn; $("profBtn").classList.toggle("on", state.profOn); state.dirty = true; };
    $("indBtn").onclick = () => { $("indMenu").hidden = !$("indMenu").hidden; };
    setupRuler();
  }
  let lastSig = "";
  function frame() {
    if (chart) {
      const lr = chart.timeScale().getVisibleLogicalRange(), s = chart.paneSize(0);
      const sig = [lr && lr.from.toFixed(3), lr && lr.to.toFixed(3), candle.coordinateToPrice(0), candle.coordinateToPrice(s.height),
                   s.width, s.height, state.hover, state.cy, chart.panes().map((p) => p.getHeight()).join(",")].join("|");
      if (sig !== lastSig || state.dirty) {
        lastSig = sig; state.dirty = false;
        drawHeatmap(); drawProfile(); drawRuler(); updatePaneLabels();
      }
    }
    requestAnimationFrame(frame);
  }

  async function main() {
    const { symbols } = await (await fetch("/api/symbols")).json();
    $("symLabel").textContent = `${state.symbol} perpetual`;
    setupControls(symbols);
    try {
      meta = await api(`/api/meta?${q()}`);
      data = await api(`/api/candles?${q()}`);
    } catch (e) {
      $("loading").textContent = `Could not load ${state.symbol}: ${e.message}. Download its data first: liquidus fetch binance --symbol ${state.symbol}`;
      return;
    }
    N = data.t.length;
    buildChart(); applyData();
    chart.timeScale().setVisibleLogicalRange({ from: N - VISIBLE[state.tf], to: N + 12 });
    await loadHeatmap();
    $("loading").hidden = true;
    requestAnimationFrame(frame);
  }
  main();
})();
