// 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
/* Basic indicators, registered through the plug-in API (see app.js: registerIndicator).

To add your own: put a file like this one into web/indicators/ and load it in index.html after app.js.
compute(data) gets arrays with one value per bar (t, o, h, l, c, v, liqL, liqS, predL, predS) and returns
either one array or an object { lineName: array }. pane: "price" (on the candles) or "own" (separate pane).
*/
(() => {
  "use strict";
  const { registerIndicator } = window.liquidus;

  const sma = (x, n) => x.map((_, i) => {
    if (i < n - 1) return null;
    let s = 0;
    for (let j = i - n + 1; j <= i; j++) s += x[j];
    return s / n;
  });
  const ema = (x, n) => {
    const a = 2 / (n + 1), out = [];
    let e = null;
    for (const v of x) { e = e == null ? v : a * v + (1 - a) * e; out.push(e); }
    return out;
  };

  registerIndicator({ id: "sma20", name: "SMA 20", color: "#fbbf24", compute: (d) => sma(d.c, 20) });
  registerIndicator({ id: "sma50", name: "SMA 50", color: "#f472b6", compute: (d) => sma(d.c, 50) });
  registerIndicator({ id: "sma200", name: "SMA 200", color: "#a3e635", compute: (d) => sma(d.c, 200) });
  registerIndicator({ id: "ema21", name: "EMA 21", color: "#38bdf8", compute: (d) => ema(d.c, 21) });
  registerIndicator({
    id: "bb20", name: "Bollinger 20, 2", color: "#c084fc",
    compute: (d) => {
      const mid = sma(d.c, 20);
      const sd = d.c.map((_, i) => {
        if (mid[i] == null) return null;
        let s = 0;
        for (let j = i - 19; j <= i; j++) s += (d.c[j] - mid[i]) ** 2;
        return Math.sqrt(s / 20);
      });
      return { upper: mid.map((m, i) => (m == null ? null : m + 2 * sd[i])), middle: mid,
               lower: mid.map((m, i) => (m == null ? null : m - 2 * sd[i])) };
    },
  });
  registerIndicator({
    id: "rsi14", name: "RSI 14", color: "#2dd4bf", pane: "own",
    compute: (d) => {
      const n = 14, out = d.c.map(() => null);
      let up = 0, dn = 0;
      for (let i = 1; i < d.c.length; i++) {
        const ch = d.c[i] - d.c[i - 1], u = Math.max(ch, 0), w = Math.max(-ch, 0);
        if (i <= n) { up += u / n; dn += w / n; } else { up = (up * (n - 1) + u) / n; dn = (dn * (n - 1) + w) / n; }
        if (i >= n) out[i] = dn === 0 ? 100 : 100 - 100 / (1 + up / dn);
      }
      return out;
    },
  });
})();
