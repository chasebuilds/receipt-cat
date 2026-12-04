"""Self-contained HTML report: frosted-glass panels over a painted warm room, pill nav, inline SVG.

No external scripts, fonts or images. The small inline script only switches views and shows
the "?" explanations; every chart is plain SVG rendered here, with native <title> hovers.
"""

from __future__ import annotations

import datetime as dt
import html
import json
from collections import defaultdict

import numpy as np

from .categories import BY_KEY, NOT_TAX_ADVICE, is_expense, label
from .pipeline import LOW_CONFIDENCE, Result
from .recurring import Recurring

PALETTE = ["#e2583a", "#1f9a72", "#3d6fb6", "#c99a2e", "#8a5bb0", "#2f8f9d", "#c4688a", "#6b7f3a", "#9a8070"]


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def money(v: float, cents: bool = False) -> str:
    return f"-${abs(v):,.{2 if cents else 0}f}" if v < 0 else f"${v:,.{2 if cents else 0}f}"


def _month(d: str) -> str:
    return d[:7]


def spend_chart(results: list[Result], top: int = 8) -> tuple[str, list[tuple[str, str, float]]]:
    """Stacked bars of expense outflow per month, top categories plus Other. Returns (svg, legend)."""
    per: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    totals: dict[str, float] = defaultdict(float)
    for r in results:
        if is_expense(r.category):
            per[_month(r.date)][r.category] += -r.amount
            totals[r.category] += -r.amount
    if not per:
        return "<p class='note'>No expense transactions to chart.</p>", []
    keep = [c for c, v in sorted(totals.items(), key=lambda kv: -kv[1]) if v > 0][:top]
    months = sorted(per)
    series = keep + (["other"] if len(totals) > len(keep) else [])
    colors = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(series)}
    colors["other"] = "#9a8070"
    stacks = []
    for m in months:
        vals = {c: max(per[m].get(c, 0.0), 0.0) for c in keep}
        if "other" in series:
            vals["other"] = max(sum(v for c, v in per[m].items() if c not in keep), 0.0)
        stacks.append(vals)
    peak = max(sum(s.values()) for s in stacks) or 1.0
    step = 10 ** int(np.floor(np.log10(peak)))
    nice = next(k * step for k in (1, 2, 2.5, 5, 10) if k * step >= peak)
    W, H, L, B, T = 760, 300, 56, 34, 12
    bw = (W - L - 8) / len(months)
    y = lambda v: T + (H - T - B) * (1 - v / nice)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Expense spend by category per month">']
    for k in range(5):
        v = nice * k / 4
        parts.append(f'<line x1="{L}" x2="{W - 4}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                     f'<text x="{L - 8}" y="{y(v) + 4:.1f}" class="ax" text-anchor="end">{money(v)}</text>')
    for i, (m, vals) in enumerate(zip(months, stacks, strict=True)):
        x = L + i * bw + bw * 0.14
        acc = 0.0
        for c in series:
            v = vals.get(c, 0.0)
            if v <= 0:
                continue
            y0, y1 = y(acc), y(acc + v)
            parts.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw * 0.72:.1f}" height="{max(y0 - y1, 0.5):.1f}" '
                         f'fill="{colors[c]}" rx="1.5"><title>{esc(m)} {esc(label(c) if c != "other" else "Other")}: '
                         f'{money(v)}</title></rect>')
            acc += v
        if len(months) <= 14 or i % max(1, len(months) // 12) == 0:
            mm = dt.date.fromisoformat(m + "-01").strftime("%b %y")
            parts.append(f'<text x="{x + bw * 0.36:.1f}" y="{H - B + 16}" class="ax" text-anchor="middle">{mm}</text>')
    parts.append("</svg>")
    legend = [(c, colors[c], sum(s.get(c, 0.0) for s in stacks)) for c in series]
    return "".join(parts), legend


def category_bars(results: list[Result]) -> str:
    tot: dict[str, float] = defaultdict(float)
    cnt: dict[str, int] = defaultdict(int)
    for r in results:
        tot[r.category] += r.amount
        cnt[r.category] += 1
    rows = sorted(tot.items(), key=lambda kv: -abs(kv[1]))
    peak = max((abs(v) for _, v in rows), default=1.0) or 1.0
    out = ['<div class="cbars">']
    for c, v in rows:
        cat = BY_KEY.get(c)
        out.append(f'<div class="cb"><span class="cn">{esc(label(c))}<small>{esc(cat.schedule_c if cat else "")}, '
                   f'{cnt[c]} txns</small></span><span class="ct"><i style="width:{abs(v) / peak * 100:.1f}%;'
                   f'--c:{"var(--good)" if v > 0 else "var(--me)"}"></i></span>'
                   f'<span class="num cv">{money(v)}</span></div>')
    out.append("</div>")
    return "".join(out)


def confusion_svg(matrix: np.ndarray, classes: list[str]) -> str:
    k = len(classes)
    cell, L, T = 26, 150, 150
    W, H = L + k * cell + 96, T + k * cell + 8
    rows = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, rows, out=np.zeros_like(matrix, dtype=float), where=rows > 0)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart cm" role="img" aria-label="Confusion matrix">']
    for i, c in enumerate(classes):
        parts.append(f'<text x="{L - 6}" y="{T + i * cell + cell * 0.66:.1f}" class="ax" text-anchor="end">'
                     f'{esc(label(c))}</text>')
        x = L + i * cell + cell * 0.6
        parts.append(f'<text x="{x:.1f}" y="{T - 6}" class="ax" transform="rotate(-55 {x:.1f} {T - 6})">'
                     f'{esc(label(c))}</text>')
    for i in range(k):
        for j in range(k):
            v, f = int(matrix[i, j]), float(norm[i, j])
            if v == 0 and i != j:
                fill, op = "var(--ink-3)", 0.06
            else:
                fill, op = ("var(--good)" if i == j else "var(--me)"), 0.15 + 0.85 * f
            parts.append(f'<rect x="{L + j * cell}" y="{T + i * cell}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                         f'fill="{fill}" fill-opacity="{op:.2f}"><title>true {esc(label(classes[i]))}, predicted '
                         f'{esc(label(classes[j]))}: {v} ({f * 100:.0f}% of row)</title></rect>')
            if v:
                parts.append(f'<text x="{L + j * cell + cell / 2 - 1}" y="{T + i * cell + cell * 0.62:.1f}" '
                             f'class="cmv" text-anchor="middle">{v}</text>')
    parts.append(f'<text x="{L - 6}" y="{T - 132}" class="ax" text-anchor="end">rows: true</text>'
                 f'<text x="{L - 6}" y="{T - 118}" class="ax" text-anchor="end">columns: predicted</text></svg>')
    return "".join(parts)


CSS = """
:root{--wall:#cdb9a3;--wall-2:#e9ddcf;--wood:#6b4a33;--wood-2:#8a6447;--floor:#b89a80;--glow:#fff6e6;--leaf:#6f7f52;--sofa-1:#4a3a30;--sofa-2:#2c221c;--paper:#fbf7ef;
--ink:#2a2019;--ink-2:rgba(42,32,25,.62);--ink-3:rgba(42,32,25,.38);--glass:rgba(255,250,244,.20);--glass-edge:rgba(255,255,255,.55);--card:rgba(255,252,248,.52);--card-hi:rgba(255,255,255,.78);--solidcard:rgba(255,252,248,.84);
--shadow:rgba(70,40,20,.22);--me:#e2583a;--good:#1f9a72;--good-bg:rgba(31,154,114,.14);--bad:#c8452c;--bad-bg:rgba(226,88,58,.14);--warn:#a8670f;--warn-bg:rgba(200,130,20,.15);
--solid:#2a2019;--solid-fg:#fbf5ee;--orb-hi:#fff;--orb-lo:#3f6532;
--f-ui:"Onest","Segoe UI",system-ui,-apple-system,sans-serif;--f-num:"Geist Mono","Cascadia Mono",ui-monospace,Consolas,monospace;--r-lg:28px;--r-md:18px;--r-pill:999px}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--wall:#2a1f19;--wall-2:#3b2c22;--wood:#1d140e;--wood-2:#33241a;--floor:#241a14;--glow:#ffb867;--leaf:#2f3a24;--paper:#d9cfc0;
--ink:#f6ece2;--ink-2:rgba(246,236,226,.66);--ink-3:rgba(246,236,226,.38);--glass:rgba(34,24,18,.32);--glass-edge:rgba(255,255,255,.14);--card:rgba(48,36,28,.55);--card-hi:rgba(70,54,42,.75);--solidcard:rgba(40,30,23,.9);
--shadow:rgba(0,0,0,.45);--me:#ff7a55;--good:#4fd1a1;--good-bg:rgba(79,209,161,.14);--bad:#ff8a6a;--bad-bg:rgba(255,122,85,.16);--warn:#f0b45a;--warn-bg:rgba(240,180,90,.15);--solid:#f6ece2;--solid-fg:#2a2019;color-scheme:dark}}
:root[data-theme="dark"]{--wall:#2a1f19;--wall-2:#3b2c22;--wood:#1d140e;--wood-2:#33241a;--floor:#241a14;--glow:#ffb867;--leaf:#2f3a24;--paper:#d9cfc0;
--ink:#f6ece2;--ink-2:rgba(246,236,226,.66);--ink-3:rgba(246,236,226,.38);--glass:rgba(34,24,18,.32);--glass-edge:rgba(255,255,255,.14);--card:rgba(48,36,28,.55);--card-hi:rgba(70,54,42,.75);--solidcard:rgba(40,30,23,.9);
--shadow:rgba(0,0,0,.45);--me:#ff7a55;--good:#4fd1a1;--good-bg:rgba(79,209,161,.14);--bad:#ff8a6a;--bad-bg:rgba(255,122,85,.16);--warn:#f0b45a;--warn-bg:rgba(240,180,90,.15);--solid:#f6ece2;--solid-fg:#2a2019;color-scheme:dark}
*{box-sizing:border-box}html,body{min-height:100%;margin:0}
body{background:var(--wall);color:var(--ink);font-family:var(--f-ui);font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
.num{font-family:var(--f-num);font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.room{position:fixed;inset:0;z-index:0;overflow:hidden;background:radial-gradient(60% 50% at 78% 18%,var(--glow),transparent 70%),linear-gradient(180deg,var(--wall-2) 0%,var(--wall) 62%,var(--floor) 62.2%,var(--floor) 100%)}
.room i{position:absolute;display:block}
.room .panel{left:0;top:0;width:13%;height:70%;background:repeating-linear-gradient(90deg,var(--wood) 0 18px,var(--wood-2) 18px 22px)}
.room .shelf{right:6%;top:8%;width:30%;height:46%;border-radius:6px;background:linear-gradient(180deg,var(--wood-2),var(--wood));box-shadow:inset 0 -14px 0 rgba(0,0,0,.18)}
.room .window{right:9%;top:11%;width:24%;height:34%;border-radius:4px;background:linear-gradient(160deg,var(--glow),var(--wall-2));opacity:.9}
.room .sofa{left:-4%;bottom:8%;width:34%;height:22%;border-radius:40px 40px 12px 12px;background:linear-gradient(180deg,var(--sofa-1),var(--sofa-2))}
.room .lamp{left:26%;top:18%;width:160px;height:160px;border-radius:50%;background:radial-gradient(circle,var(--glow) 0%,transparent 65%)}
.room .plant{right:2%;bottom:14%;width:120px;height:240px;border-radius:60px 60px 20px 20px;background:radial-gradient(ellipse at 50% 30%,var(--leaf),transparent 70%)}
.room .table{left:40%;bottom:4%;width:26%;height:9%;border-radius:50%;background:radial-gradient(ellipse,var(--wood-2),var(--wood) 70%,transparent 72%)}
.room .receipt{left:17%;top:9%;width:92px;height:190px;background:repeating-linear-gradient(180deg,transparent 0 16px,rgba(0,0,0,.09) 16px 18px),var(--paper);transform:rotate(-6deg);box-shadow:0 10px 24px -8px var(--shadow);
clip-path:polygon(0 0,100% 0,100% 96%,90% 100%,80% 96%,70% 100%,60% 96%,50% 100%,40% 96%,30% 100%,20% 96%,10% 100%,0 96%)}
.room .pin{left:calc(17% + 40px);top:calc(9% - 4px);width:12px;height:12px;border-radius:50%;background:var(--me)}
.glass{background:var(--glass);-webkit-backdrop-filter:blur(26px) saturate(150%);backdrop-filter:blur(26px) saturate(150%);border:1px solid var(--glass-edge);box-shadow:inset 0 1px 0 var(--glass-edge),0 24px 60px -20px var(--shadow)}
.card{background:var(--card);border:1px solid var(--glass-edge);border-radius:var(--r-md);box-shadow:inset 0 1px 0 var(--glass-edge);transition:transform .25s cubic-bezier(.2,.8,.2,1),background .25s}
.card.lift:hover{transform:translateY(-4px);background:var(--card-hi)}.card.solid-read{background:var(--solidcard)}
.app{position:relative;z-index:1;max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:14px;padding:18px max(16px,env(safe-area-inset-right,0px)) 110px max(16px,env(safe-area-inset-left,0px))}
.bar{display:flex;align-items:center;gap:12px;padding:7px 8px;border-radius:var(--r-pill)}
.who{display:flex;align-items:center;gap:10px;font-weight:600;font-size:13px;white-space:nowrap}
.who b{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;background:var(--solid);color:var(--solid-fg);font-size:11px;letter-spacing:.04em}
.mid{flex:1;min-width:0;display:flex;align-items:center;gap:8px;max-width:460px;margin:0 auto;padding:7px 14px;border-radius:var(--r-pill);background:var(--card);font-size:13px;color:var(--ink-2);overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.mid .orb{flex:none;width:14px;height:14px;border-radius:50%;background:radial-gradient(circle at 35% 35%,var(--orb-hi),var(--me) 55%,var(--orb-lo))}
.chip{font-size:12px;padding:6px 12px;border-radius:var(--r-pill);background:var(--card);white-space:nowrap;color:var(--ink-2)}
.stage{border-radius:var(--r-lg);padding:clamp(18px,3vw,30px);min-height:60vh}
.head{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;margin-bottom:20px}
h1{margin:0;font-size:clamp(24px,3.4vw,32px);font-weight:600;letter-spacing:-.025em;text-wrap:balance}
.sub{margin:4px 0 0;color:var(--ink-2);max-width:70ch}
.tag{font-family:var(--f-num);font-size:11px;padding:7px 12px;border-radius:var(--r-pill);background:var(--solid);color:var(--solid-fg);white-space:nowrap}
.view{display:none;flex-direction:column;gap:14px}.view.on{display:flex;animation:unfrost .45s cubic-bezier(.2,.8,.2,1) both}
.nojs .view{display:flex;margin-bottom:40px}
@keyframes unfrost{from{filter:blur(14px);opacity:.25;transform:scale(.985)}to{filter:none;opacity:1;transform:none}}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.tile{padding:16px 18px;display:flex;flex-direction:column;gap:6px;min-width:0}
.tile .lbl{font-size:12px;color:var(--ink-2);display:flex;align-items:center;gap:6px}
.tile .big{font-size:28px;font-weight:500}.tile .big small{font-size:15px;opacity:.5}
.tile.solid{background:var(--solid);color:var(--solid-fg);border-color:transparent}.tile.solid .lbl,.tile.solid .note{color:inherit;opacity:.75}
.note{font-size:12px;color:var(--ink-2)}
.pill{display:inline-flex;align-items:center;gap:4px;font-size:11px;font-weight:600;padding:2px 8px;border-radius:var(--r-pill);width:fit-content;white-space:nowrap}
.pill.good{background:var(--good-bg);color:var(--good)}.pill.bad{background:var(--bad-bg);color:var(--bad)}.pill.warn{background:var(--warn-bg);color:var(--warn)}.pill.flat{background:var(--card);color:var(--ink-2)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px}
.panel-card{padding:18px 20px;min-width:0}
.panel-card h2{margin:0 0 8px;font-size:15px;font-weight:600;display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.panel-card p{margin:0 0 10px;max-width:72ch}.panel-card p:last-child{margin-bottom:0}
.row-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:10px}.row-head h2{margin:0}
.legend{display:flex;gap:6px 14px;font-size:12px;color:var(--ink-2);flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:6px}.legend .sw{width:14px;height:8px;border-radius:3px;background:var(--c)}
.chart{width:100%;height:auto;display:block}.chart .grid{stroke:var(--ink-3);stroke-opacity:.35;stroke-width:1}
.chart .ax{font-family:var(--f-num);font-size:10.5px;fill:var(--ink-2)}.chart .cmv{font-family:var(--f-num);font-size:10px;fill:var(--ink)}
.chart rect:hover{stroke:var(--ink);stroke-width:1.5}.cm{max-width:660px}
.cbars{display:grid;gap:6px}.cb{display:grid;grid-template-columns:minmax(120px,210px) minmax(0,1fr) 96px;gap:12px;align-items:center}
.cn{font-size:13px}.cn small{display:block;font-size:11px;color:var(--ink-3)}
.ct{position:relative;height:14px;border-radius:6px;background:rgba(127,127,127,.12)}.ct i{position:absolute;left:0;top:0;bottom:0;border-radius:6px;background:var(--c)}
.cv{text-align:right;font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:500;color:var(--ink-2);font-size:12px;padding:0 10px 10px;white-space:nowrap}
td{padding:9px 10px;border-top:1px solid var(--glass-edge);vertical-align:top}
tbody tr:hover td{background:var(--card)}td.n,th.n{text-align:right;white-space:nowrap}
.scroll{overflow-x:auto}.scroll table{min-width:560px}.desc{font-family:var(--f-num);font-size:11.5px;color:var(--ink-2);word-break:break-word}
.steps{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:8px;max-width:72ch}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;counter-reset:s}
.flow div{padding:12px 14px;font-size:12.5px;line-height:1.45}.flow b{display:block;font-size:13px;margin-bottom:2px}
.flow div::before{counter-increment:s;content:counter(s);font-family:var(--f-num);font-size:11px;color:var(--me);display:block;margin-bottom:4px}
.hint{font-size:11.5px;color:var(--ink-3);margin-top:10px}
.warnbox{border-left:4px solid var(--warn);padding:12px 16px}
[data-tip]{cursor:help}
.i{flex:none;display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;font-size:10px;font-weight:700;line-height:1;border:1px solid currentColor;opacity:.7;font-family:var(--f-ui)}
.i:hover,.i:focus-visible{opacity:1}
.tip{position:fixed;z-index:30;left:0;top:0;max-width:min(300px,calc(100vw - 24px));padding:11px 13px;border-radius:14px;background:var(--solid);color:var(--solid-fg);font-size:12.5px;line-height:1.5;box-shadow:0 14px 34px -10px var(--shadow);pointer-events:none;opacity:0;transform:translateY(4px);transition:opacity .15s,transform .15s}
.tip.on{opacity:1;transform:none}.tip .t{display:block;font-weight:600;margin-bottom:3px}
.dock{position:fixed;z-index:5;left:50%;transform:translateX(-50%);bottom:calc(16px + env(safe-area-inset-bottom,0px));display:flex;gap:4px;padding:6px;border-radius:var(--r-pill);max-width:calc(100vw - 24px);overflow-x:auto}
.dock button{font:inherit;font-size:13px;font-weight:500;color:var(--ink-2);background:transparent;border:0;padding:9px 15px;border-radius:var(--r-pill);cursor:pointer;transition:background .2s,color .2s;white-space:nowrap}
.dock button:hover{color:var(--ink)}.dock button[aria-current="page"]{background:var(--card-hi);color:var(--ink);box-shadow:0 4px 14px -6px var(--shadow)}
button:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--me);outline-offset:2px}
@media (prefers-reduced-motion:reduce){.view.on{animation:none}.card,.tip{transition:none}}
@media (max-width:860px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}.bar .chip{display:none}}
@media (max-width:520px){.who span{display:none}.tile .big{font-size:22px}.dock button{padding:9px 11px;font-size:12.5px}.cb{grid-template-columns:minmax(0,1fr) 84px}.cb .ct{grid-column:1/-1;grid-row:2}}
"""

TIPS = {
    "conf": "Calibrated probability that the model's category is right. Rules count as 1.0.",
    "low": f"Model decisions under {LOW_CONFIDENCE:.0%} confidence. Label these first: they teach the model most.",
    "rec": "Same merchant, a regular weekly, monthly or annual cadence, and an amount that stays in a band.",
    "cm": "Rows are the true category, columns the predicted one. The diagonal is correct. Hover a cell for counts.",
    "spend": "Outflows in expense categories only. Income, transfers and owner draws are left out.",
    "temp": "Temperature scaling divides the model's scores by T before the softmax so confidence matches accuracy.",
}

JS = """
(function(){document.documentElement.classList.remove('nojs');
var tip=document.getElementById('tip'),T=%TIPS%,cur=null;
function show(el){var k=el.getAttribute('data-tip');if(!T[k])return;cur=el;tip.textContent=T[k];tip.classList.add('on');
var r=el.getBoundingClientRect(),t=tip.getBoundingClientRect(),p=12;var l=Math.max(p,Math.min(r.left+r.width/2-t.width/2,innerWidth-t.width-p));
var tp=r.top-t.height-10;if(tp<p)tp=r.bottom+10;tip.style.left=l+'px';tip.style.top=tp+'px'}
function hide(){cur=null;tip.classList.remove('on')}
document.addEventListener('pointerover',function(e){if(e.pointerType!=='mouse')return;var el=e.target.closest('[data-tip]');if(el&&el!==cur)show(el);else if(!el&&cur)hide()});
document.addEventListener('click',function(e){var el=e.target.closest('[data-tip]');if(el){el===cur?hide():show(el)}else hide()});
document.addEventListener('focusin',function(e){var el=e.target.closest('[data-tip]');if(el)show(el)});
document.addEventListener('focusout',hide);document.addEventListener('keydown',function(e){if(e.key==='Escape')hide()});
addEventListener('scroll',hide,{passive:true});
var views=[].slice.call(document.querySelectorAll('.view')),btns=[].slice.call(document.querySelectorAll('.dock button'));
function go(name,keep){hide();if(!document.getElementById('v-'+name))name='overview';
views.forEach(function(v){v.classList.toggle('on',v.id==='v-'+name)});
btns.forEach(function(b){b.dataset.view===name?b.setAttribute('aria-current','page'):b.removeAttribute('aria-current')});
if(!keep){try{history.replaceState(null,'','#'+name)}catch(_){}scrollTo(0,0)}}
btns.forEach(function(b){b.addEventListener('click',function(){go(b.dataset.view)})});
addEventListener('hashchange',function(){go(location.hash.slice(1),true)});go(location.hash.slice(1),true)})();
"""


def _info(key: str) -> str:
    return f'<span class="i" data-tip="{key}" tabindex="0" aria-label="What does this mean?">?</span>'


def _review_rows(items: list[Result]) -> str:
    if not items:
        return "<tr><td colspan='5'>Nothing to review: every row was decided by a rule or with high confidence.</td></tr>"
    return "".join(
        f"<tr><td class='num'>{esc(r.date)}</td><td><b>{esc(r.merchant)}</b><div class='desc'>{esc(r.description)}</div></td>"
        f"<td class='n num'>{money(r.amount, True)}</td><td>{esc(label(r.category))}<div class='note'>or "
        f"{esc(label(r.alt_category))} ({r.alt_confidence:.0%})</div></td><td class='n num'><span class='pill "
        f"{'bad' if r.confidence < 0.4 else 'warn'}'>{r.confidence:.0%}</span></td></tr>" for r in items)


def _recurring_rows(rec: list[Recurring]) -> str:
    if not rec:
        return "<tr><td colspan='7'>No recurring series found.</td></tr>"
    return "".join(
        f"<tr><td><b>{esc(r.merchant)}</b><div class='note'>{esc(label(r.category) if r.category else '')}</div></td>"
        f"<td><span class='pill flat'>{esc(r.cadence)}</span></td><td class='n num'>{r.count}</td>"
        f"<td class='n num'>{money(r.typical_amount, True)}</td><td class='n num'>{money(r.band_low, True)} to "
        f"{money(r.band_high, True)}</td><td class='num'>{esc(r.last_date)}</td><td class='num'>{esc(r.next_expected)}</td>"
        f"</tr>" for r in rec)


def render_report(results: list[Result], recurring: list[Recurring], review: list[Result],
                  confusion: np.ndarray | None = None, classes: list[str] | None = None, confusion_note: str = "",
                  model_meta: dict | None = None, source_name: str = "transactions") -> str:
    n = len(results)
    dates = sorted(r.date for r in results)
    span = f"{dates[0]} to {dates[-1]}" if dates else "no rows"
    spend = -sum(r.amount for r in results if is_expense(r.category))
    income = sum(r.amount for r in results if r.category == "income")
    by_rule = sum(r.source == "rule" for r in results)
    by_model = sum(r.source == "model" for r in results)
    low = sum(r.low_confidence for r in results)
    rec_monthly = sum(-r.typical_amount * {"weekly": 52 / 12, "biweekly": 26 / 12, "monthly": 1, "annual": 1 / 12}
                      [r.cadence] for r in recurring if r.typical_amount < 0)
    chart, legend = spend_chart(results)
    meta = model_meta or {}
    labeled = [r for r in results if r.label]
    acc_line = ""
    if labeled:
        acc = sum(r.label == r.category for r in labeled) / len(labeled)
        acc_line = f"<span class='pill good'>{acc:.1%} match the input's own labels</span>"

    overview = f"""
<div class="head"><div><h1>Where the money went</h1>
<p class="sub">{n:,} transactions from {esc(source_name)}, {esc(span)}. Rules decided {by_rule:,}, the classifier
{by_model:,}. {low:,} model decisions fell under {LOW_CONFIDENCE:.0%} confidence and wait in the review queue.</p></div>
<span class="tag">{esc(span)}</span></div>
<div class="tiles">
<div class="card lift tile"><span class="lbl">Expense spend</span><span class="big num">{money(spend)}</span><span class="pill flat">expense categories</span></div>
<div class="card lift tile solid"><span class="lbl">Income</span><span class="big num">{money(income)}</span><span class="note">deposits labeled income</span></div>
<div class="card lift tile"><span class="lbl">Recurring per month {_info('rec')}</span><span class="big num">{money(rec_monthly)}</span><span class="pill flat">{len(recurring)} series</span></div>
<div class="card lift tile"><span class="lbl">To review {_info('low')}</span><span class="big num">{low}<small>/{n}</small></span>{acc_line or "<span class='pill warn'>lowest confidence first</span>"}</div>
</div>
<section class="card panel-card"><div class="row-head"><h2>Spend by category per month {_info('spend')}</h2>
<div class="legend">{"".join(f'<span><i class="sw" style="--c:{c}"></i>{esc(label(k) if k != "other" else "Other")}</span>' for k, c, _ in legend)}</div></div>
{chart}<p class="hint">Hover a bar segment for the month, category and amount.</p></section>
<section class="card panel-card"><h2>Net by category</h2>{category_bars(results)}</section>
<section class="card panel-card solid-read warnbox"><p><b>Not tax advice.</b> {esc(NOT_TAX_ADVICE)}</p></section>"""

    recurring_view = f"""
<div class="head"><div><h1>Recurring charges</h1><p class="sub">Series with a steady cadence and a stable amount band.
Month-end charges are matched against the last day of each month, and an annual charge on Feb 29 is expected on Feb 28
in other years.</p></div><span class="tag">{len(recurring)} series</span></div>
<section class="card panel-card solid-read"><div class="scroll"><table><thead><tr><th>Merchant</th><th>Cadence</th>
<th class="n">Count</th><th class="n">Typical</th><th class="n">Band</th><th>Last</th><th>Next expected</th></tr></thead>
<tbody>{_recurring_rows(recurring)}</tbody></table></div></section>"""

    review_view = f"""
<div class="head"><div><h1>Review queue</h1><p class="sub">The model's least certain decisions, lowest first. Run
<code>receipt-cat review</code> to export these to a CSV, fill in the <code>label</code> column, then
<code>receipt-cat train --labels</code> to retrain.</p></div><span class="tag">{len(review)} shown</span></div>
<section class="card panel-card solid-read"><div class="scroll"><table><thead><tr><th>Date</th><th>Merchant and descriptor</th>
<th class="n">Amount</th><th>Model says</th><th class="n">Confidence {_info('conf')}</th></tr></thead>
<tbody>{_review_rows(review)}</tbody></table></div></section>"""

    if confusion is not None and classes:
        acc = float(np.trace(confusion) / max(confusion.sum(), 1))
        cm_block = (f"<section class='card panel-card solid-read'><div class='row-head'><h2>Confusion matrix {_info('cm')}"
                    f"</h2><span class='pill good'>{acc:.1%} on {int(confusion.sum())} rows</span></div>"
                    f"<p class='note'>{esc(confusion_note)}</p><div class='scroll'>{confusion_svg(confusion, classes)}"
                    f"</div></section>")
    else:
        cm_block = ("<section class='card panel-card'><h2>Confusion matrix</h2><p>No labels available: train a model "
                    "or pass labeled input to see one.</p></section>")
    temp = meta.get("temperature")
    opt = meta.get("optimizer", {})
    model_view = f"""
<div class="head"><div><h1>How sure is the model?</h1><p class="sub">Softmax regression on TF-IDF word and character
n-gram features, trained with a from-scratch L-BFGS in numpy, confidence calibrated by temperature scaling on a held-out
split.</p></div><span class="tag">no LLM</span></div>
<div class="tiles">
<div class="card lift tile"><span class="lbl">Held-out accuracy</span><span class="big num">{meta.get('holdout_accuracy', 0):.1%}</span><span class="pill flat">{meta.get('n_holdout', 0)} rows</span></div>
<div class="card lift tile solid"><span class="lbl">Temperature {_info('temp')}</span><span class="big num">{temp if temp is None else f'{temp:.2f}'}</span><span class="note">fitted on the held-out split</span></div>
<div class="card lift tile"><span class="lbl">Features</span><span class="big num">{meta.get('n_features', 0):,}</span><span class="pill flat">words + char n-grams</span></div>
<div class="card lift tile"><span class="lbl">L-BFGS iterations</span><span class="big num">{opt.get('iterations', 0)}</span><span class="pill flat">{meta.get('n_train', 0)} training rows</span></div>
</div>{cm_block}"""

    about_view = """
<div class="head"><div><h1>How it works</h1><p class="sub">Every step runs locally with numpy. Nothing leaves the machine.</p></div></div>
<div class="flow">
<div class="card"><b>Read</b>Bank CSV with the layout detected, or OFX/QFX through a small SGML/XML reader.</div>
<div class="card"><b>Clean</b>Strip POS and processor prefixes, card suffixes, store numbers, city and state, reference ids.</div>
<div class="card"><b>Rules</b>Your TOML rules run first; the highest priority match wins.</div>
<div class="card"><b>Classify</b>The rest go to the classifier, with a calibrated confidence.</div>
<div class="card"><b>Recur</b>Group by merchant, test weekly, monthly and annual cadence and the amount band.</div>
<div class="card"><b>Review</b>Lowest confidence first; your labels retrain the model.</div>
</div>
<section class="card panel-card solid-read warnbox"><h2>Limits</h2><ol class="steps">
<li>The shipped evaluation uses synthetic statements; one author wrote both the generator and the model.</li>
<li>English descriptors and US bank formats only.</li>
<li>Categories loosely follow IRS Schedule C lines. Not tax advice.</li></ol></section>"""

    views = [("overview", "Overview", overview), ("recurring", "Recurring", recurring_view),
             ("review", "Review", review_view), ("model", "Model", model_view), ("about", "About", about_view)]
    js = JS.replace("%TIPS%", _json(TIPS))
    return f"""<!doctype html>
<html lang="en" class="nojs"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Receipt Cat Report</title><style>{CSS}</style></head><body>
<div class="room" aria-hidden="true"><i class="panel"></i><i class="shelf"></i><i class="window"></i><i class="lamp"></i><i class="receipt"></i><i class="pin"></i><i class="sofa"></i><i class="plant"></i><i class="table"></i></div>
<div class="app"><header class="bar glass"><div class="who"><b>RC</b><span>receipt-cat</span></div>
<div class="mid"><span class="orb" aria-hidden="true"></span>{n:,} transactions categorized, {esc(span)}</div>
<span class="chip">{esc(source_name)}</span></header>
<main class="stage glass">{"".join(f'<section class="view" id="v-{k}" aria-label="{t}">{body}</section>' for k, t, body in views)}</main></div>
<nav class="dock glass" aria-label="Views">{"".join(f'<button type="button" data-view="{k}">{t}</button>' for k, t, _ in views)}</nav>
<div class="tip" id="tip" role="tooltip"></div><script>{js}</script></body></html>
"""


def _json(d: dict) -> str:
    return json.dumps(d).replace("</", "<\\/")
