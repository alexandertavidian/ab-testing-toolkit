"""Build the experiment readout and planning calculator (docs/index.html, for GitHub Pages)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from abkit import style

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "docs" / "index.html"
REPO = "https://github.com/alexandertavidian/ab-testing-toolkit"

LAYOUT = dict(
    template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=13, color=style.INK),
    margin=dict(l=56, r=24, t=16, b=48), height=330, hovermode="x unified",
    xaxis=dict(showgrid=False, linecolor=style.GRID), yaxis=dict(gridcolor=style.GRID, zeroline=False),
    legend=dict(orientation="h", y=1.1, x=0),
)


def _html(fig) -> str:
    fig.update_layout(**LAYOUT)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False,
                       config={"displaylogo": False, "responsive": True})


def monitoring_chart(mon: pd.DataFrame, truth: float) -> str:
    fig = go.Figure()
    fig.add_scatter(x=mon.day, y=mon.av_high_rel, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=mon.day, y=mon.av_low_rel, fill="tonexty", fillcolor="rgba(132,185,243,0.35)",
                    line=dict(width=0), name="Always-valid interval",
                    customdata=mon[["av_low_rel", "av_high_rel", "av_p"]],
                    hovertemplate="Always-valid: %{customdata[0]:+.1%} to %{customdata[1]:+.1%}, "
                                  "p = %{customdata[2]:.3f}<extra></extra>")
    fig.add_scatter(x=mon.day, y=mon.diff_rel, mode="markers", name="Daily estimate, fixed 95% CI",
                    marker=dict(color=style.INK, size=7),
                    error_y=dict(type="data", symmetric=False, array=mon.fixed_high_rel - mon.diff_rel,
                                 arrayminus=mon.diff_rel - mon.fixed_low_rel, color=style.INK, thickness=1, width=0),
                    customdata=mon[["fixed_p", "users"]],
                    hovertemplate="%{y:+.1%} (fixed p = %{customdata[0]:.3f}, %{customdata[1]:,} users)<extra></extra>")
    fig.add_hline(y=truth, line=dict(color=style.AQUA, dash="dash", width=1.5),
                  annotation_text=f"true lift {truth:+.1%}", annotation_position="top left",
                  annotation_font_color=style.AQUA)
    fig.add_hline(y=0, line=dict(color=style.INK_2, width=1))
    fig.update_yaxes(tickformat=".0%", range=[-0.1, 0.18])
    fig.update_xaxes(title="Day of experiment", dtick=1)
    return _html(fig)


def segment_chart(seg: pd.DataFrame) -> str:
    seg = seg.iloc[::-1]
    colors = [style.BLUE if p < 0.05 else style.INK_2 for p in seg.p_adjusted]
    labels = [f"{s} ({n/1000:.0f}k)" for s, n in zip(seg.segment, seg.n)]
    fig = go.Figure(go.Scatter(
        x=seg.lift, y=labels, mode="markers", marker=dict(color=colors, size=10),
        error_x=dict(type="data", symmetric=False, array=seg.lift_high - seg.lift,
                     arrayminus=seg.lift - seg.lift_low, color="#999", thickness=2, width=0),
        customdata=seg[["lift_low", "lift_high", "p_adjusted"]],
        hovertemplate="%{x:+.1%} (%{customdata[0]:+.1%} to %{customdata[1]:+.1%}), "
                      "adjusted p = %{customdata[2]:.3f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=style.INK_2, width=1))
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=style.GRID, title="Lift in watch minutes")
    fig.update_layout(hovermode="closest")
    return _html(fig)


def peeking_chart(peek: pd.DataFrame) -> str:
    fig = go.Figure()
    fig.add_scatter(x=peek.looks, y=peek.naive_fpr, name="Stop the first day p < 0.05",
                    line=dict(color=style.ORANGE, width=2), mode="lines+markers",
                    hovertemplate="%{y:.1%}<extra>Naive peeking</extra>")
    fig.add_scatter(x=peek.looks, y=peek.msprt_fpr, name="Always-valid (mSPRT)",
                    line=dict(color=style.BLUE, width=2), mode="lines+markers",
                    hovertemplate="%{y:.1%}<extra>mSPRT</extra>")
    fig.add_hline(y=0.05, line=dict(color=style.INK_2, dash="dash", width=1),
                  annotation_text="5% promised", annotation_position="top left")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(title="Daily looks at the results", dtick=1)
    return _html(fig)


def fmt_pct(x, signed=True):
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def metric_rows(r: dict) -> str:
    rows = [
        ("Watch minutes per user", "Primary", r["minutes_cuped"], "{:.1f}", "CUPED"),
        ("Watch minutes per user", "Unadjusted", r["minutes_raw"], "{:.1f}", "Same data, no CUPED"),
        ("Click-through rate", "Secondary", r["ctr_delta"], "{:.2%}", "Delta method"),
        ("Plan upgrade rate", "Secondary", r["upgrades"], "{:.2%}", ""),
        ("Cancellation rate", "Guardrail", r["cancels"], "{:.2%}", "Lower is better"),
    ]
    out = []
    for name, role, e, f, note in rows:
        sig = e["p_value"] < 0.05
        verdict = ("Up" if e["diff"] > 0 else "Down") if sig else "No clear change"
        cls = "pos" if sig and (e["diff"] > 0) != (role == "Guardrail") else ("neg" if sig else "")
        out.append(
            f"<tr><td><b>{name}</b><span>{note}</span></td><td>{role}</td>"
            f"<td>{f.format(e['control'])}</td><td>{f.format(e['treatment'])}</td>"
            f"<td class='{cls}'>{fmt_pct(e['rel_diff'])}</td>"
            f"<td>{fmt_pct(e['rel_ci_low'])} to {fmt_pct(e['rel_ci_high'])}</td>"
            f"<td>{e['p_value']:.3f}</td><td class='{cls}'>{verdict}</td></tr>")
    return "".join(out)


def main() -> None:
    r = json.loads((REPORTS / "readout.json").read_text())
    v = json.loads((REPORTS / "validation.json").read_text())
    mon = pd.DataFrame(r["monitoring"])
    seg = pd.DataFrame(r["segments"])
    peek = pd.read_csv(REPORTS / "peeking_sim.csv")
    cup = r["minutes_cuped"]
    plan = v["planning"]

    tiles = [
        (fmt_pct(cup["rel_diff"]), f"watch minutes (95% CI {fmt_pct(cup['rel_ci_low'])} to {fmt_pct(cup['rel_ci_high'])})"),
        (f"{r['cuped_variance_reduction']:.0%}", f"less variance from CUPED, so {r['cuped_variance_reduction']:.0%} fewer users needed"),
        (f"{v['peeking']['naive_fpr_14_looks']:.0%}", "false winners from daily peeking, versus "
                                                      f"{v['peeking']['msprt_fpr_14_looks']:.1%} with mSPRT"),
        (f"{r['ctr_se_ratio']:.2f}×", "how much a naive test understates click-through rate error"),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="v">{a}</div><div class="l">{b}</div></div>' for a, b in tiles)

    cards = [
        ("Daily monitoring", "Each day adds newly enrolled users. A fixed-horizon test looked like a win "
         f"on day 2 at {mon.diff_rel.iloc[1]:+.1%}, about twice the true effect. The always-valid band "
         "is what's safe to act on mid-test.", monitoring_chart(mon, r["true_minutes_lift"])),
        ("Who the lift comes from", "Each segment CUPED-adjusted; blue means significant after "
         "Benjamini-Hochberg correction for 5 comparisons.", segment_chart(seg)),
        ("Why peeking needs a sequential test", "2,000 simulated A/A tests with no real effect. "
         "Stopping at the first p < 0.05 finds a fake winner far more than 5% of the time.", peeking_chart(peek)),
    ]
    cards_html = "".join(f'<section class="card"><h2>{t}</h2><p>{d}</p>{c}</section>' for t, d, c in cards)

    calc_defaults = dict(mean=round(plan["mean"], 1), sd=round(plan["sd_raw"], 1),
                         reduction=round(r["cuped_variance_reduction"] * 100), daily=17000)

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A/B Testing Toolkit · Experiment Readout</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
:root {{ --ink:#191919; --ink2:#666; --line:#e6e6e6; --bg:#f7f7f5; --card:#fff; --accent:{style.BLUE}; --pos:#0a8f6a; --neg:#c2410c }}
* {{ box-sizing:border-box }}
body {{ margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink) }}
.wrap {{ max-width:1180px; margin:0 auto; padding:0 24px }}
header {{ padding:40px 0 8px }}
.eyebrow {{ font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--ink2); margin:0 0 8px }}
h1 {{ font-size:28px; margin:0 0 6px; letter-spacing:-.01em }}
header p {{ color:var(--ink2); margin:0; max-width:780px; line-height:1.5 }}
.decision {{ margin:20px 0 0; background:#111; color:#fff; border-radius:12px; padding:18px 20px; display:flex; gap:18px; align-items:center; flex-wrap:wrap }}
.decision .badge {{ background:#ffe600; color:#111; font-weight:800; border-radius:999px; padding:6px 14px; font-size:14px }}
.decision p {{ margin:0; line-height:1.5; max-width:900px }}
.health {{ margin:12px 0 0; font-size:13px; color:var(--ink2) }}
.health b {{ color:var(--pos) }}
.tiles {{ margin:16px 0 0; display:grid; grid-template-columns:repeat(4,1fr); gap:14px }}
.tile {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px }}
.tile .v {{ font-size:28px; font-weight:700 }} .tile .l {{ color:var(--ink2); font-size:13px; margin-top:4px; line-height:1.4 }}
.table-card {{ margin-top:16px; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; overflow-x:auto }}
table {{ width:100%; border-collapse:collapse; font-size:14px }}
th {{ text-align:left; font-size:12px; color:var(--ink2); font-weight:600; padding:8px 10px; border-bottom:1px solid var(--line) }}
td {{ padding:10px; border-bottom:1px solid var(--line); white-space:nowrap }}
td span {{ display:block; font-size:12px; color:var(--ink2) }}
.pos {{ color:var(--pos); font-weight:700 }} .neg {{ color:var(--neg); font-weight:700 }}
main {{ padding:16px 0 0; display:grid; grid-template-columns:1fr 1fr; gap:16px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 18px 6px }}
.card:first-child {{ grid-column:1 / -1 }}
.card h2, .table-card h2, .calc h2 {{ font-size:16px; margin:0 0 4px }} .card p, .calc > p {{ font-size:13px; color:var(--ink2); margin:0 0 6px; line-height:1.45 }}
.calc {{ margin:16px 0 0; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; display:grid; grid-template-columns:320px 1fr; gap:24px }}
.calc label {{ display:block; font-size:13px; color:var(--ink2); margin:12px 0 4px }}
.calc input[type=number] {{ width:100%; padding:8px 10px; border:1px solid var(--line); border-radius:8px; font:inherit }}
.calc input[type=range] {{ width:100% }}
.result {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:8px }}
.result div {{ background:var(--bg); border-radius:10px; padding:12px 14px }}
.result b {{ display:block; font-size:24px }} .result span {{ font-size:12px; color:var(--ink2) }}
footer {{ padding:24px 0 40px; color:var(--ink2); font-size:13px; line-height:1.5 }}
a {{ color:var(--accent) }}
@media (max-width:900px) {{ .tiles {{ grid-template-columns:1fr 1fr }} main, .calc {{ grid-template-columns:1fr }} }}
</style></head><body><div class="wrap">
<header><p class="eyebrow">Experiment readout · abkit</p>
<h1>Autoplay trailers on the home screen</h1>
<p>A 14-day, 50/50 test on {r['n_control'] + r['n_treatment']:,} users of a simulated streaming app. Simulated data means the
true effect is known ({r['true_minutes_lift']:+.1%} watch minutes), so every method on this page can be checked against it.</p></header>
<div class="decision"><span class="badge">Ship</span><p>Watch minutes rose {fmt_pct(cup['rel_diff'])} (95% CI {fmt_pct(cup['rel_ci_low'])} to
{fmt_pct(cup['rel_ci_high'])}) and click-through rose {fmt_pct(r['ctr_delta']['rel_diff'])}, with no significant change in upgrades or cancellations.
The gain is concentrated on TV. Without CUPED the same data reads p = {r['minutes_raw']['p_value']:.2f} and the win would have been missed.</p></div>
<p class="health">Health check: sample ratio {r['n_control']:,} vs {r['n_treatment']:,}, SRM p = {r['srm_p']:.3f} <b>passed</b> (alarm below 0.001).</p>
<div class="tiles">{tiles_html}</div>
<div class="table-card"><h2>Metrics</h2><table>
<tr><th>Metric</th><th>Role</th><th>Control</th><th>Treatment</th><th>Lift</th><th>95% CI</th><th>p</th><th>Result</th></tr>
{metric_rows(r)}</table></div>
<main>{cards_html}</main>
<section class="calc"><div><h2>Plan your own test</h2>
<p>How many users and days you need to detect a lift, and what CUPED saves.</p>
<label>Average metric per user (control)</label><input type="number" id="mean" value="{calc_defaults['mean']}" step="0.1">
<label>Standard deviation per user</label><input type="number" id="sd" value="{calc_defaults['sd']}" step="0.1">
<label>Smallest lift worth detecting: <b id="mdeL"></b></label><input type="range" id="mde" min="0.5" max="10" step="0.5" value="2">
<label>Variance removed by CUPED: <b id="redL"></b></label><input type="range" id="red" min="0" max="80" step="1" value="{calc_defaults['reduction']}">
<label>New users per day, both arms</label><input type="number" id="daily" value="{calc_defaults['daily']}" step="500">
</div><div><div class="result"><div><b id="nRaw"></b><span>users per arm without CUPED</span></div><div><b id="nCup"></b><span>users per arm with CUPED</span></div>
<div><b id="dRaw"></b><span>days without CUPED</span></div><div><b id="dCup"></b><span>days with CUPED</span></div></div>
<div id="powerPlot" style="height:240px"></div></div></section>
<footer>Code, tests and method notes: <a href="{REPO}">github.com/alexandertavidian/ab-testing-toolkit</a>.
Methods: CUPED (Deng et al., 2013), delta method for ratio metrics, mSPRT always-valid inference (Johari et al., 2017),
Benjamini-Hochberg FDR control. Built by Alexander Tavidian.</footer>
</div>
<script>
const zA = 1.959964, zB = 0.841621;
function normCdf(x){{ const t=1/(1+0.2316419*Math.abs(x)); const d=0.3989423*Math.exp(-x*x/2);
  const p=d*t*(0.3193815+t*(-0.3565638+t*(1.781478+t*(-1.821256+t*1.330274)))); return x>0?1-p:p; }}
const fmt = n => n.toLocaleString("en-US");
function update(){{
  const mean=+document.getElementById("mean").value, sd=+document.getElementById("sd").value;
  const mde=+document.getElementById("mde").value/100, red=+document.getElementById("red").value/100;
  const daily=+document.getElementById("daily").value;
  document.getElementById("mdeL").textContent=(mde*100).toFixed(1)+"%";
  document.getElementById("redL").textContent=Math.round(red*100)+"%";
  const delta=mde*mean, sdC=sd*Math.sqrt(1-red);
  const nRaw=Math.ceil(2*Math.pow((zA+zB)*sd/delta,2)), nCup=Math.ceil(2*Math.pow((zA+zB)*sdC/delta,2));
  document.getElementById("nRaw").textContent=fmt(nRaw); document.getElementById("nCup").textContent=fmt(nCup);
  document.getElementById("dRaw").textContent=Math.ceil(2*nRaw/daily); document.getElementById("dCup").textContent=Math.ceil(2*nCup/daily);
  const days=[...Array(60).keys()].map(d=>d+1);
  const pw=s=>days.map(d=>{{const n=d*daily/2, se=s*Math.sqrt(2/n); return normCdf(delta/se-zA)+normCdf(-delta/se-zA);}});
  Plotly.react("powerPlot",[
    {{x:days,y:pw(sd),name:"Without CUPED",line:{{color:"#666",width:2}},hovertemplate:"Day %{{x}}: %{{y:.0%}}<extra>Raw</extra>"}},
    {{x:days,y:pw(sdC),name:"With CUPED",line:{{color:"{style.BLUE}",width:2}},hovertemplate:"Day %{{x}}: %{{y:.0%}}<extra>CUPED</extra>"}}],
    {{margin:{{l:48,r:12,t:8,b:40}},yaxis:{{tickformat:".0%",range:[0,1.02],gridcolor:"#e6e6e6",title:"Power"}},
     xaxis:{{title:"Days running",showgrid:false}},legend:{{orientation:"h",y:1.15}},font:{{family:"Inter, system-ui, sans-serif",size:12}},
     shapes:[{{type:"line",xref:"paper",x0:0,x1:1,y0:0.8,y1:0.8,line:{{color:"#bbb",dash:"dash",width:1}}}}]}},
    {{displaylogo:false,responsive:true}});
}}
document.querySelectorAll(".calc input").forEach(el=>el.addEventListener("input",update));
update();
</script>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
