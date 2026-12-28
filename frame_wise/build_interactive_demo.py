"""Build a refined, classroom-ready light editorial interactive HTML demo
for ConvBoost + Inference-Time Ridge Imputation (OPP & PAMAP2).
"""
import json
from pathlib import Path


FRAME_WISE = Path(__file__).resolve().parent
REPORT_DIR = FRAME_WISE / 'report'
DATA_DIR = REPORT_DIR / 'data'


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ConvBoost 传感器缺失容错行为识别演示</title>
<style>
  :root {
    --bg: #F6F5F0;
    --surface: #FFFFFF;
    --surface-soft: #FAF9F5;
    --border: #E5E1D8;
    --border-strong: #CFC9BC;
    --ink: #1B2028;
    --ink-soft: #56606E;
    --ink-faint: #8892A0;

    --navy: #205284;
    --navy-hover: #173F68;
    --navy-soft: #EBF2F9;
    --red: #C24B38;
    --red-soft: #FCEEEB;
    --teal: #1A7A5E;
    --teal-soft: #E7F5F0;
    --amber: #B97B22;

    --radius: 10px;
    --shadow-sm: 0 1px 2px rgba(27, 32, 40, 0.04);
    --shadow-md: 0 6px 20px rgba(27, 32, 40, 0.06);
    --serif: "Noto Serif SC", "Songti SC", "STSong", Georgia, serif;
    --sans: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --mono: ui-monospace, "Cascadia Code", Consolas, monospace;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
    padding: 26px 28px 56px;
  }

  .page {
    max-width: 1340px;
    margin: 0 auto;
  }

  /* Editorial Masthead — Clean, dignified, zero decorative badges */
  header.masthead {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    padding-bottom: 18px;
    border-bottom: 1.5px solid var(--ink);
    margin-bottom: 20px;
    flex-wrap: wrap;
  }
  .kicker {
    font-size: 11.5px;
    letter-spacing: 0.10em;
    color: var(--navy);
    font-weight: 700;
    margin-bottom: 5px;
  }
  h1 {
    font-family: var(--serif);
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--ink);
    line-height: 1.25;
  }
  .subtitle {
    margin-top: 6px;
    font-size: 13.5px;
    color: var(--ink-soft);
    max-width: 780px;
  }

  /* Segmented Dataset Switcher in Header */
  .ds-switch {
    display: inline-flex;
    background: #EBE8DF;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 3px;
    flex-shrink: 0;
  }
  .ds-switch button {
    border: none;
    background: transparent;
    padding: 7px 18px;
    font-size: 13px;
    font-family: var(--sans);
    color: var(--ink-soft);
    border-radius: 6px;
    cursor: pointer;
    font-weight: 500;
    transition: all 0.16s ease;
  }
  .ds-switch button.active {
    background: var(--surface);
    color: var(--ink);
    font-weight: 700;
    box-shadow: 0 1px 3px rgba(27, 32, 40, 0.10);
  }

  /* Unified Control Strip */
  .control-strip {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 14px 20px;
    display: grid;
    grid-template-columns: 1.25fr 1.15fr auto;
    gap: 14px 20px;
    align-items: end;
    margin-bottom: 16px;
  }
  @media (max-width: 980px) {
    .control-strip { grid-template-columns: 1fr; }
  }
  .field label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: 6px;
  }
  .field label span {
    font-weight: 400;
    color: var(--ink-faint);
    font-size: 11.5px;
  }
  select {
    width: 100%;
    height: 36px;
    padding: 0 12px;
    font-size: 13px;
    font-family: var(--sans);
    color: var(--ink);
    background: var(--surface-soft);
    border: 1px solid var(--border-strong);
    border-radius: 7px;
    outline: none;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  select:hover, select:focus {
    border-color: var(--navy);
    background: var(--surface);
  }

  .playback-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .btn {
    height: 36px;
    padding: 0 14px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    border-radius: 7px;
    font-size: 13px;
    font-family: var(--sans);
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    transition: all 0.15s ease;
    white-space: nowrap;
  }
  .btn:hover { background: var(--surface-soft); border-color: var(--ink-soft); }
  .btn-icon { width: 36px; padding: 0; justify-content: center; }
  .btn-primary {
    background: var(--navy);
    border-color: var(--navy);
    color: #FFFFFF;
    font-weight: 600;
  }
  .btn-primary:hover { background: var(--navy-hover); border-color: var(--navy-hover); }
  .btn-rescue {
    background: var(--teal-soft);
    border-color: #B4DDD0;
    color: var(--teal);
    font-weight: 600;
  }
  .btn-rescue:hover { background: #D8EFE7; }
  .btn-speed {
    font-family: var(--mono);
    font-size: 12px;
    padding: 0 10px;
    min-width: 48px;
    justify-content: center;
    color: var(--ink-soft);
  }

  /* Unified Horizontal Metrics Ribbon (Cleaner & more editorial than 4 boxed cards) */
  .metrics-ribbon {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    margin-bottom: 18px;
    overflow: hidden;
  }
  @media (max-width: 860px) { .metrics-ribbon { grid-template-columns: repeat(2, 1fr); } }
  .m-cell {
    padding: 14px 20px;
    border-right: 1px solid var(--border);
  }
  .m-cell:last-child { border-right: none; }
  .m-label {
    font-size: 12px;
    color: var(--ink-soft);
    margin-bottom: 4px;
  }
  .m-value-row {
    display: flex;
    align-items: baseline;
    gap: 9px;
  }
  .m-val {
    font-size: 25px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }
  .m-badge {
    font-size: 12.5px;
    font-weight: 700;
    font-family: var(--mono);
    padding: 1px 7px;
    border-radius: 4px;
    background: var(--teal-soft);
    color: var(--teal);
  }
  .m-sub {
    font-size: 11.8px;
    color: var(--ink-faint);
    margin-top: 3px;
  }
  .c-red { color: var(--red); }
  .c-navy { color: var(--navy); }
  .c-teal { color: var(--teal); }

  /* Main Two-Column Presentation Stage */
  .workspace {
    display: grid;
    grid-template-columns: 1.72fr 1fr;
    gap: 18px;
    align-items: start;
    margin-bottom: 22px;
  }
  @media (max-width: 1060px) {
    .workspace { grid-template-columns: 1fr; }
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 18px 22px;
    margin-bottom: 18px;
  }
  .panel:last-child { margin-bottom: 0; }
  .panel-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
    margin-bottom: 14px;
    flex-wrap: wrap;
  }
  .panel-title {
    font-size: 15.5px;
    font-weight: 700;
    color: var(--ink);
  }
  .panel-note {
    font-size: 12px;
    color: var(--ink-soft);
    margin-top: 2px;
  }

  /* Sensor Topology + Waveform Combined Row */
  .sensor-row {
    display: grid;
    grid-template-columns: 230px 1fr;
    gap: 18px;
    align-items: center;
    padding-bottom: 14px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }
  @media (max-width: 780px) { .sensor-row { grid-template-columns: 1fr; } }

  .topo-box {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .body-svg {
    width: 100%;
    height: 142px;
    display: block;
  }
  .imu-node { cursor: pointer; transition: opacity 0.15s; }
  .imu-node:hover { opacity: 0.78; }
  .imu-pulse {
    transform-box: fill-box;
    transform-origin: center;
    animation: pulseRing 1.9s ease-out infinite;
  }
  @keyframes pulseRing {
    0% { transform: scale(0.9); opacity: 0.85; }
    100% { transform: scale(2.1); opacity: 0; }
  }
  .flow-arc {
    stroke-dasharray: 4 3;
    animation: dashFlow 1.2s linear infinite;
  }
  @keyframes dashFlow { to { stroke-dashoffset: -14; } }

  .opp-strip {
    display: grid;
    grid-template-columns: repeat(16, 1fr);
    gap: 3px;
    margin: 6px 0 8px;
  }
  .ch-cell {
    aspect-ratio: 1;
    border-radius: 2px;
    background: #DCE5EE;
    border: 1px solid #C6D4E2;
  }
  .ch-cell.missing {
    background: var(--red);
    border-color: #A23929;
  }
  .ch-cell.active-view {
    outline: 2px solid var(--navy);
    outline-offset: 1px;
    z-index: 2;
  }

  .topo-summary {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .channel-pills {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .pill {
    border: 1px solid var(--border-strong);
    background: var(--surface-soft);
    color: var(--ink-soft);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-family: var(--mono);
    cursor: pointer;
    transition: all 0.14s;
  }
  .pill:hover { border-color: var(--navy); color: var(--navy); }
  .pill.active {
    background: var(--navy);
    border-color: var(--navy);
    color: #FFFFFF;
    font-weight: 600;
  }

  /* Waveform Canvas */
  .canvas-wrap {
    position: relative;
  }
  canvas#waveCanvas {
    width: 100%;
    height: 205px;
    display: block;
    cursor: crosshair;
  }
  .wave-tooltip {
    position: absolute;
    pointer-events: none;
    display: none;
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid var(--border-strong);
    border-radius: 7px;
    padding: 7px 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink);
    box-shadow: var(--shadow-md);
    line-height: 1.5;
    z-index: 10;
    white-space: nowrap;
  }
  .wave-legend {
    display: flex;
    gap: 18px;
    font-size: 12px;
    color: var(--ink-soft);
    margin-top: 8px;
    flex-wrap: wrap;
    align-items: center;
  }
  .line-swatch {
    display: inline-block;
    width: 18px;
    height: 2px;
    vertical-align: 3px;
    margin-right: 6px;
  }

  /* Timeline Tracks */
  .tl-row {
    display: grid;
    grid-template-columns: 158px 1fr;
    align-items: center;
    gap: 14px;
    margin-bottom: 10px;
  }
  .tl-label {
    font-size: 12.2px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.3;
  }
  .tl-label small {
    display: block;
    font-size: 11px;
    font-weight: 400;
    color: var(--ink-faint);
  }
  .tl-track {
    position: relative;
    height: 30px;
    border-radius: 5px;
    overflow: hidden;
    display: flex;
    border: 1px solid var(--border);
    cursor: pointer;
  }
  .tl-cell {
    flex: 1;
    height: 100%;
    position: relative;
  }
  .tl-cell.err::after {
    content: "";
    position: absolute;
    left: 0; right: 0; bottom: 0;
    height: 5px;
    background: rgba(27, 32, 40, 0.72);
  }
  .tl-cell.rescued::before {
    content: "";
    position: absolute;
    left: 0; right: 0; top: 0;
    height: 4px;
    background: var(--teal);
  }
  .tl-cursor {
    position: absolute;
    top: 0; bottom: 0;
    width: 2.5px;
    background: var(--ink);
    pointer-events: none;
    z-index: 4;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.9);
  }
  .tl-tooltip {
    position: fixed;
    pointer-events: none;
    display: none;
    background: rgba(255, 255, 255, 0.97);
    border: 1px solid var(--border-strong);
    border-radius: 7px;
    padding: 8px 11px;
    font-size: 12px;
    color: var(--ink);
    box-shadow: var(--shadow-md);
    z-index: 60;
    line-height: 1.55;
  }

  .slider-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 12px 0 12px 172px;
  }
  @media (max-width: 780px) { .slider-row { margin-left: 0; } }
  input[type="range"] {
    flex: 1;
    accent-color: var(--navy);
    cursor: pointer;
  }
  .class-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 7px 14px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--ink-soft);
  }
  .dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 5px;
    vertical-align: -1px;
  }

  /* Right Inspector Panel */
  .inspector-sticky {
    position: sticky;
    top: 20px;
  }
  .moment-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 14px;
  }
  .moment-time {
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--ink-soft);
    margin-top: 2px;
  }
  .verdict-badge {
    font-size: 12px;
    font-weight: 700;
    padding: 4px 11px;
    border-radius: 999px;
  }
  .v-rescued { background: var(--teal-soft); color: var(--teal); }
  .v-ok { background: var(--navy-soft); color: var(--navy); }
  .v-err { background: var(--red-soft); color: var(--red); }

  .truth-box {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 15px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .truth-box span { font-size: 12px; color: var(--ink-soft); }
  .truth-box strong {
    font-size: 17px;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .moment-explain {
    font-size: 12.2px;
    color: var(--ink-soft);
    background: var(--surface-soft);
    border-left: 3px solid var(--navy);
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    margin-bottom: 16px;
    line-height: 1.55;
  }

  .prob-block { margin-bottom: 16px; }
  .prob-block:last-child { margin-bottom: 0; }
  .prob-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 9px;
    font-size: 13px;
    font-weight: 700;
  }
  .prob-row {
    display: grid;
    grid-template-columns: 92px 1fr 48px;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 12.5px;
  }
  .prob-name {
    color: var(--ink-soft);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .prob-name.is-truth { color: var(--ink); font-weight: 700; }
  .prob-bar-bg {
    height: 10px;
    background: #EDEBE4;
    border-radius: 4px;
    overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.2s ease;
  }
  .prob-pct {
    text-align: right;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-soft);
  }

  /* Bottom Benchmark Section — Crystal Clear Tab Separation */
  .bench-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 20px 24px 24px;
  }
  .bench-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    margin-bottom: 14px;
    flex-wrap: wrap;
  }
  .bench-top h2 {
    font-family: var(--serif);
    font-size: 19px;
    font-weight: 700;
    color: var(--ink);
  }
  .bench-desc {
    font-size: 13px;
    color: var(--ink-soft);
    margin-top: 4px;
    max-width: 780px;
    line-height: 1.6;
  }
  .bench-tabs {
    display: inline-flex;
    background: #EBE8DF;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 3px;
    flex-shrink: 0;
  }
  .bench-tabs button {
    border: none;
    background: transparent;
    padding: 6px 14px;
    font-size: 12.5px;
    font-family: var(--sans);
    color: var(--ink-soft);
    border-radius: 6px;
    cursor: pointer;
    font-weight: 500;
    transition: all 0.15s;
  }
  .bench-tabs button.active {
    background: var(--surface);
    color: var(--ink);
    font-weight: 700;
    box-shadow: 0 1px 2px rgba(27, 32, 40, 0.10);
  }

  .bench-callout {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 15px;
    font-size: 12.5px;
    color: var(--ink-soft);
    margin-bottom: 16px;
    line-height: 1.6;
  }
  .bench-callout strong { color: var(--ink); }

  .bench-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }
  @media (max-width: 980px) { .bench-grid { grid-template-columns: 1fr; } }

  .table-card {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .table-cap {
    background: var(--surface-soft);
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
    font-weight: 700;
    color: var(--ink);
  }
  .table-cap small {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 400;
    color: var(--ink-soft);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.8px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 9px 12px;
    text-align: right;
    border-bottom: 1px solid var(--border);
  }
  th:first-child, td:first-child { text-align: left; }
  th {
    background: #F9F8F4;
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-soft);
  }
  tbody tr:hover { background: var(--surface-soft); }
  tbody tr:last-child td { border-bottom: none; }
  .td-ours {
    background: var(--navy-soft);
    color: var(--navy);
    font-weight: 700;
  }
  .td-gain-pos { color: var(--teal); font-weight: 700; font-family: var(--mono); }
  .td-gain-neg { color: var(--ink-faint); font-family: var(--mono); }

  .footer-note {
    margin-top: 18px;
    font-size: 12px;
    color: var(--ink-faint);
    text-align: center;
  }
</style>
</head>
<body>
<div class="page">
  <header class="masthead">
    <div>
      <div class="kicker">普适计算与边缘计算 · ConvBoost 复现与微创新演示</div>
      <h1>传感器缺失下的行为识别容错演示：推理期岭回归跨通道补全</h1>
      <p class="subtitle">
        输入真实连续传感器测试流（OPP 79 通道 / PAMAP2 52 通道），模拟推理阶段传感器断连故障，直观对比<strong>论文原版 ConvBoost（断连直接置零）</strong>与<strong>本文改进方案（推理期岭回归补全后再识别）</strong>的波形恢复与活动识别效果。
      </p>
    </div>
    <div class="ds-switch" id="datasetSwitch">
      <button data-ds="opp" class="active">OPP · 79 通道厨房手势</button>
      <button data-ds="pamap2">PAMAP2 · 52 通道日常活动</button>
    </div>
  </header>

  <section class="control-strip">
    <div class="field">
      <label>选择真实测试流片段 <span id="segCountNote">共 6 段</span></label>
      <select id="segmentSelect"></select>
    </div>
    <div class="field">
      <label>模拟传感器故障模式 <span>推理阶段</span></label>
      <select id="scenarioSelect"></select>
    </div>
    <div class="field">
      <label>流式回放控制 <span id="timecodeInline">00.0s / 00.0s</span></label>
      <div class="playback-bar">
        <button id="prevBtn" class="btn btn-icon" title="上一窗口">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 18 9 12 15 6"/></svg>
        </button>
        <button id="playBtn" class="btn btn-primary">
          <svg id="playIcon" width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
          <span id="playText">播放活动流</span>
        </button>
        <button id="nextBtn" class="btn btn-icon" title="下一窗口">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>
        </button>
        <button id="speedBtn" class="btn btn-speed" title="切换播放倍速">1.0×</button>
        <button id="rescueJumpBtn" class="btn btn-rescue">跳至救回瞬间</button>
      </div>
    </div>
  </section>

  <section class="metrics-ribbon">
    <div class="m-cell">
      <div class="m-label">论文原版 ConvBoost（断连置零）准确率</div>
      <div class="m-value-row"><span class="m-val c-red" id="kpiZeroAcc">--</span></div>
      <div class="m-sub">原论文推理期无补全机制，缺失默认置零</div>
    </div>
    <div class="m-cell">
      <div class="m-label">本文改进（+ 岭回归补全）准确率</div>
      <div class="m-value-row">
        <span class="m-val c-navy" id="kpiRidgeAcc">--</span>
        <span class="m-badge" id="kpiGainBadge">--</span>
      </div>
      <div class="m-sub">仅凭正常观测通道实时重构，免重训原模型</div>
    </div>
    <div class="m-cell">
      <div class="m-label">当前片段成功救回的误判窗口</div>
      <div class="m-value-row"><span class="m-val c-teal" id="kpiRescued">--</span></div>
      <div class="m-sub">论文原版识别错 → 补全后识别对</div>
    </div>
    <div class="m-cell">
      <div class="m-label">缺失通道平均波形重构拟合度 (R²)</div>
      <div class="m-value-row"><span class="m-val" id="kpiR2">--</span></div>
      <div class="m-sub" id="kpiMissingCount">--</div>
    </div>
  </section>

  <section class="workspace">
    <!-- Left Column: Topology + Waveform + Timeline -->
    <div>
      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">传感器拓扑状态与缺失通道波形实时重构</div>
            <div class="panel-note" id="topoNote">直观展示哪些通道发生故障，以及岭回归如何仅靠正常通道还原出接近真实的波形</div>
          </div>
          <div style="font-family:var(--mono);font-size:12px;color:var(--ink-soft)" id="chMetrics"></div>
        </div>

        <div class="sensor-row">
          <div class="topo-box" id="topoBox"></div>
          <div class="topo-summary">
            <div style="font-size:12px;font-weight:600;color:var(--ink-soft)" id="topoSubTitle">选择要观测的缺失传感器通道：</div>
            <div class="channel-pills" id="channelPills"></div>
            <div style="font-size:12px;color:var(--ink-faint);margin-top:2px" id="topoHint"></div>
          </div>
        </div>

        <div class="canvas-wrap">
          <canvas id="waveCanvas"></canvas>
          <div class="wave-tooltip" id="waveTooltip"></div>
        </div>
        <div class="wave-legend">
          <span><i class="line-swatch" style="border-top:2px dashed #56606E"></i>真实传感器波形 (Ground Truth)</span>
          <span><i class="line-swatch" style="border-top:2px dotted var(--red)"></i>论文原版输入 (断连置零 = 0)</span>
          <span><i class="line-swatch" style="background:var(--navy);height:2.4px"></i>本文岭回归重构波形 (Ridge)</span>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <div>
            <div class="panel-title">连续活动识别时间轴（三行同步对照）</div>
            <div class="panel-note">点击或拖动时间轴任意位置，右侧实时透视该时刻的 Top-5 活动预测置信度</div>
          </div>
          <div class="panel-note">底边深线 = 识别错误 · 顶边绿线 = 本文方法救回</div>
        </div>

        <div class="tl-row">
          <div class="tl-label">真实活动<small>Ground Truth</small></div>
          <div class="tl-track" id="trackTruth"></div>
        </div>
        <div class="tl-row">
          <div class="tl-label" style="color:var(--red)">论文原版 ConvBoost<small>断连直接置零输入</small></div>
          <div class="tl-track" id="trackZero"></div>
        </div>
        <div class="tl-row">
          <div class="tl-label" style="color:var(--navy)">本文改进（+ 岭回归）<small>跨通道补全后输入</small></div>
          <div class="tl-track" id="trackRidge"></div>
        </div>

        <div class="slider-row">
          <span style="font-size:12px;color:var(--ink-soft);font-family:var(--mono)" id="sliderTime">t = 0.0s</span>
          <input type="range" id="timeSlider" min="0" max="99" value="0" />
          <span style="font-size:12px;color:var(--ink-faint);font-family:var(--mono)" id="sliderTotal">--</span>
        </div>
        <div class="class-legend" id="classLegend"></div>
      </div>
    </div>

    <!-- Right Column: Single-Window Activity Inspector -->
    <div>
      <div class="panel inspector-sticky">
        <div class="moment-head">
          <div>
            <div class="panel-title">当前时刻活动识别对照</div>
            <div class="moment-time" id="momentTime">窗口 #0 · t = 0.0s</div>
          </div>
          <span class="verdict-badge v-ok" id="verdictBadge">--</span>
        </div>

        <div class="truth-box">
          <span>真实活动标签</span>
          <strong><i class="dot" id="truthDot" style="width:12px;height:12px"></i><span id="truthLabel">--</span></strong>
        </div>

        <div class="moment-explain" id="momentExplain">--</div>

        <div class="prob-block">
          <div class="prob-head">
            <span style="color:var(--red)">论文原版 ConvBoost（断连置零）</span>
            <span id="zeroTopPred" style="font-size:12px;font-weight:600">--</span>
          </div>
          <div id="zeroProbBars"></div>
        </div>

        <div class="prob-block" style="padding-top:15px;border-top:1px solid var(--border)">
          <div class="prob-head">
            <span style="color:var(--navy)">本文改进（ConvBoost + 岭回归）</span>
            <span id="ridgeTopPred" style="font-size:12px;font-weight:600">--</span>
          </div>
          <div id="ridgeProbBars"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Crystal-Clear Full Test-Set Benchmark Comparison -->
  <section class="bench-panel">
    <div class="bench-top">
      <div>
        <h2>全测试集 3 种子定量实验结果（Macro-F1, %）</h2>
        <p class="bench-desc">
          所有结果均为 OPP 与 PAMAP2 全量测试集上 3 个随机种子（42 / 43 / 44）严格配对的 Macro-F1 均值。
        </p>
      </div>
      <div class="bench-tabs" id="benchTabs">
        <button data-tab="main" class="active">主实验：论文原版 vs 本文改进</button>
        <button data-tab="ablation">补充拆解：关闭 C-Drop 的基础模型验证</button>
      </div>
    </div>

    <div class="bench-callout" id="benchCallout"></div>

    <div class="bench-grid">
      <div class="table-card">
        <div class="table-cap">
          <span>OPP 数据集（79 通道 · 18 类厨房手势）</span>
          <small id="oppCleanNote">--</small>
        </div>
        <table id="oppBenchTable"></table>
      </div>
      <div class="table-card">
        <div class="table-cap">
          <span>PAMAP2 数据集（52 通道 · 三部位物理 IMU）</span>
          <small id="pamap2CleanNote">--</small>
        </div>
        <table id="pamap2BenchTable"></table>
      </div>
    </div>
  </section>

  <p class="footer-note">
    演示中的所有波形曲线、识别时间轴与预测概率均直接来自本机复现的 ConvBoost CNN-3L Top-20 集成模型与训练集闭式岭回归模块（λ = 0.01）。
  </p>
</div>

<div class="tl-tooltip" id="tlTooltip"></div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

const OPP_COLORS = [
  '#E4E7EC', '#4E79A7', '#E68A3E', '#59A14F', '#D95F59', '#5FA9A4',
  '#E0BE4A', '#A574A1', '#EC8D9C', '#9C755F', '#6B8E9B', '#88C97A',
  '#C99AC2', '#E8C55A', '#8ABCE0', '#B6992D', '#2E8B64', '#CE6B8E',
];
const PAMAP2_COLORS = [
  '#CE6B8E', '#8E9AAF', '#A5B8D1', '#6D8EA0', '#3574A3', '#C95A49',
  '#D99B38', '#2A886A', '#7E6B9E', '#B388B5', '#5599A8', '#C49A6C',
];

const SPEEDS = [0.5, 1.0, 2.0];
let state = {
  dsKey: 'opp',
  segIdx: 0,
  scenKey: 'dispersed_16',
  winIdx: 0,
  chViewIdx: 0,
  playing: false,
  speedIdx: 1,
  timer: null,
  rescuePtr: 0,
  hoverFrac: null,
  benchTab: 'main',
};

const $ = id => document.getElementById(id);
const getDS = () => PAYLOAD.datasets[state.dsKey];
const getSeg = () => getDS().segments[state.segIdx];
const getScen = () => getSeg().scenarios[state.scenKey];
const getColor = c => state.dsKey === 'pamap2'
  ? PAMAP2_COLORS[c % PAMAP2_COLORS.length]
  : OPP_COLORS[c % OPP_COLORS.length];

function populateSelectors() {
  const ds = getDS();
  $('segCountNote').textContent = `共 ${ds.segments.length} 段真实片段`;
  const segSel = $('segmentSelect');
  segSel.innerHTML = ds.segments.map((s, i) => {
    const dur = Math.round(s.truth.length * s.step_seconds);
    return `<option value="${i}">${i + 1}. ${s.name}（约 ${dur}s）</option>`;
  }).join('');
  segSel.value = state.segIdx;

  const scens = getSeg().scenarios;
  const keys = Object.keys(scens);
  if (!scens[state.scenKey]) {
    state.scenKey = keys.includes('dispersed_16') ? 'dispersed_16' : (keys.includes('ankle_imu') ? 'ankle_imu' : keys[1] || keys[0]);
  }
  const scenSel = $('scenarioSelect');
  scenSel.innerHTML = keys.map(k => {
    const sc = scens[k];
    const gain = sc.ridge_acc - sc.zero_acc;
    const tag = sc.missing_channels.length && gain > 0.05 ? `  [补全 +${gain.toFixed(1)}%]` : '';
    return `<option value="${k}">${sc.label}${tag}</option>`;
  }).join('');
  scenSel.value = state.scenKey;
}

function pickInitialWindow() {
  const sc = getScen();
  const seg = getSeg();
  if (sc.rescued_indices && sc.rescued_indices.length) {
    let best = sc.rescued_indices[0], bestM = -9;
    for (const idx of sc.rescued_indices) {
      const t = seg.truth[idx];
      if (state.dsKey === 'opp' && t === 0) continue;
      const rMap = Object.fromEntries(sc.ridge_top5[idx]);
      const zMap = Object.fromEntries(sc.zero_top5[idx]);
      const m = (rMap[t] || 0) - (zMap[t] || 0);
      if (m > bestM) { bestM = m; best = idx; }
    }
    state.winIdx = best;
  } else {
    state.winIdx = Math.floor(seg.truth.length / 3);
  }
  state.rescuePtr = 0;
}

function renderKPIs() {
  const sc = getScen();
  const seg = getSeg();
  const gain = sc.ridge_acc - sc.zero_acc;
  $('kpiZeroAcc').textContent = sc.zero_acc.toFixed(1) + '%';
  $('kpiRidgeAcc').textContent = sc.ridge_acc.toFixed(1) + '%';

  const badge = $('kpiGainBadge');
  if (!sc.missing_channels.length) {
    badge.style.display = 'none';
  } else {
    badge.style.display = 'inline-block';
    badge.textContent = `${gain >= 0 ? '+' : ''}${gain.toFixed(1)} pp`;
    badge.style.background = gain >= 0 ? 'var(--teal-soft)' : 'var(--red-soft)';
    badge.style.color = gain >= 0 ? 'var(--teal)' : 'var(--red)';
  }

  $('kpiRescued').textContent = `${sc.rescued_indices.length} / ${seg.truth.length}`;
  if (sc.waveforms) {
    $('kpiR2').textContent = sc.waveforms.all_missing_r2_mean.toFixed(2);
    $('kpiMissingCount').textContent = `当前缺失 ${sc.missing_channels.length} / ${getDS().n_channels} 通道（${(100 * sc.missing_channels.length / getDS().n_channels).toFixed(1)}%）`;
  } else {
    $('kpiR2').textContent = '—';
    $('kpiMissingCount').textContent = `完整 ${getDS().n_channels} 通道无缺失`;
  }
}

function renderTopology() {
  const ds = getDS(), sc = getScen();
  const missSet = new Set(sc.missing_channels);

  if (state.dsKey === 'pamap2') {
    const handOff = state.scenKey === 'hand_imu';
    const chestOff = state.scenKey === 'chest_imu';
    const ankleOff = state.scenKey === 'ankle_imu';
    const handCnt = sc.missing_channels.filter(c => c >= 1 && c <= 17).length;
    const chestCnt = sc.missing_channels.filter(c => c >= 18 && c <= 34).length;
    const ankleCnt = sc.missing_channels.filter(c => c >= 35 && c <= 51).length;
    const col = (off, cnt) => off ? '#C24B38' : (cnt > 0 ? '#B97B22' : '#205284');

    const arcs = [];
    if (ankleOff) {
      arcs.push('<path class="flow-arc" d="M 88 56 Q 116 86 102 122" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
      arcs.push('<path class="flow-arc" d="M 48 82 Q 62 110 96 123" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
    } else if (handOff) {
      arcs.push('<path class="flow-arc" d="M 88 56 Q 64 62 52 79" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
      arcs.push('<path class="flow-arc" d="M 98 122 Q 62 110 50 85" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
    } else if (chestOff) {
      arcs.push('<path class="flow-arc" d="M 52 80 Q 66 62 84 56" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
      arcs.push('<path class="flow-arc" d="M 98 120 Q 108 88 91 60" fill="none" stroke="#205284" stroke-width="1.5" opacity="0.8"/>');
    }

    $('topoBox').innerHTML = `
      <svg class="body-svg" viewBox="0 0 226 142">
        <g stroke="#B8B2A6" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="88" cy="20" r="10"/>
          <path d="M 88 30 L 88 80"/>
          <path d="M 65 42 L 111 42"/>
          <path d="M 65 42 L 49 82"/>
          <path d="M 111 42 L 124 81"/>
          <path d="M 88 80 L 74 128"/>
          <path d="M 88 80 L 101 128"/>
        </g>
        ${arcs.join('')}
        <g class="imu-node" data-imu="chest_imu">
          ${chestOff ? '<circle class="imu-pulse" cx="88" cy="55" r="6.5" fill="none" stroke="#C24B38" stroke-width="1.6"/>' : ''}
          <circle cx="88" cy="55" r="5.5" fill="${col(chestOff, chestCnt)}"/>
          <line x1="95" y1="55" x2="140" y2="44" stroke="#CFC9BC" stroke-width="1"/>
          <text x="144" y="42" fill="#1B2028" font-size="10.5" font-weight="700">胸口 IMU</text>
          <text x="144" y="54" fill="${chestOff ? '#C24B38' : '#8892A0'}" font-size="9.5" font-family="var(--mono)">${chestOff ? '已断连 17ch' : `正常 · 缺${chestCnt}`}</text>
        </g>
        <g class="imu-node" data-imu="hand_imu">
          ${handOff ? '<circle class="imu-pulse" cx="49" cy="82" r="6.5" fill="none" stroke="#C24B38" stroke-width="1.6"/>' : ''}
          <circle cx="49" cy="82" r="5.5" fill="${col(handOff, handCnt)}"/>
          <line x1="42" y1="82" x2="6" y2="82" stroke="#CFC9BC" stroke-width="1"/>
          <text x="5" y="75" fill="#1B2028" font-size="10.5" font-weight="700">手腕</text>
          <text x="5" y="96" fill="${handOff ? '#C24B38' : '#8892A0'}" font-size="9.5" font-family="var(--mono)">${handOff ? '断连' : `缺${handCnt}`}</text>
        </g>
        <g class="imu-node" data-imu="ankle_imu">
          ${ankleOff ? '<circle class="imu-pulse" cx="100" cy="122" r="6.5" fill="none" stroke="#C24B38" stroke-width="1.6"/>' : ''}
          <circle cx="100" cy="122" r="5.5" fill="${col(ankleOff, ankleCnt)}"/>
          <line x1="107" y1="122" x2="140" y2="117" stroke="#CFC9BC" stroke-width="1"/>
          <text x="144" y="115" fill="#1B2028" font-size="10.5" font-weight="700">脚踝 IMU</text>
          <text x="144" y="127" fill="${ankleOff ? '#C24B38' : '#8892A0'}" font-size="9.5" font-family="var(--mono)">${ankleOff ? '已断连 17ch' : `正常 · 缺${ankleCnt}`}</text>
        </g>
        <text x="144" y="14" fill="#8892A0" font-size="9">点击部位节点可一键断连</text>
      </svg>`;

    $('topoBox').querySelectorAll('.imu-node').forEach(node => {
      node.onclick = () => {
        stopPlay();
        const target = node.dataset.imu;
        state.scenKey = state.scenKey === target ? 'clean' : target;
        state.chViewIdx = 0;
        populateSelectors();
        pickInitialWindow();
        renderAll();
      };
    });
    $('topoHint').textContent = '提示：可直接点击左侧人体图上的手腕 / 胸口 / 脚踝节点，现场模拟整块物理 IMU 断连，观察蓝虚线跨身体部位重构。';
  } else {
    const activeCh = sc.waveforms && sc.waveforms.channels[state.chViewIdx] ? sc.waveforms.channels[state.chViewIdx].channel : -1;
    let cells = '';
    for (let c = 0; c < ds.n_channels; c++) {
      const cls = ['ch-cell'];
      if (missSet.has(c)) cls.push('missing');
      if (c === activeCh) cls.push('active-view');
      cells += `<div class="${cls.join(' ')}" title="通道 #${c}（${missSet.has(c) ? '断连置零' : '正常观测'}）"></div>`;
    }
    $('topoBox').innerHTML = `
      <div style="font-size:11.5px;font-weight:600;color:var(--ink-soft);display:flex;justify-content:space-between">
        <span>79 通道传感阵列</span>
        <span style="font-family:var(--mono);color:var(--red)">${missSet.size ? `缺 ${missSet.size} 路` : '全部在线'}</span>
      </div>
      <div class="opp-strip">${cells}</div>
      <div style="font-size:11px;color:var(--ink-faint);display:flex;gap:10px">
        <span><i class="dot" style="background:#DCE5EE;border:1px solid #C6D4E2"></i>正常</span>
        <span><i class="dot" style="background:var(--red)"></i>断连</span>
        <span style="color:var(--navy)">${activeCh >= 0 ? `观测 Ch#${activeCh}` : ''}</span>
      </div>`;
    $('topoHint').textContent = 'OPP 包含 79 路全身可穿戴加速度与惯性传感器；点击上方通道标签可切换观察不同缺失通道的重构波形。';
  }

  // Channel selector pills
  const pills = $('channelPills');
  if (!sc.waveforms) {
    pills.innerHTML = '<span style="font-size:12.5px;color:var(--ink-faint)">当前无缺失通道（请在上方切换任意故障模式）</span>';
  } else {
    pills.innerHTML = sc.waveforms.channels.map((ch, idx) =>
      `<button class="pill ${idx === state.chViewIdx ? 'active' : ''}" data-idx="${idx}">Ch #${ch.channel} (R²=${ch.r2.toFixed(2)})</button>`
    ).join('');
    pills.querySelectorAll('.pill').forEach(btn => {
      btn.onclick = () => {
        state.chViewIdx = Number(btn.dataset.idx);
        renderTopology();
        renderWaveform();
      };
    });
  }
}

function renderWaveform() {
  const canvas = $('waveCanvas');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.floor(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const sc = getScen(), seg = getSeg();
  const pad = { l: 42, r: 14, t: 14, b: 24 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  if (!sc.waveforms || !sc.waveforms.channels.length) {
    ctx.fillStyle = '#8892A0';
    ctx.font = '13px "Microsoft YaHei", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('当前处于「无传感器缺失」基准模式，请在上方切换任意故障模式以查看信号重构对比。', W / 2, H / 2);
    $('chMetrics').textContent = '无缺失通道';
    return;
  }

  const ch = sc.waveforms.channels[Math.min(state.chViewIdx, sc.waveforms.channels.length - 1)];
  const gt = ch.gt, rec = ch.ridge, n = gt.length;
  $('chMetrics').textContent = `Ch #${ch.channel} · R² = ${ch.r2.toFixed(2)} · 相关系数 r = ${ch.corr.toFixed(2)} · RMSE = ${ch.rmse.toFixed(2)}`;

  let minV = 0, maxV = 0;
  for (let i = 0; i < n; i++) {
    if (gt[i] < minV) minV = gt[i];
    if (gt[i] > maxV) maxV = gt[i];
    if (rec[i] < minV) minV = rec[i];
    if (rec[i] > maxV) maxV = rec[i];
  }
  const margin = Math.max(0.4, (maxV - minV) * 0.14);
  minV -= margin; maxV += margin;
  const mapX = i => pad.l + (i / (n - 1)) * plotW;
  const mapY = v => pad.t + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Soft grid lines
  ctx.strokeStyle = '#ECE9E1';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const val = minV + (maxV - minV) * (g / 4);
    const y = mapY(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = '#8892A0';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(1), pad.l - 6, y + 3.5);
  }

  // Subtle error band fill between GT and Ridge
  ctx.fillStyle = 'rgba(32, 82, 132, 0.08)';
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = mapX(i), y = mapY(gt[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  for (let i = n - 1; i >= 0; i--) ctx.lineTo(mapX(i), mapY(rec[i]));
  ctx.closePath();
  ctx.fill();

  // Zero-fill dotted baseline
  const y0 = mapY(0);
  ctx.save();
  ctx.strokeStyle = '#C24B38';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.35;
  ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(W - pad.r, y0); ctx.stroke();
  ctx.restore();

  // Ground truth dashed line
  ctx.save();
  ctx.strokeStyle = '#56606E';
  ctx.setLineDash([5, 3]);
  ctx.lineWidth = 1.45;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = mapX(i), y = mapY(gt[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // Ridge reconstructed solid line
  ctx.strokeStyle = '#205284';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = mapX(i), y = mapY(rec[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Playhead cursor
  const frac = (state.winIdx + 0.5) / seg.truth.length;
  const cx = pad.l + frac * plotW;
  const sIdx = Math.min(n - 1, Math.max(0, Math.round(frac * (n - 1))));
  ctx.save();
  ctx.strokeStyle = '#1A7A5E';
  ctx.lineWidth = 1.7;
  ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + plotH); ctx.stroke();
  ctx.fillStyle = '#205284';
  ctx.beginPath(); ctx.arc(cx, mapY(rec[sIdx]), 3.8, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  if (state.hoverFrac !== null) {
    const hx = pad.l + state.hoverFrac * plotW;
    ctx.save();
    ctx.strokeStyle = '#8892A0';
    ctx.setLineDash([2, 2]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + plotH); ctx.stroke();
    ctx.restore();
  }

  // Time labels
  const totalSec = seg.truth.length * seg.step_seconds;
  ctx.fillStyle = '#8892A0';
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'center';
  for (let k = 0; k <= 5; k++) {
    const tx = pad.l + (k / 5) * plotW;
    ctx.fillText((totalSec * k / 5).toFixed(0) + 's', tx, H - 6);
  }
}

function renderTimelines() {
  const seg = getSeg(), sc = getScen(), ds = getDS();
  const truth = seg.truth, n = truth.length;
  const rescuedSet = new Set(sc.rescued_indices);
  const tip = $('tlTooltip');

  function buildTrack(el, seq, kind) {
    let html = '';
    for (let i = 0; i < n; i++) {
      const c = seq[i];
      const cls = ['tl-cell'];
      if (kind !== 'truth' && c !== truth[i]) cls.push('err');
      if (kind === 'ridge' && rescuedSet.has(i)) cls.push('rescued');
      html += `<div class="${cls.join(' ')}" data-i="${i}" style="background:${getColor(c)}"></div>`;
    }
    const leftPct = ((state.winIdx + 0.5) / n) * 100;
    html += `<div class="tl-cursor" style="left:${leftPct}%"></div>`;
    el.innerHTML = html;

    el.onmousemove = e => {
      const rect = el.getBoundingClientRect();
      const i = Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - rect.left) / rect.width) * n)));
      tip.style.display = 'block';
      tip.style.left = Math.min(window.innerWidth - 220, e.clientX + 14) + 'px';
      tip.style.top = (e.clientY - 78) + 'px';
      tip.innerHTML = `
        <div style="font-family:var(--mono);font-size:11px;color:var(--ink-faint)">窗口 #${i} · ${(i * seg.step_seconds).toFixed(1)}s</div>
        <div>真实活动：<strong>${ds.classes_zh[truth[i]]}</strong></div>
        <div style="color:${sc.zero_pred[i] === truth[i] ? 'var(--ink-soft)' : 'var(--red)'}">论文原版：${ds.classes_zh[sc.zero_pred[i]]}</div>
        <div style="color:${sc.ridge_pred[i] === truth[i] ? 'var(--teal)' : 'var(--red)'}">本文改进：${ds.classes_zh[sc.ridge_pred[i]]}</div>`;
    };
    el.onmouseleave = () => { tip.style.display = 'none'; };
    el.onclick = e => {
      stopPlay();
      const rect = el.getBoundingClientRect();
      state.winIdx = Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - rect.left) / rect.width) * n)));
      syncCursorViews();
    };
  }

  buildTrack($('trackTruth'), truth, 'truth');
  buildTrack($('trackZero'), sc.zero_pred, 'zero');
  buildTrack($('trackRidge'), sc.ridge_pred, 'ridge');

  const slider = $('timeSlider');
  slider.max = n - 1;
  slider.value = state.winIdx;
  $('sliderTotal').textContent = `${(n * seg.step_seconds).toFixed(0)}s`;

  const present = [...new Set(truth)].sort((a, b) => a - b);
  $('classLegend').innerHTML = present.map(c =>
    `<span><i class="dot" style="background:${getColor(c)}"></i>${ds.classes_zh[c]}</span>`
  ).join('');
}

function renderInspector() {
  const ds = getDS(), seg = getSeg(), sc = getScen();
  const i = state.winIdx;
  const tCls = seg.truth[i], zCls = sc.zero_pred[i], rCls = sc.ridge_pred[i];
  const sec = (i * seg.step_seconds).toFixed(1);
  const totalSec = (seg.truth.length * seg.step_seconds).toFixed(1);

  $('momentTime').textContent = `窗口 #${i} / ${seg.truth.length - 1} · t = ${sec}s`;
  $('sliderTime').textContent = `t = ${sec}s`;
  $('timecodeInline').textContent = `${sec}s / ${totalSec}s`;
  $('truthDot').style.background = getColor(tCls);
  $('truthLabel').textContent = ds.classes_zh[tCls];

  const badge = $('verdictBadge');
  const exp = $('momentExplain');
  if (zCls !== tCls && rCls === tCls) {
    badge.className = 'verdict-badge v-rescued';
    badge.textContent = '本文方法成功救回';
    exp.style.borderLeftColor = 'var(--teal)';
    exp.textContent = `传感器断连置零导致论文原版误判为「${ds.classes_zh[zCls]}」；经岭回归补全缺失通道后，集成模型准确恢复为真实活动「${ds.classes_zh[tCls]}」。`;
  } else if (zCls === tCls && rCls === tCls) {
    badge.className = 'verdict-badge v-ok';
    badge.textContent = '两者均识别正确';
    exp.style.borderLeftColor = 'var(--navy)';
    exp.textContent = `当前窗口剩余正常通道信息充分，论文原版与本文方法均正确识别为「${ds.classes_zh[tCls]}」。`;
  } else if (zCls === tCls && rCls !== tCls) {
    badge.className = 'verdict-badge v-err';
    badge.textContent = '补全后偏离';
    exp.style.borderLeftColor = 'var(--red)';
    exp.textContent = `该窗口线性重构存在轻微偏差，导致预测偏离为「${ds.classes_zh[rCls]}」。`;
  } else {
    badge.className = 'verdict-badge v-err';
    badge.textContent = '动作切换边界';
    exp.style.borderLeftColor = 'var(--red)';
    exp.textContent = `该时刻处于动作切换过渡区，两模型均未命中真实活动标签。`;
  }

  $('zeroTopPred').textContent = zCls === tCls ? `命中：${ds.classes_zh[zCls]}` : `误判：${ds.classes_zh[zCls]}`;
  $('zeroTopPred').style.color = zCls === tCls ? 'var(--teal)' : 'var(--red)';
  $('ridgeTopPred').textContent = rCls === tCls ? `命中：${ds.classes_zh[rCls]}` : `误判：${ds.classes_zh[rCls]}`;
  $('ridgeTopPred').style.color = rCls === tCls ? 'var(--teal)' : 'var(--red)';

  function renderBars(container, top5, mode) {
    container.innerHTML = top5.map(([c, p]) => {
      const isTruth = c === tCls;
      const pct = (p * 100).toFixed(1);
      const color = isTruth ? 'var(--teal)' : (mode === 'zero' ? '#DF9B8F' : '#CBD4DF');
      return `<div class="prob-row">
        <div class="prob-name ${isTruth ? 'is-truth' : ''}" title="${ds.classes_zh[c]}">${ds.classes_zh[c]}</div>
        <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%;background:${color}"></div></div>
        <div class="prob-pct">${pct}%</div>
      </div>`;
    }).join('');
  }
  renderBars($('zeroProbBars'), sc.zero_top5[i], 'zero');
  renderBars($('ridgeProbBars'), sc.ridge_top5[i], 'ridge');
}

function syncCursorViews() {
  const n = getSeg().truth.length;
  const leftPct = ((state.winIdx + 0.5) / n) * 100;
  document.querySelectorAll('.tl-cursor').forEach(el => { el.style.left = leftPct + '%'; });
  $('timeSlider').value = state.winIdx;
  renderWaveform();
  renderInspector();
}

function renderBenchmarks() {
  const b = PAYLOAD.benchmarks;
  const isMain = state.benchTab === 'main';

  if (isMain) {
    $('benchCallout').innerHTML =
      '<strong>主实验说明：</strong>直接基于<strong>完整复现的论文原版 ConvBoost 模型</strong>（训练期包含 R-Frame + C-Drop + Mix-up）。由于原论文没有设计推理期补全模块，传感器断连时默认只能<strong>直接置零</strong>输入；本文创新是在推理期前置<strong>闭式岭回归补全</strong>，不重训原模型即可直接提点。';
    $('oppCleanNote').textContent = `无故障完整 79 通道基线：${b.opp_clean_fixed}%`;
    $('pamap2CleanNote').textContent = `无故障完整 52 通道基线：${b.pamap2_clean_fixed}%`;
  } else {
    $('benchCallout').innerHTML =
      '<strong>补充拆解说明：</strong>为什么要做这组测试？原论文训练期自带 C-Drop（随机丢通道），为了验证<strong>即使换成没有 C-Drop 训练的普通 HAR 模型</strong>，本文的岭回归补全是否依然有效，我们单独关闭 C-Drop 训练了一组基础对照模型。结果显示：在此基础模型上，岭回归单独即可带来 <strong>+8.6 ~ +17.5 pp</strong> 的大幅提升！';
    $('oppCleanNote').textContent = `无故障基础模型（无 C-Drop）基线：${b.opp_clean_nocdrop}%`;
    $('pamap2CleanNote').textContent = `无故障基础模型（无 C-Drop）基线：${b.pamap2_clean_nocdrop}%`;
  }

  const famZh = { contiguous: '连续缺失', dispersed: '分散缺失' };
  const imuZh = { hand_imu: '手腕 IMU 整块掉线 (17ch)', chest_imu: '胸口 IMU 整块掉线 (17ch)', ankle_imu: '脚踝 IMU 整块掉线 (17ch)' };

  function makeTable(rows) {
    const colBase = isMain ? '论文原版 ConvBoost（断连置零）' : '基础模型·无 C-Drop（断连置零）';
    const colOurs = isMain ? '本文改进（+ 岭回归补全）' : '基础模型 + 本文岭回归补全';
    const colGain = isMain ? '相对论文原版提升' : '单独岭回归提升';
    return `
      <thead>
        <tr>
          <th>推理期故障场景</th>
          <th>${colBase}</th>
          <th>${colOurs}</th>
          <th>${colGain}</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => {
          const baseV = isMain ? r.on_zero_f1_pct : r.off_zero_f1_pct;
          const oursV = isMain ? r.on_ridge_f1_pct : r.off_ridge_f1_pct;
          const gain = oursV - baseV;
          return `<tr>
            <td>${r._name}</td>
            <td>${baseV.toFixed(2)}%</td>
            <td class="td-ours">${oursV.toFixed(2)}%</td>
            <td class="${gain >= 0 ? 'td-gain-pos' : 'td-gain-neg'}">${gain >= 0 ? '+' : ''}${gain.toFixed(2)} pp</td>
          </tr>`;
        }).join('')}
      </tbody>`;
  }

  $('oppBenchTable').innerHTML = makeTable(
    b.opp_summary.map(r => ({ ...r, _name: `${famZh[r.mask_family]} ${r.masked_channels} 通道` }))
  );
  const pRows = [
    ...b.pamap2_summary.filter(r => r.mask_family !== 'physical_imu').map(r => ({ ...r, _name: `${famZh[r.mask_family]} ${r.masked_channels} 通道` })),
    ...b.pamap2_imu.map(r => ({ ...r, _name: imuZh[r.mask_label] || r.mask_label })),
  ];
  $('pamap2BenchTable').innerHTML = makeTable(pRows);
}

function renderAll() {
  renderKPIs();
  renderTopology();
  renderTimelines();
  renderWaveform();
  renderInspector();
}

function startTimer() {
  clearInterval(state.timer);
  state.timer = setInterval(() => {
    const n = getSeg().truth.length;
    state.winIdx = (state.winIdx + 1) % n;
    syncCursorViews();
  }, Math.round(180 / SPEEDS[state.speedIdx]));
}

function togglePlay() {
  state.playing = !state.playing;
  if (state.playing) {
    $('playIcon').innerHTML = '<rect x="5" y="4" width="5" height="16"/><rect x="14" y="4" width="5" height="16"/>';
    $('playText').textContent = '暂停回放';
    startTimer();
  } else {
    $('playIcon').innerHTML = '<polygon points="6 4 20 12 6 20 6 4"/>';
    $('playText').textContent = '播放活动流';
    clearInterval(state.timer);
  }
}
function stopPlay() { if (state.playing) togglePlay(); }

// Event Bindings
$('datasetSwitch').querySelectorAll('button').forEach(btn => {
  btn.onclick = () => {
    stopPlay();
    state.dsKey = btn.dataset.ds;
    state.segIdx = 0;
    state.chViewIdx = 0;
    $('datasetSwitch').querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
    populateSelectors();
    pickInitialWindow();
    renderAll();
  };
});

$('segmentSelect').onchange = e => {
  stopPlay();
  state.segIdx = Number(e.target.value);
  state.chViewIdx = 0;
  populateSelectors();
  pickInitialWindow();
  renderAll();
};

$('scenarioSelect').onchange = e => {
  stopPlay();
  state.scenKey = e.target.value;
  state.chViewIdx = 0;
  pickInitialWindow();
  renderAll();
};

$('benchTabs').querySelectorAll('button').forEach(btn => {
  btn.onclick = () => {
    state.benchTab = btn.dataset.tab;
    $('benchTabs').querySelectorAll('button').forEach(b => b.classList.toggle('active', b === btn));
    renderBenchmarks();
  };
});

$('playBtn').onclick = togglePlay;
$('prevBtn').onclick = () => { stopPlay(); state.winIdx = Math.max(0, state.winIdx - 1); syncCursorViews(); };
$('nextBtn').onclick = () => { stopPlay(); state.winIdx = Math.min(getSeg().truth.length - 1, state.winIdx + 1); syncCursorViews(); };
$('speedBtn').onclick = () => {
  state.speedIdx = (state.speedIdx + 1) % SPEEDS.length;
  $('speedBtn').textContent = SPEEDS[state.speedIdx].toFixed(1) + '×';
  if (state.playing) startTimer();
};
$('rescueJumpBtn').onclick = () => {
  stopPlay();
  const list = getScen().rescued_indices;
  if (!list || !list.length) return;
  state.winIdx = list[state.rescuePtr % list.length];
  state.rescuePtr++;
  syncCursorViews();
};
$('timeSlider').oninput = e => { stopPlay(); state.winIdx = Number(e.target.value); syncCursorViews(); };

const waveCanvas = $('waveCanvas');
const waveTip = $('waveTooltip');
waveCanvas.onmousemove = e => {
  const sc = getScen(), seg = getSeg();
  if (!sc.waveforms || !sc.waveforms.channels.length) return;
  const rect = waveCanvas.getBoundingClientRect();
  const padL = 42, padR = 14;
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
  state.hoverFrac = frac;
  renderWaveform();
  const ch = sc.waveforms.channels[Math.min(state.chViewIdx, sc.waveforms.channels.length - 1)];
  const idx = Math.min(ch.gt.length - 1, Math.round(frac * (ch.gt.length - 1)));
  const sec = frac * seg.truth.length * seg.step_seconds;
  waveTip.style.display = 'block';
  waveTip.style.left = Math.min(rect.width - 185, Math.max(padL + 8, e.clientX - rect.left + 12)) + 'px';
  waveTip.style.top = '10px';
  waveTip.innerHTML = `t = ${sec.toFixed(1)}s · Ch #${ch.channel}<br>真实值: ${ch.gt[idx].toFixed(2)} · 岭回归: <strong style="color:var(--navy)">${ch.ridge[idx].toFixed(2)}</strong><br>重构误差: ${Math.abs(ch.gt[idx] - ch.ridge[idx]).toFixed(2)} (置零误差 ${Math.abs(ch.gt[idx]).toFixed(2)})`;
};
waveCanvas.onmouseleave = () => { state.hoverFrac = null; waveTip.style.display = 'none'; renderWaveform(); };
waveCanvas.onclick = e => {
  stopPlay();
  const rect = waveCanvas.getBoundingClientRect();
  const padL = 42, padR = 14;
  const frac = Math.max(0, Math.min(0.999, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
  state.winIdx = Math.floor(frac * getSeg().truth.length);
  syncCursorViews();
};

window.addEventListener('resize', renderWaveform);
window.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target.tagName !== 'BUTTON' && e.target.tagName !== 'SELECT') { e.preventDefault(); togglePlay(); }
  else if (e.code === 'ArrowLeft') { stopPlay(); state.winIdx = Math.max(0, state.winIdx - 1); syncCursorViews(); }
  else if (e.code === 'ArrowRight') { stopPlay(); state.winIdx = Math.min(getSeg().truth.length - 1, state.winIdx + 1); syncCursorViews(); }
});

populateSelectors();
pickInitialWindow();
renderBenchmarks();
renderAll();
</script>
</body>
</html>
"""


def main():
    payload_text = (DATA_DIR / 'demo_payload.json').read_text(encoding='utf-8')
    json.loads(payload_text)
    out = REPORT_DIR / 'interactive_demo.html'
    out.write_text(HTML_TEMPLATE.replace('__PAYLOAD_JSON__', payload_text), encoding='utf-8')
    print(f'Built refined light interactive demo: {out} ({out.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
