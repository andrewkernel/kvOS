/* ==========================================================================
   kvOS live visualizer
   ========================================================================== */

(() => {
  "use strict";

  const PRESET_SHORT = {
    "rag-mid-edit": "RAG Edit",
    "multi-turn-coding": "Coding",
    "needle-haystack-4k": "Needle 4K",
    "tool-compaction": "Compaction",
  };

  const state = {
    models: [],
    activeModelId: "",
    presets: [],
    activePresetId: null,
    prevSegments: [],
    segments: [],
    query: "",
    budget: 600,
    mode: "deterministic",
    optData: null,
    liveStats: null,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function fmtInt(n) {
    return n == null || isNaN(n) ? "—" : Math.round(Number(n)).toLocaleString();
  }

  function fmtMs(n) {
    return n == null || isNaN(n) ? "—" : `${Number(n).toFixed(1)} ms`;
  }

  function estTokens(text) {
    const t = String(text || "").trim();
    return t ? Math.max(1, Math.round(t.split(/\s+/).length * 1.3)) : 0;
  }

  function getActiveModel() {
    return state.models.find((m) => m.id === state.activeModelId) || state.models[0] || null;
  }

  function normSeg(s, i) {
    const text = s.text ?? s.content ?? "";
    return {
      id: s.id || `seg-${i + 1}`,
      role: s.role || "rag",
      title: s.title || s.id || `Segment ${i + 1}`,
      text,
      pinned: Boolean(s.pinned),
      is_sink: Boolean(s.is_sink),
      turn: s.turn ?? 0,
      tokens: s.tokens ?? s.token_count ?? estTokens(text),
    };
  }

  function serializeSeg(s) {
    return {
      id: s.id,
      role: s.role,
      title: s.title,
      text: s.text,
      content: s.text,
      pinned: Boolean(s.pinned),
      is_sink: Boolean(s.is_sink),
      turn: s.turn ?? 0,
      tokens: estTokens(s.text),
    };
  }

  // =========================================================================
  // 1. Header, Presets & Customize
  // =========================================================================
  function renderHardware(hwBundle) {
    if (!hwBundle) return;
    const hw = hwBundle.hardware || hwBundle;
    const rp = hwBundle.resource_plan || {};
    const brand = (hw.cpu_brand || "Apple Silicon").replace(/\(R\)|\(TM\)|CPU/g, "").trim();
    const codec = (rp.default_codec || "INT8").replace("Symmetric", "").toUpperCase();
    const tier = rp.use_direct_io ? "NVMe" : "DRAM";
    $("hw-readout").textContent = `${brand} · ${tier} ${codec}`;
  }

  function renderModels(models, activeId) {
    state.models = models || [];
    state.activeModelId = activeId || (state.models[0] ? state.models[0].id : "");
    const sel = $("model-select");
    if (!state.models.length) {
      sel.innerHTML = `<option value="">No local models</option>`;
      return;
    }
    sel.innerHTML = state.models
      .map((m) => `<option value="${esc(m.id)}">${esc(m.name)}</option>`)
      .join("");
    sel.value = state.activeModelId;
  }

  function renderPresets() {
    const wrap = $("preset-pills");
    wrap.innerHTML = state.presets
      .map((p) => {
        const label = PRESET_SHORT[p.id] || p.name || p.id;
        const active = p.id === state.activePresetId ? " active" : "";
        return `<button type="button" class="preset-btn${active}" data-preset="${esc(p.id)}">${esc(label)}</button>`;
      })
      .join("");

    wrap.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = state.presets.find((x) => x.id === btn.dataset.preset);
        if (p) applyPreset(p);
      });
    });
  }

  function renderCustomize() {
    $("query-input").value = state.query;
    $("budget-slider").value = String(state.budget);
    $("budget-val").textContent = `${fmtInt(state.budget)} tok`;
    $("mode-det").classList.toggle("active", state.mode === "deterministic");
    $("mode-hyb").classList.toggle("active", state.mode === "hybrid");
    $("customize-summary").textContent = `${fmtInt(state.budget)} tok · ${state.mode} · ${state.segments.length} segments`;

    const list = $("seg-list");
    list.innerHTML = state.segments
      .map(
        (s, i) => `
          <div class="seg-row">
            <span class="seg-role">${esc(s.role)}</span>
            <textarea class="seg-text" rows="2" data-idx="${i}">${esc(s.text)}</textarea>
            <button type="button" class="btn-secondary" style="height:36px; padding:0 12px; font-size:12px;" data-pin="${i}">${s.pinned ? "Pinned" : "Pin"}</button>
          </div>
        `
      )
      .join("");

    list.querySelectorAll(".seg-text").forEach((ta) => {
      ta.addEventListener("input", (e) => {
        state.segments[Number(e.target.dataset.idx)].text = e.target.value;
      });
    });
    list.querySelectorAll("[data-pin]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.pin);
        state.segments[idx].pinned = !state.segments[idx].pinned;
        renderCustomize();
      });
    });
  }

  function applyPreset(preset) {
    state.activePresetId = preset.id;
    state.prevSegments = (preset.prev_segments || []).map(normSeg);
    state.segments = (preset.segments || []).map(normSeg);
    state.query = preset.query || "";
    state.budget = preset.budget || 600;
    state.mode = preset.mode || "deterministic";
    state.liveStats = null;

    const totalTok = state.segments.reduce((a, s) => a + estTokens(s.text), 0);
    $("budget-slider").max = String(Math.max(1024, Math.ceil((totalTok * 1.2) / 64) * 64));

    renderPresets();
    renderCustomize();
    resetOutputs();
    runOptimize();
  }

  function resetOutputs() {
    $("opt-state").className = "output-state";
    $("opt-state").textContent = "Idle";
    $("cold-state").textContent = "Idle";
    const optEl = $("opt-text");
    const coldEl = $("cold-text");
    optEl.className = "output-body is-empty";
    coldEl.className = "output-body is-empty";
    optEl.textContent = "Run live to stream pruned and cached output";
    coldEl.textContent = "Run live to stream full-context baseline";
    $("opt-footer").textContent = "TTFT — · Prompt — · Fidelity —";
    $("cold-footer").textContent = "TTFT — · Prompt — · Baseline";
  }

  // =========================================================================
  // 2. Clean 3-Step Live Visual Canvas (Quiet Neutrals + Single Accent)
  // =========================================================================
  const Visual = (() => {
    const STEP_DUR = 3.6;
    const TOTAL_DUR = STEP_DUR * 3;

    const C = {
      bg: "#12110f",
      card: "#1c1a18",
      raised: "#262421",
      hairline: "rgba(239,233,222,0.10)",
      hairlineStrong: "rgba(239,233,222,0.20)",
      text: "#efe9de",
      secondary: "#aaa398",
      muted: "#8a847a",
      accent: "#4cc38a",
      accentSoft: "rgba(76,195,138,0.12)",
      edit: "#d99b43",
      editSoft: "rgba(217,155,67,0.12)",
      negative: "#e5484d",
    };

    const v = {
      canvas: null,
      ctx: null,
      w: 800,
      h: 224,
      dpr: 1,
      time: 0,
      lastTs: 0,
      liveMode: false,
      liveStep: 0,
      liveStepT: 0,
      live: {
        optStart: 0,
        optTtft: null,
        optTotal: 0,
        optTok: 0,
        optDone: false,
        coldStart: 0,
        coldTtft: null,
        coldTotal: 0,
        coldTok: 0,
        coldDone: false,
        speedup: null,
      },
    };

    const ease = (t) => {
      const x = Math.max(0, Math.min(1, t));
      return 1 - Math.pow(1 - x, 3);
    };

    function rrect(ctx, x, y, w, h, r) {
      const rad = Math.min(r, w / 2, h / 2);
      ctx.beginPath();
      ctx.moveTo(x + rad, y);
      ctx.arcTo(x + w, y, x + w, y + h, rad);
      ctx.arcTo(x + w, y + h, x, y + h, rad);
      ctx.arcTo(x, y + h, x, y, rad);
      ctx.arcTo(x, y, x + w, y, rad);
      ctx.closePath();
    }

    function resize() {
      if (!v.canvas) return;
      const rect = v.canvas.parentElement.getBoundingClientRect();
      v.dpr = Math.min(window.devicePixelRatio || 1, 2);
      v.w = Math.max(300, Math.floor(rect.width));
      v.h = Math.max(180, Math.floor(rect.height));
      v.canvas.width = Math.floor(v.w * v.dpr);
      v.canvas.height = Math.floor(v.h * v.dpr);
    }

    function updateCaption(step) {
      document.querySelectorAll(".step-tab").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.step) === step);
      });

      const status = $("visual-status");
      status.className = "visual-state" + (v.liveMode ? " live" : "");
      status.textContent = v.liveMode ? "Live" : "Auto";

      const pr = state.optData?.prioritization;
      const rp = state.optData?.repair_plan;
      const ex = state.optData?.execution;
      const cap = $("visual-caption");
      const met = $("visual-metric");

      if (step === 0) {
        const inp = pr?.total_input_tokens ?? 0;
        const out = pr?.total_output_tokens ?? 0;
        const dup = pr?.dedup_dropped_count ?? 0;
        cap.textContent = `Dropped ${dup} duplicate${dup === 1 ? "" : "s"} and low-salience spans`;
        met.textContent = inp ? `${fmtInt(inp)} → ${fmtInt(out)} tok` : "";
      } else if (step === 1) {
        const flops = rp?.cost_comparison?.flops_reduction_vs_cold_pct ?? 0;
        const cos = ex?.attention_fidelity?.cosine_similarity;
        cap.textContent = "Synthetic KV test · reused prefix, repaired edit, shifted suffix";
        met.textContent = `${Number(flops).toFixed(0)}% est. FLOPs saved${cos != null ? ` · ${Number(cos).toFixed(4)} cos` : ""}`;
      } else {
        const sp = v.live.speedup?.ttft_speedup ?? state.liveStats?.comparison?.ttft_speedup;
        cap.textContent = v.liveMode || state.liveStats
          ? "Measured local model TTFT"
          : "Projected from FLOPs — select Run live for real inference";
        met.textContent = sp ? `${Number(sp).toFixed(1)}× vs cold` : "";
      }
    }

    // Step 1 — Prune
    function drawPrune(ctx, w, h, p) {
      const pr = state.optData?.prioritization;
      const segs = (pr?.segments || []).slice(0, 10);
      if (!segs.length) return;

      const pad = 24;
      const gap = 8;
      const n = segs.length;
      const pillW = Math.max(44, Math.min(88, (w - pad * 2 - gap * (n - 1)) / n));
      const pillH = 44;
      const baseY = Math.round(h * 0.44 - pillH / 2);

      const slide = ease(Math.max(0, (p - 0.35) / 0.55));
      const fade = ease(Math.max(0, (p - 0.15) / 0.45));

      const keptSegs = segs.filter((s) => s.status === "kept");
      const totalKeptW = keptSegs.length * pillW + Math.max(0, keptSegs.length - 1) * gap;
      const keptStartX = (w - totalKeptW) / 2;

      const totalAllW = n * pillW + (n - 1) * gap;
      const allStartX = (w - totalAllW) / 2;

      let keptIdx = 0;
      segs.forEach((seg, i) => {
        const origX = allStartX + i * (pillW + gap);
        const kept = seg.status === "kept";
        const isDup = seg.status === "deduplicated";

        let x = origX;
        let y = baseY;
        let alpha = 1;

        if (kept) {
          const targetX = keptStartX + keptIdx * (pillW + gap);
          keptIdx++;
          x = origX + (targetX - origX) * slide;
        } else {
          y = baseY + fade * 24;
          alpha = Math.max(0.14, 1 - fade * 0.86);
        }

        ctx.save();
        ctx.globalAlpha = alpha;
        rrect(ctx, x, y, pillW, pillH, 6);
        ctx.fillStyle = kept ? C.raised : C.card;
        ctx.fill();
        ctx.strokeStyle = kept ? C.hairlineStrong : C.hairline;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.font = "400 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = kept ? C.text : C.muted;
        ctx.textAlign = "center";
        ctx.fillText(String(seg.role || "seg").slice(0, 7), x + pillW / 2, y + 19);

        ctx.font = "400 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = kept ? C.accent : isDup ? C.edit : C.muted;
        ctx.fillText(kept ? `${seg.token_count}t` : isDup ? "dup" : "drop", x + pillW / 2, y + 34);
        ctx.restore();
      });

      const inTok = pr.total_input_tokens || 0;
      const outTok = pr.total_output_tokens || 0;
      const curTok = Math.round(inTok + (outTok - inTok) * slide);
      ctx.font = "400 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      ctx.fillText(`${curTok.toLocaleString()} active tokens`, w / 2, h - 24);
      ctx.textAlign = "left";
    }

    // Step 2 — Repair (quiet neutral prefix, muted edit, accent shifted reuse, zero glow)
    function drawRepair(ctx, w, h, p) {
      const rp = state.optData?.repair_plan;
      const ops = (rp?.ops || []).slice(0, 8);
      if (!ops.length) return;

      const pad = 24;
      const usableW = w - pad * 2;
      const totalTok = Math.max(1, ops.reduce((a, o) => a + (o.len || 1), 0));
      const barY = Math.round(h * 0.44 - 24);
      const barH = 48;
      const gap = 8;

      const shiftEase = ease(Math.max(0, (p - 0.2) / 0.55));

      let cursorX = pad;
      ops.forEach((op) => {
        const frac = (op.len || 1) / totalTok;
        const bw = Math.max(52, frac * (usableW - gap * (ops.length - 1)));
        const type = op.type || "ReusePrefix";

        let fill = C.raised;
        let stroke = C.hairlineStrong;
        let label = "Prefix";
        let subColor = C.muted;
        let offsetX = 0;

        if (type === "RecomputeSpan") {
          fill = C.editSoft;
          stroke = C.edit;
          label = "Edit";
          subColor = C.edit;
        } else if (type === "RopeShiftReuse") {
          fill = C.accentSoft;
          stroke = C.accent;
          const dp = op.delta_pos ?? 0;
          label = `Shift ${dp >= 0 ? "+" : ""}${dp}`;
          subColor = C.accent;
          offsetX = (1 - shiftEase) * (dp >= 0 ? -20 : 20);
        } else if (type === "BoundaryHeal") {
          fill = C.card;
          stroke = C.hairlineStrong;
          label = "Heal";
          subColor = C.secondary;
        }

        const x = cursorX + offsetX;
        rrect(ctx, x, barY, bw, barH, 6);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = C.text;
        ctx.textAlign = "center";
        ctx.fillText(label, x + bw / 2, barY + 21);

        ctx.font = "400 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = subColor;
        ctx.fillText(`${op.len ?? 0}t`, x + bw / 2, barY + 36);

        cursorX += bw + gap;
      });

      const flops = rp.cost_comparison?.flops_reduction_vs_cold_pct ?? 0;
      const cos = state.optData?.execution?.attention_fidelity?.cosine_similarity;
      ctx.font = "400 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = C.muted;
      ctx.textAlign = "center";
      ctx.fillText(
        `${Number(flops).toFixed(1)}% est. FLOPs saved${cos != null ? `  ·  ${Number(cos).toFixed(4)} cosine` : ""}`,
        w / 2,
        h - 24
      );
      ctx.textAlign = "left";
    }

    // Step 3 — Race (two clean horizontal bars, single accent on KVOpt)
    function drawRace(ctx, w, h, p) {
      const isLive = v.liveMode;
      const st = state.liveStats;

      let optMs, coldMs, optProg, coldProg, speedup;
      if (isLive) {
        const now = performance.now();
        optMs = v.live.optTtft ?? (v.live.optStart ? now - v.live.optStart : 0);
        coldMs = v.live.coldTtft ?? (v.live.coldStart ? now - v.live.coldStart : 0);
        optProg = v.live.optDone ? 1 : v.live.optStart ? Math.min(0.92, 0.14 + v.live.optTok / 48) : 0.04;
        coldProg = v.live.coldDone ? 1 : v.live.coldStart ? Math.min(0.92, 0.08 + v.live.coldTok / 48) : 0.04;
        speedup = v.live.speedup?.ttft_speedup ?? (coldMs > 0 && optMs > 0 ? coldMs / Math.max(1, optMs) : null);
      } else if (st) {
        optMs = st.opt.ttft_ms;
        coldMs = st.cold.ttft_ms;
        const sim = p * Math.max(st.cold.total_ms || 900, 1);
        optProg = Math.min(1, sim / Math.max(st.opt.total_ms || 300, 1));
        coldProg = Math.min(1, sim / Math.max(st.cold.total_ms || 900, 1));
        speedup = st.comparison.ttft_speedup;
      } else {
        const saved = (state.optData?.repair_plan?.cost_comparison?.flops_reduction_vs_cold_pct ?? 75) / 100;
        coldMs = 480;
        optMs = Math.max(25, Math.round(coldMs * (1 - saved * 0.88)));
        const sim = p * 1000;
        optProg = Math.min(1, sim / 340);
        coldProg = Math.min(1, sim / 1000);
        speedup = coldMs / optMs;
      }

      const pad = 24;
      const barW = w - pad * 2;
      const barH = 24;

      if (speedup && speedup > 1.05) {
        ctx.font = "500 24px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
        ctx.fillStyle = C.text;
        ctx.fillText(`${Number(speedup).toFixed(1)}× faster`, pad, 44);
        ctx.font = "400 12px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = C.muted;
        ctx.fillText(isLive || st ? "TTFT vs cold baseline" : "Projected TTFT vs cold baseline", pad + 140, 43);
      }

      // Row 1: KVOpt
      const y1 = 84;
      ctx.font = "500 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      ctx.fillStyle = C.text;
      ctx.fillText("kvOS", pad, y1 - 8);
      ctx.textAlign = "right";
      ctx.font = "400 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = C.accent;
      ctx.fillText(fmtMs(optMs), pad + barW, y1 - 8);
      ctx.textAlign = "left";

      rrect(ctx, pad, y1, barW, barH, 6);
      ctx.fillStyle = C.card;
      ctx.fill();
      rrect(ctx, pad, y1, Math.max(8, barW * optProg), barH, 6);
      ctx.fillStyle = C.accent;
      ctx.fill();

      // Row 2: Cold baseline
      const y2 = 148;
      ctx.font = "400 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      ctx.fillStyle = C.secondary;
      ctx.fillText("Cold baseline", pad, y2 - 8);
      ctx.textAlign = "right";
      ctx.font = "400 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = C.secondary;
      ctx.fillText(fmtMs(coldMs), pad + barW, y2 - 8);
      ctx.textAlign = "left";

      rrect(ctx, pad, y2, barW, barH, 6);
      ctx.fillStyle = C.card;
      ctx.fill();
      rrect(ctx, pad, y2, Math.max(8, barW * coldProg), barH, 6);
      ctx.fillStyle = C.raised;
      ctx.fill();
      ctx.strokeStyle = C.hairlineStrong;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    function loop(ts) {
      if (!v.lastTs) v.lastTs = ts;
      const dt = Math.min(0.05, (ts - v.lastTs) / 1000);
      v.lastTs = ts;

      if (v.liveMode) {
        v.liveStepT += dt;
      } else {
        v.time = (v.time + dt) % TOTAL_DUR;
      }

      const step = v.liveMode ? v.liveStep : Math.min(2, Math.floor(v.time / STEP_DUR));
      const p = v.liveMode ? Math.min(1, v.liveStepT / 1.2) : (v.time - step * STEP_DUR) / STEP_DUR;

      if (v.ctx) {
        v.ctx.save();
        v.ctx.scale(v.dpr, v.dpr);
        v.ctx.fillStyle = C.bg;
        v.ctx.fillRect(0, 0, v.w, v.h);

        if (step === 0) drawPrune(v.ctx, v.w, v.h, p);
        else if (step === 1) drawRepair(v.ctx, v.w, v.h, p);
        else drawRace(v.ctx, v.w, v.h, p);
        v.ctx.restore();
      }

      updateCaption(step);
      requestAnimationFrame(loop);
    }

    return {
      init() {
        v.canvas = $("live-canvas");
        v.ctx = v.canvas.getContext("2d");
        resize();
        new ResizeObserver(resize).observe(v.canvas.parentElement);
        requestAnimationFrame(loop);
      },
      replay() {
        v.liveMode = false;
        v.time = 0;
      },
      jump(step) {
        v.liveMode = false;
        v.time = step * STEP_DUR + 0.01;
      },
      startLive() {
        v.liveMode = true;
        v.liveStep = 0;
        v.liveStepT = 0;
        v.live = {
          optStart: 0,
          optTtft: null,
          optTotal: 0,
          optTok: 0,
          optDone: false,
          coldStart: 0,
          coldTtft: null,
          coldTotal: 0,
          coldTok: 0,
          coldDone: false,
          speedup: null,
        };
      },
      setLiveStep(step) {
        v.liveStep = step;
        v.liveStepT = 0;
      },
      liveState() {
        return v.live;
      },
      endLive() {
        v.liveMode = false;
        v.time = STEP_DUR * 2 + 0.05;
      },
    };
  })();

  // =========================================================================
  // 3. API Calls (Optimize + Live SSE Token Stream)
  // =========================================================================
  async function fetchModels(profileHint = null) {
    const url = profileHint ? `/api/models?model=${encodeURIComponent(profileHint)}` : "/api/models";
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.hardware) renderHardware(data.hardware);
    if (!profileHint) renderModels(data.models, data.default_model || data.active_model_id);
  }

  async function fetchPresets() {
    const res = await fetch("/api/presets");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.presets = data.presets || [];
    if (state.presets.length) applyPreset(state.presets[0]);
  }

  async function runOptimize() {
    const model = getActiveModel();
    try {
      const res = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          segments: state.segments.map(serializeSeg),
          prev_segments: state.prevSegments.map(serializeSeg),
          query: state.query,
          budget: state.budget,
          model: model?.recommended_profile || "14b",
          mode: state.mode,
        }),
      });
      if (!res.ok) return;
      state.optData = await res.json();
      if (state.optData.hardware) renderHardware(state.optData.hardware);
      Visual.replay();
    } catch (e) {
      console.error(e);
    }
  }

  async function runLiveStream() {
    if (state.busy) return;
    const model = getActiveModel();
    if (!model) return;

    state.busy = true;
    $("btn-run-live").disabled = true;
    $("btn-replay").disabled = true;

    const optEl = $("opt-text");
    const coldEl = $("cold-text");
    optEl.className = "output-body";
    coldEl.className = "output-body is-empty";
    optEl.textContent = "";
    coldEl.textContent = "Queued";
    $("opt-state").className = "output-state accent";
    $("opt-state").textContent = "Optimizing";
    $("cold-state").textContent = "Queued";

    Visual.startLive();

    let optAcc = "";
    let coldAcc = "";
    let optStats = null;
    let coldStats = null;

    try {
      const res = await fetch("/api/run-compare-stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: model.id,
          segments: state.segments.map(serializeSeg),
          prev_segments: state.prevSegments.map(serializeSeg),
          query: state.query,
          budget: state.budget,
          model_profile: model.recommended_profile || "14b",
          mode: state.mode,
          max_tokens: 64,
          temperature: 0.0,
          warm_cache: true,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";

        for (const part of parts) {
          const line = part.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          let ev;
          try {
            ev = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }

          const ls = Visual.liveState();
          if (ev.event === "optimize") {
            state.optData = ev.optimization;
            if (state.optData?.hardware) renderHardware(state.optData.hardware);
            Visual.setLiveStep(1);
          } else if (ev.event === "optimized_start") {
            Visual.setLiveStep(2);
            ls.optStart = performance.now();
            $("opt-state").textContent = "Prefill";
          } else if (ev.event === "optimized_token") {
            if (ev.ttft_ms != null && ls.optTtft == null) ls.optTtft = ev.ttft_ms;
            ls.optTok = (ev.index ?? ls.optTok) + 1;
            optAcc += ev.token || "";
            optEl.textContent = optAcc;
            optEl.scrollTop = optEl.scrollHeight;
            $("opt-state").textContent = fmtMs(ls.optTtft);
          } else if (ev.event === "optimized_done") {
            optStats = ev.stats || {};
            ls.optDone = true;
            ls.optTtft = optStats.ttft_ms ?? ls.optTtft;
            ls.optTotal = optStats.total_ms ?? 0;
            optEl.textContent = optStats.output_text ?? optAcc;
            $("opt-state").className = "output-state accent";
            $("opt-state").textContent = fmtMs(optStats.ttft_ms);
            const cos = state.optData?.execution?.attention_fidelity?.cosine_similarity;
            const fidStr = cos != null ? `${Number(cos).toFixed(4)} cos` : "Exact";
            $("opt-footer").textContent = `TTFT ${fmtMs(optStats.ttft_ms)} · ${fmtInt(optStats.prompt_tokens)} tok · ${fidStr}`;
          } else if (ev.event === "cold_start") {
            ls.coldStart = performance.now();
            coldEl.className = "output-body";
            coldEl.textContent = "";
            $("cold-state").textContent = "Prefill";
          } else if (ev.event === "cold_token") {
            if (ev.ttft_ms != null && ls.coldTtft == null) ls.coldTtft = ev.ttft_ms;
            ls.coldTok = (ev.index ?? ls.coldTok) + 1;
            coldAcc += ev.token || "";
            coldEl.textContent = coldAcc;
            coldEl.scrollTop = coldEl.scrollHeight;
            $("cold-state").textContent = fmtMs(ls.coldTtft);
          } else if (ev.event === "cold_done") {
            coldStats = ev.stats || {};
            ls.coldDone = true;
            ls.coldTtft = coldStats.ttft_ms ?? ls.coldTtft;
            ls.coldTotal = coldStats.total_ms ?? 0;
            coldEl.textContent = coldStats.output_text ?? coldAcc;
            $("cold-state").textContent = fmtMs(coldStats.ttft_ms);
            $("cold-footer").textContent = `TTFT ${fmtMs(coldStats.ttft_ms)} · ${fmtInt(coldStats.prompt_tokens)} tok · Baseline`;
          } else if (ev.event === "complete") {
            ls.speedup = ev.comparison || {};
            state.liveStats = { opt: optStats || {}, cold: coldStats || {}, comparison: ev.comparison || {} };
            Visual.endLive();
          }
        }
      }
    } catch (err) {
      console.error(err);
      $("opt-state").textContent = "Error";
      Visual.endLive();
    } finally {
      state.busy = false;
      $("btn-run-live").disabled = false;
      $("btn-replay").disabled = false;
    }
  }

  // =========================================================================
  // 4. Event Wiring & Init
  // =========================================================================
  function wire() {
    $("btn-run-live").addEventListener("click", runLiveStream);
    $("btn-replay").addEventListener("click", () => Visual.replay());

    document.querySelectorAll(".step-tab").forEach((btn) => {
      btn.addEventListener("click", () => Visual.jump(Number(btn.dataset.step)));
    });

    $("model-select").addEventListener("change", (e) => {
      state.activeModelId = e.target.value;
      const m = getActiveModel();
      if (m) fetchModels(m.recommended_profile || "14b").catch(() => {});
    });

    $("query-input").addEventListener("input", (e) => {
      state.query = e.target.value;
    });

    $("budget-slider").addEventListener("input", (e) => {
      state.budget = Number(e.target.value);
      $("budget-val").textContent = `${fmtInt(state.budget)} tok`;
      $("customize-summary").textContent = `${fmtInt(state.budget)} tok · ${state.mode} · ${state.segments.length} segments`;
    });

    $("mode-det").addEventListener("click", () => {
      state.mode = "deterministic";
      renderCustomize();
    });
    $("mode-hyb").addEventListener("click", () => {
      state.mode = "hybrid";
      renderCustomize();
    });

    $("btn-apply-custom").addEventListener("click", () => {
      $("customize-box").open = false;
      runOptimize();
    });
  }

  async function init() {
    wire();
    Visual.init();
    try {
      await fetchModels();
      await fetchPresets();
    } catch (e) {
      $("visual-caption").textContent = "Server unavailable";
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
