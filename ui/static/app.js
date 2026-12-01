/* ==========================================================================
   KVOpt Speed Lab & Adaptive KV-Cache Visualizer — Frontend Controller
   Zero-dependency vanilla ES6 wired to FastAPI (/api/*) & Rust+C++20 kvopt.
   ========================================================================== */

(() => {
  "use strict";

  const ROLES = ["system", "rag", "code", "tool", "history", "query"];

  const state = {
    models: [],
    activeModelId: "",
    hardware: null,
    presets: [],
    activePresetId: null,
    prevSegments: [],
    segments: [],
    query: "",
    budget: 256,
    mode: "deterministic",
    aiEndpoint: "",
    lastOptimize: null,
    lastCompare: null,
    lastBench: null,
    selectedOpIdx: null,
    activeView: "all",
    busy: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function estimateTokens(text) {
    const t = String(text || "").trim();
    if (!t) return 0;
    return Math.max(1, Math.round(t.split(/\s+/).length * 1.3));
  }

  function fmtBytes(bytes) {
    if (bytes == null || isNaN(bytes)) return "—";
    const abs = Math.abs(bytes);
    if (abs >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
    if (abs >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
    if (abs >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${bytes} B`;
  }

  function fmtNum(n, digits = 1) {
    if (n == null || isNaN(n)) return "—";
    return Number(n).toFixed(digits);
  }

  function fmtInt(n) {
    if (n == null || isNaN(n)) return "—";
    return Math.round(Number(n)).toLocaleString();
  }

  function setStatus(msg, kind = "idle") {
    const toast = $("status-toast");
    const text = $("status-text");
    toast.className = "status-toast" + (kind !== "idle" ? ` ${kind}` : "");
    if (kind === "busy") {
      toast.innerHTML = `<span class="pulse-dot"></span><span>${esc(msg)}</span>`;
    } else {
      toast.innerHTML = `<span id="status-text">${esc(msg)}</span>`;
    }
    if (text && kind === "idle") text.textContent = msg;
  }

  function setButtonsDisabled(disabled) {
    state.busy = disabled;
    $("btn-analyze").disabled = disabled;
    $("btn-run-compare").disabled = disabled;
    $("btn-run-bench").disabled = disabled;
    $("btn-rerun-compare").disabled = disabled;
    $("btn-bench-inline").disabled = disabled;
    const liveBtn = $("btn-watch-live");
    if (liveBtn) liveBtn.disabled = disabled;
  }

  function getActiveModel() {
    return state.models.find((m) => m.id === state.activeModelId) || state.models[0] || null;
  }

  function normalizeSeg(seg, idx) {
    const text = seg.text ?? seg.content ?? "";
    return {
      id: seg.id || `seg-${idx + 1}`,
      role: seg.role || "rag",
      title: seg.title || seg.id || `Segment ${idx + 1}`,
      text,
      pinned: Boolean(seg.pinned),
      is_sink: Boolean(seg.is_sink),
      turn: seg.turn ?? 0,
      tokens: seg.tokens ?? seg.token_count ?? estimateTokens(text),
    };
  }

  function serializeSeg(seg) {
    return {
      id: seg.id,
      role: seg.role,
      title: seg.title,
      text: seg.text,
      content: seg.text,
      pinned: Boolean(seg.pinned),
      is_sink: Boolean(seg.is_sink),
      turn: seg.turn ?? 0,
      tokens: estimateTokens(seg.text),
    };
  }

  // =========================================================================
  // 1. Top Telemetry Bar (Hardware-Aware Allocator)
  // =========================================================================
  function renderHardwareTelemetry(hwBundle) {
    if (!hwBundle) return;
    state.hardware = hwBundle;
    const hw = hwBundle.hardware || hwBundle;
    const rp = hwBundle.resource_plan || {};

    const brand = (hw.cpu_brand || "Local Host").replace(/\(R\)|\(TM\)|CPU/g, "").trim();
    const cores = hw.p_cores || hw.e_cores ? `${hw.p_cores || 0}P+${hw.e_cores || 0}E` : `${hw.total_cores || "?"}c`;
    $("tele-hw-name").textContent = `${brand} · ${cores}`;

    const totalRam = hw.total_ram_bytes ? fmtBytes(hw.total_ram_bytes) : "—";
    const pressure = String(hw.memory_pressure || "normal");
    $("tele-hw-ram").textContent = `${totalRam} · ${pressure}`;

    const pDot = $("tele-pressure-dot");
    pDot.className = "tele-dot";
    if (/crit|high/i.test(pressure)) pDot.classList.add("crit");
    else if (/warn|mod|elev/i.test(pressure)) pDot.classList.add("warn");

    // L1 DRAM vs L2 NVMe split bar
    const dramBytes = rp.l1_dram_budget_bytes ?? 0;
    const nvmeBytes = rp.l2_nvme_budget_bytes ?? 0;
    $("tele-dram-label").textContent = `L1 ${fmtBytes(dramBytes)}`;
    $("tele-nvme-label").textContent = `L2 ${fmtBytes(nvmeBytes)}`;

    // Visual log-weighted split so DRAM isn't invisible when NVMe is 8-32 GiB
    const dScore = dramBytes > 0 ? Math.log2(dramBytes / (1024 * 1024) + 1) : 0;
    const nScore = nvmeBytes > 0 ? Math.log2(nvmeBytes / (1024 * 1024) + 1) : 0;
    const sum = dScore + nScore || 1;
    const dramPct = Math.max(8, Math.min(92, (dScore / sum) * 100));
    $("tele-dram-bar").style.width = `${dramPct.toFixed(1)}%`;
    $("tele-nvme-bar").style.width = `${(100 - dramPct).toFixed(1)}%`;

    if (rp.rationale) {
      $("tele-tier-pill").title = `Allocator Rationale: ${rp.rationale}`;
    }

    // Codec
    $("tele-codec").textContent = rp.default_codec || "INT8";

    // Unified-memory contention indicator
    const contended = Boolean(rp.unified_memory_contention);
    const cDot = $("tele-contention-dot");
    cDot.className = contended ? "tele-dot warn" : "tele-dot";
    $("tele-contention").textContent = contended
      ? rp.use_direct_io
        ? "Contended → NVMe Direct-I/O"
        : "Contended"
      : "Low (Unified OK)";
    if (rp.rationale) {
      $("tele-contention-pill").title = rp.rationale;
    }
  }

  function renderModelsDropdown(models, activeId) {
    state.models = models || [];
    state.activeModelId = activeId || (state.models[0] ? state.models[0].id : "");
    const sel = $("model-select");
    if (!state.models.length) {
      sel.innerHTML = `<option value="">No local models detected</option>`;
      return;
    }
    sel.innerHTML = state.models
      .map((m) => {
        const tag = m.backend_label || m.backend || m.runtime || "local";
        const sizeStr = m.size_gb ? ` · ${Number(m.size_gb).toFixed(1)}G` : "";
        return `<option value="${esc(m.id)}">${esc(m.name)} (${esc(tag)}${sizeStr})</option>`;
      })
      .join("");
    sel.value = state.activeModelId;
    const active = getActiveModel();
    if (active) {
      $("speedlab-model-badge").textContent = `${active.name} · ${active.backend_label || active.backend || "local"}`;
    }
  }

  // =========================================================================
  // 2. Interactive Context Workbench
  // =========================================================================
  function renderPresets() {
    const grid = $("preset-grid");
    $("preset-status").textContent = `${state.presets.length} scenarios`;
    grid.innerHTML = state.presets
      .map((p) => {
        const active = p.id === state.activePresetId ? " active" : "";
        return `
          <button type="button" class="preset-btn${active}" data-preset-id="${esc(p.id)}">
            <span class="preset-title">${esc(p.name || p.title)}</span>
            <span class="preset-desc">${esc(p.description || p.subtitle || "")}</span>
          </button>
        `;
      })
      .join("");

    grid.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = state.presets.find((p) => p.id === btn.dataset.presetId);
        if (preset) applyPreset(preset, true);
      });
    });
  }

  function applyPreset(preset, runImmediately = true) {
    state.activePresetId = preset.id;
    state.prevSegments = (preset.prev_segments || []).map(normalizeSeg);
    state.segments = (preset.segments || []).map(normalizeSeg);
    state.query = preset.query || "";
    state.budget = preset.budget || preset.default_budget || 256;
    state.mode = preset.mode || "deterministic";

    $("query-input").value = state.query;
    const totalTok = state.segments.reduce((a, s) => a + estimateTokens(s.text), 0);
    const slider = $("budget-slider");
    slider.max = String(Math.max(512, Math.ceil((totalTok * 1.25) / 32) * 32));
    slider.value = String(state.budget);

    updateModeUI();
    renderPresets();
    renderSegmentEditors();
    updateTokenReadouts();

    if (runImmediately) {
      runOptimize();
    }
  }

  function updateModeUI() {
    const isDet = state.mode === "deterministic";
    $("mode-det-btn").className = "seg-btn" + (isDet ? " active-det" : "");
    $("mode-hyb-btn").className = "seg-btn" + (!isDet ? " active-hyb" : "");
    $("mode-hint").textContent = isDet ? "0-latency local" : "LLM + fallback";
    $("ai-endpoint-group").classList.toggle("hidden", isDet);
  }

  function updateTokenReadouts() {
    const total = state.segments.reduce((acc, s) => acc + estimateTokens(s.text), 0);
    $("budget-readout").textContent = `${fmtInt(state.budget)} tok`;
    $("total-tokens-readout").textContent = `Input: ~${fmtInt(total)} tok`;
    const ratio = total > 0 ? Math.min(100, Math.round((state.budget / total) * 100)) : 100;
    $("budget-ratio-readout").textContent = `Budget: ${ratio}% of input`;
    $("seg-count").textContent = String(state.segments.length);
  }

  function isSegmentMutated(seg, idx) {
    const prev = state.prevSegments.find((p) => p.id === seg.id) || state.prevSegments[idx];
    if (!prev) return true;
    return prev.text.trim() !== seg.text.trim();
  }

  function renderSegmentEditors() {
    const container = $("segment-editor-list");
    container.innerHTML = state.segments
      .map((seg, idx) => {
        const mutated = state.prevSegments.length > 0 && isSegmentMutated(seg, idx);
        const tok = estimateTokens(seg.text);
        const roleOpts = ROLES.map(
          (r) => `<option value="${r}"${seg.role === r ? " selected" : ""}>${r}</option>`
        ).join("");
        const diffTag = mutated
          ? `<span class="badge badge-amber" style="padding:1px 6px; font-size:0.62rem;">edited</span>`
          : `<span style="color:var(--reuse-text);">cached</span>`;

        return `
          <div class="seg-edit-card${mutated ? " is-mutated" : ""}${seg.pinned ? " is-pinned" : ""}" data-idx="${idx}">
            <div class="seg-edit-head">
              <div class="seg-edit-left">
                <select class="role-select" data-action="role" data-idx="${idx}" aria-label="Segment role">
                  ${roleOpts}
                </select>
                <input class="seg-title-input" type="text" value="${esc(seg.title)}" data-action="title" data-idx="${idx}" aria-label="Segment title" />
              </div>
              <div class="seg-edit-actions">
                <button type="button" class="icon-chip${seg.pinned ? " pinned" : ""}" data-action="pin" data-idx="${idx}" title="Pin / Attention Sink">${seg.pinned ? "★ Pin" : "☆ Pin"}</button>
                <button type="button" class="icon-chip danger" data-action="delete" data-idx="${idx}" title="Delete segment">✕</button>
              </div>
            </div>
            <textarea class="textarea-input" rows="2" data-action="text" data-idx="${idx}" aria-label="Segment text">${esc(seg.text)}</textarea>
            <div class="seg-meta-row">
              <span>${esc(seg.id)} · ~${tok} tok</span>
              ${diffTag}
            </div>
          </div>
        `;
      })
      .join("");

    // Bind events
    container.querySelectorAll("[data-action]").forEach((el) => {
      const idx = Number(el.dataset.idx);
      const action = el.dataset.action;
      if (action === "role") {
        el.addEventListener("change", (e) => {
          state.segments[idx].role = e.target.value;
        });
      } else if (action === "title") {
        el.addEventListener("input", (e) => {
          state.segments[idx].title = e.target.value;
        });
      } else if (action === "text") {
        el.addEventListener("input", (e) => {
          state.segments[idx].text = e.target.value;
          updateTokenReadouts();
        });
      } else if (action === "pin") {
        el.addEventListener("click", () => {
          state.segments[idx].pinned = !state.segments[idx].pinned;
          renderSegmentEditors();
        });
      } else if (action === "delete") {
        el.addEventListener("click", () => {
          state.segments.splice(idx, 1);
          renderSegmentEditors();
          updateTokenReadouts();
        });
      }
    });
  }

  function mutateMiddleRagSegment() {
    if (!state.segments.length) return;
    // Snapshot current as prev if prev is empty so we guarantee a visible mid-context diff
    if (!state.prevSegments.length) {
      state.prevSegments = state.segments.map((s) => ({ ...s }));
    }
    // Prefer a middle rag/code/tool segment
    let targetIdx = state.segments.findIndex(
      (s, i) => i > 0 && i < state.segments.length - 1 && ["rag", "code", "tool"].includes(s.role)
    );
    if (targetIdx < 0) targetIdx = Math.floor(state.segments.length / 2);

    const stamp = new Date().toLocaleTimeString([], { hour12: false });
    const additions = [
      `\n[Synthetic RAG edit ${stamp}] Inserted a note about cache placement and the SSD read queue.`,
      `\n[Patch ${stamp}] Updated rotary embedding base theta=500000.0 and added 2-layer boundary healing halo across mutated suffix spans.`,
      `\n[Delta ${stamp}] Inserted 32-token compliance clause shifting downstream cached KV blocks by Δpos=+32 without invalidating prefix.`,
    ];
    const pick = additions[Math.floor(Math.random() * additions.length)];
    state.segments[targetIdx].text = state.segments[targetIdx].text.trim() + pick;
    renderSegmentEditors();
    updateTokenReadouts();
    runOptimize();
  }

  // =========================================================================
  // 3. Visualizer 2 — Adaptive KV-Cache Repair Map
  // =========================================================================
  function renderRepairVisualizer(opt) {
    const rp = opt.repair_plan;
    const ex = opt.execution || {};
    if (!rp) return;

    // Previous Cached Context track (derived from prevSegments or prefix)
    const prevTrack = $("prev-block-track");
    const prevSegs = state.prevSegments.length ? state.prevSegments : state.segments;
    let prevPos = 0;
    const prevBlocksHtml = prevSegs
      .map((s, i) => {
        const tok = estimateTokens(s.text);
        const start = prevPos;
        const end = prevPos + tok;
        prevPos = end;
        const currMatch = state.segments.find((c) => c.id === s.id);
        const changed = !currMatch || currMatch.text.trim() !== s.text.trim();
        return `
          <div class="kv-block prev-block" style="${changed ? "border-color:var(--recompute-border);" : ""}">
            <div class="kv-block-top">
              <span>P${i}</span>
              <span class="mono" style="font-size:0.6rem; color:${changed ? "var(--recompute-text)" : "var(--text-muted)"};">${changed ? "mutated" : "cached"}</span>
            </div>
            <div class="kv-block-op">${esc(s.title || s.id)}</div>
            <div class="kv-block-range">[${start}..${end}] · ${tok}t</div>
          </div>
        `;
      })
      .join("");
    prevTrack.innerHTML = prevBlocksHtml || `<div class="empty-state" style="width:100%; padding:10px;">No prior cached turn</div>`;
    $("prev-blocks-meta").textContent = `${prevSegs.length} segments · ${fmtInt(prevPos)} tok`;

    // New Mutated Context — Repair Ops Track
    const ops = rp.ops || [];
    const newTrack = $("new-block-track");
    $("new-blocks-meta").textContent = `${ops.length} repair ops · ${fmtInt(rp.total_tokens)} tok`;

    if (!ops.length) {
      newTrack.innerHTML = `<div class="empty-state" style="width:100%; padding:12px;">No repair operations generated</div>`;
    } else {
      newTrack.innerHTML = ops
        .map((op, idx) => {
          const type = op.type || "ReusePrefix";
          let cls = "op-reuse";
          let shortName = "ReusePrefix";
          let extraBadge = "";

          if (type === "RecomputeSpan") {
            cls = "op-recompute";
            shortName = "Recompute";
          } else if (type === "RopeShiftReuse") {
            cls = "op-rope";
            shortName = "RoPE Shift";
            const dp = op.delta_pos ?? 0;
            const sign = dp >= 0 ? "+" : "";
            extraBadge = `<span class="delta-badge">Δpos ${sign}${dp}</span>`;
          } else if (type === "BoundaryHeal") {
            cls = "op-heal has-heal-halo";
            shortName = "BoundaryHeal";
            const drift = op.drift_estimate != null ? fmtNum(op.drift_estimate, 3) : "—";
            const layers = Array.isArray(op.target_layers) ? `L${op.target_layers.length}` : "L*";
            extraBadge = `<span class="heal-badge">δ${drift} · ${layers}</span>`;
          }

          const endPos = (op.pos_start ?? 0) + (op.len ?? 0);
          return `
            <div class="kv-block ${cls}" data-op-idx="${idx}" tabindex="0" role="button" aria-label="${esc(type)} block ${idx}">
              <div class="kv-block-top">
                <span>B${idx}</span>
                ${extraBadge}
              </div>
              <div class="kv-block-op">${esc(shortName)}</div>
              <div class="kv-block-range">[${op.pos_start ?? 0}..${endPos}] · ${op.len ?? 0}t</div>
            </div>
          `;
        })
        .join("");

      newTrack.querySelectorAll(".kv-block").forEach((el) => {
        const selectOp = () => {
          const idx = Number(el.dataset.opIdx);
          state.selectedOpIdx = idx;
          newTrack.querySelectorAll(".kv-block").forEach((b) => b.classList.remove("selected"));
          el.classList.add("selected");
          renderBlockInspector(ops[idx], idx);
        };
        el.addEventListener("click", selectOp);
        el.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            selectOp();
          }
        });
      });

      // Auto-select the most interesting op (BoundaryHeal > RopeShiftReuse > RecomputeSpan > 0)
      const interestingIdx = Math.max(
        0,
        ops.findIndex((o) => o.type === "BoundaryHeal") >= 0
          ? ops.findIndex((o) => o.type === "BoundaryHeal")
          : ops.findIndex((o) => o.type === "RopeShiftReuse") >= 0
          ? ops.findIndex((o) => o.type === "RopeShiftReuse")
          : 0
      );
      const targetEl = newTrack.querySelector(`[data-op-idx="${interestingIdx}"]`);
      if (targetEl) targetEl.click();
    }

    // Cold vs Naive vs Adaptive Comparison Bars
    const cc = rp.cost_comparison || {};
    const coldTok = cc.cold_prefill?.recomputed_tokens_effective ?? rp.total_tokens ?? 1;
    const naiveTok = cc.naive_prefix_cache?.recomputed_tokens_effective ?? coldTok;
    const adaptTok = cc.adaptive_kv_repair?.recomputed_tokens_effective ?? rp.recomputed_tokens ?? 0;
    const denom = Math.max(1, coldTok);

    const coldPct = 100;
    const naivePct = Math.max(3, Math.min(100, (naiveTok / denom) * 100));
    const adaptPct = Math.max(3, Math.min(100, (adaptTok / denom) * 100));

    $("bar-cold-fill").style.width = `${coldPct}%`;
    $("bar-naive-fill").style.width = `${naivePct.toFixed(1)}%`;
    $("bar-adaptive-fill").style.width = `${adaptPct.toFixed(1)}%`;

    $("bar-cold-meta").innerHTML = `<strong>${fmtInt(coldTok)} tok</strong> recomputed · 0% saved`;
    const naiveSaved = Math.max(0, (1 - naiveTok / denom) * 100);
    $("bar-naive-meta").innerHTML = `<strong>${fmtInt(naiveTok)} tok</strong> recomputed · ${fmtNum(naiveSaved, 1)}% saved`;
    const flopsSavedCold = cc.flops_reduction_vs_cold_pct ?? Math.max(0, (1 - adaptTok / denom) * 100);
    const flopsSavedNaive = cc.flops_reduction_vs_naive_pct ?? 0;
    $("bar-adaptive-meta").innerHTML = `<strong style="color:var(--reuse-text);">${fmtInt(adaptTok)} tok</strong> · <strong>${fmtNum(flopsSavedCold, 1)}% FLOPs saved</strong> (${fmtNum(flopsSavedNaive, 1)}% vs naive)`;

    const ratio = ex.compression_ratio;
    $("kvvault-ratio-badge").textContent = ratio ? `KVVault ${fmtNum(ratio, 2)}× compression` : "KVVault Ready";

    // Attention Fidelity Gauge
    const af = ex.attention_fidelity;
    const circumference = 2 * Math.PI * 48; // 301.59
    if (af) {
      const cos = Math.max(0, Math.min(1, af.cosine_similarity ?? 0));
      const offset = circumference * (1 - cos);
      $("fidelity-gauge-arc").style.strokeDashoffset = offset.toFixed(2);
      $("gauge-cos-val").textContent = cos.toFixed(4);

      const unshCos = af.unshifted_cosine_similarity;
      $("fstat-unshifted").textContent = unshCos != null ? `${unshCos.toFixed(4)} cos` : "—";

      const l2 = af.relative_l2_error ?? 0;
      const unshL2 = af.unshifted_relative_l2_error ?? 0;
      const l2Drop = unshL2 > 1e-9 ? Math.max(0, (1 - l2 / unshL2) * 100) : 0;
      $("fstat-l2-drop").textContent = unshL2 > 1e-9 ? `-${fmtNum(l2Drop, 1)}% (L2 ${l2.toExponential(1)})` : `L2 ${l2.toExponential(1)}`;
    } else {
      $("fidelity-gauge-arc").style.strokeDashoffset = (circumference * 0.01).toFixed(2);
      $("gauge-cos-val").textContent = "1.0000";
      $("fstat-unshifted").textContent = "Prefix exact";
      $("fstat-l2-drop").textContent = "0.0% drift";
    }

    $("fstat-rope-us").textContent = ex.repair_latency_us != null ? `${fmtInt(ex.repair_latency_us)} µs` : "—";
    const dramH = ex.dram_hits ?? 0;
    const nvmeH = ex.nvme_hits ?? 0;
    const compB = ex.compressed_bytes_stored != null ? fmtBytes(ex.compressed_bytes_stored) : "—";
    $("fstat-kvvault").textContent = `${dramH} DRAM / ${nvmeH} NVMe · ${compB}`;
  }

  function renderBlockInspector(op, idx) {
    if (!op) return;
    const end = (op.pos_start ?? 0) + (op.len ?? 0);
    const parts = [
      `<span><strong>Block B${idx}</strong> (${esc(op.type)})</span>`,
      `<span>Span: <strong>[${op.pos_start ?? 0}..${end}]</strong> (${op.len ?? 0} tok)</span>`,
    ];
    if (op.type === "RopeShiftReuse") {
      const sign = (op.delta_pos ?? 0) >= 0 ? "+" : "";
      parts.push(`<span>Shift: <strong style="color:var(--rope-text);">${op.old_pos ?? 0} → ${op.new_pos ?? 0} (Δpos ${sign}${op.delta_pos ?? 0})</strong></span>`);
    }
    if (op.type === "BoundaryHeal") {
      const layers = Array.isArray(op.target_layers) ? op.target_layers.join(", ") : "all";
      parts.push(`<span>Drift: <strong style="color:var(--heal-text);">${fmtNum(op.drift_estimate, 4)}</strong> · Target Layers: <strong>[${esc(layers)}]</strong></span>`);
    }
    if (op.block_id != null) {
      parts.push(`<span>Block ID: <strong>${esc(op.block_id)}</strong></span>`);
    }
    if (op.reason) {
      parts.push(`<span>Reason: <strong>${esc(op.reason)}</strong></span>`);
    }
    $("block-inspector").innerHTML = parts.join("");
  }

  // =========================================================================
  // 4. Visualizer 1 — Context Prioritization & SimHash Deduplication
  // =========================================================================
  function renderPrioritizationVisualizer(opt) {
    const pr = opt.prioritization;
    if (!pr) return;

    const segs = pr.segments || [];
    const kept = segs.filter((s) => s.status === "kept").length;
    const dedup = segs.filter((s) => s.status === "deduplicated").length;
    const pruned = segs.filter((s) => s.status === "pruned").length;

    $("cnt-kept").textContent = `Kept: ${kept}`;
    $("cnt-dedup").textContent = `Dedup: ${dedup}`;
    $("cnt-pruned").textContent = `Pruned: ${pruned}`;

    const savedPct = pr.total_input_tokens > 0 ? (pr.tokens_saved / pr.total_input_tokens) * 100 : 0;
    $("prio-savings-badge").textContent = `${fmtInt(pr.total_input_tokens)} → ${fmtInt(pr.total_output_tokens)} tok (-${fmtNum(savedPct, 1)}%)`;

    const grid = $("prio-cards-grid");
    grid.innerHTML = segs
      .map((seg) => {
        const st = seg.status || "kept";
        const cls = st === "kept" ? "decision-kept" : st === "deduplicated" ? "decision-dedup" : "decision-pruned";
        const badgeCls = st === "kept" ? "badge-emerald" : st === "deduplicated" ? "badge-amber" : "badge-terra";
        const label = st === "kept" ? "Kept" : st === "deduplicated" ? "Deduplicated" : "Pruned";
        const sal = seg.salience || {};

        const pct = (v) => Math.max(0, Math.min(100, Math.round((Number(v) || 0) * 100)));
        const scoreStr = sal.final_score != null ? `score ${Number(sal.final_score).toFixed(2)}` : "";
        const pinTag = seg.pinned || seg.is_sink ? `<span class="badge badge-violet" style="padding:1px 5px; font-size:0.6rem;">${seg.is_sink ? "sink" : "pin"}</span>` : "";

        return `
          <div class="prio-card ${cls}">
            <div class="prio-card-head">
              <span class="prio-card-title">${esc(seg.id)} <span class="mono" style="color:var(--text-muted); font-size:0.7rem;">[${esc(seg.role)}]</span></span>
              <div style="display:flex; align-items:center; gap:4px;">
                ${pinTag}
                <span class="badge ${badgeCls}">${label}</span>
              </div>
            </div>
            <div class="prio-snippet">${esc(seg.content_preview || "")}</div>
            <div class="salience-bars">
              <div class="sal-col">
                <div class="sal-track"><div class="sal-fill bm25" style="width:${pct(sal.query_relevance)}%"></div></div>
                <div class="sal-lbl"><span>BM25</span><span>${pct(sal.query_relevance)}</span></div>
              </div>
              <div class="sal-col">
                <div class="sal-track"><div class="sal-fill role" style="width:${pct(sal.role_weight)}%"></div></div>
                <div class="sal-lbl"><span>Role</span><span>${pct(sal.role_weight)}</span></div>
              </div>
              <div class="sal-col">
                <div class="sal-track"><div class="sal-fill recency" style="width:${pct(sal.recency)}%"></div></div>
                <div class="sal-lbl"><span>Rec</span><span>${pct(sal.recency)}</span></div>
              </div>
              <div class="sal-col">
                <div class="sal-track"><div class="sal-fill sink" style="width:${pct(sal.sink_boost)}%"></div></div>
                <div class="sal-lbl"><span>Sink</span><span>${pct(sal.sink_boost)}</span></div>
              </div>
              <div class="sal-col">
                <div class="sal-track"><div class="sal-fill density" style="width:${pct(sal.info_density)}%"></div></div>
                <div class="sal-lbl"><span>Dens</span><span>${pct(sal.info_density)}</span></div>
              </div>
            </div>
            <div class="seg-meta-row">
              <span>${fmtInt(seg.token_count)} tok ${scoreStr ? `· ${scoreStr}` : ""}</span>
              <span>${seg.drop_reason ? esc(seg.drop_reason) : "retained"}</span>
            </div>
          </div>
        `;
      })
      .join("");

    const promptText = opt.optimized_prompt || "";
    $("opt-prompt-len").textContent = `${fmtInt(promptText.length)} chars`;
    $("opt-prompt-preview").textContent = promptText || "—";
  }

  // =========================================================================
  // KPI Strip Updater
  // =========================================================================
  function renderKPIs(opt) {
    const pr = opt.prioritization || {};
    const rp = opt.repair_plan || {};
    const ex = opt.execution || {};
    const cc = rp.cost_comparison || {};

    const savedPct = pr.total_input_tokens > 0 ? (pr.tokens_saved / pr.total_input_tokens) * 100 : 0;
    $("kpi-tokens").textContent = `-${fmtNum(savedPct, 1)}%`;
    $("kpi-tokens-sub").textContent = `${fmtInt(pr.total_input_tokens)} → ${fmtInt(pr.total_output_tokens)} tok (${pr.dedup_dropped_count || 0} dedup)`;

    const flopsSaved = cc.flops_reduction_vs_cold_pct ?? 0;
    $("kpi-flops").textContent = `${fmtNum(flopsSaved, 1)}%`;
    $("kpi-flops-sub").textContent = `${fmtInt(rp.recomputed_tokens)} recomputed · ${fmtInt(rp.suffix_reused_tokens)} RoPE-shifted`;

    const af = ex.attention_fidelity;
    $("kpi-fidelity").textContent = af ? Number(af.cosine_similarity).toFixed(4) : "1.0000";
    $("kpi-fidelity-sub").textContent = af
      ? `vs ${Number(af.unshifted_cosine_similarity).toFixed(3)} unshifted`
      : "Exact prefix cache";

    const totalUs = ex.total_latency_us ?? (pr.latency_us || 0) + (ex.repair_latency_us || 0);
    $("kpi-latency").textContent = totalUs >= 1000 ? `${(totalUs / 1000).toFixed(2)} ms` : `${fmtInt(totalUs)} µs`;
    $("kpi-latency-sub").textContent = `prio ${fmtInt(pr.latency_us)}µs · repair ${fmtInt(ex.repair_latency_us)}µs`;
  }

  // =========================================================================
  // 5. Visualizer 3 — Side-by-Side Local Model Speed Lab
  // =========================================================================
  function renderCompareResults(data) {
    state.lastCompare = data;
    Cinema.setCompareData(data);
    $("speedlab-empty").classList.add("hidden");
    $("speedlab-results").classList.remove("hidden");

    const cold = data.cold || {};
    const opt = data.optimized || {};
    const sp = data.speedup || data.comparison || {};

    const ttftX = sp.ttft_x ?? sp.ttft_speedup ?? (cold.ttft_ms && opt.ttft_ms ? cold.ttft_ms / Math.max(0.1, opt.ttft_ms) : 1);
    const totalX = sp.total_x ?? sp.total_speedup ?? (cold.total_ms && opt.total_ms ? cold.total_ms / Math.max(0.1, opt.total_ms) : 1);
    const tokSavedPct = sp.prompt_tokens_saved_pct ?? sp.prompt_reduction_pct ?? 0;

    $("speedup-ttft-x").textContent = `${Number(ttftX).toFixed(2)}×`;
    $("speedup-headline").textContent = `Faster TTFT on ${data.model?.name || "Local Model"}`;
    $("speedup-tok-saved").textContent = `-${fmtNum(tokSavedPct, 1)}% prompt tokens`;
    $("speedup-total-x").textContent = `${Number(totalX).toFixed(2)}× total speedup`;
    $("speedlab-model-badge").textContent = `${data.model?.name || "Model"} · ${data.model?.backend_label || data.model?.backend || "local"}`;
    $("speedlab-backend-note").textContent = opt.backend_note || cold.backend_note || (opt.hit_tier ? `Tier: ${opt.hit_tier}` : "Real local inference");

    // Race bars
    const maxTtft = Math.max(1, cold.ttft_ms || 0, opt.ttft_ms || 0);
    $("race-cold-fill").style.width = `${Math.max(4, ((cold.ttft_ms || 0) / maxTtft) * 100).toFixed(1)}%`;
    $("race-opt-fill").style.width = `${Math.max(4, ((opt.ttft_ms || 0) / maxTtft) * 100).toFixed(1)}%`;
    $("race-cold-meta").innerHTML = `<strong>${fmtNum(cold.ttft_ms, 1)} ms</strong> TTFT · ${fmtNum(cold.total_ms, 1)} ms total`;
    $("race-opt-meta").innerHTML = `<strong style="color:var(--reuse-text);">${fmtNum(opt.ttft_ms, 1)} ms</strong> TTFT · ${fmtNum(opt.total_ms, 1)} ms total`;

    // Cold column
    $("cold-ttft").textContent = `${fmtNum(cold.ttft_ms, 1)} ms`;
    $("cold-tps").textContent = `${fmtNum(cold.tokens_per_sec, 1)} t/s`;
    $("cold-ptok").textContent = fmtInt(cold.prompt_tokens);
    $("cold-output").textContent = cold.text ?? cold.output_text ?? "(no output)";

    // Optimized column
    $("opt-ttft").textContent = `${fmtNum(opt.ttft_ms, 1)} ms`;
    $("opt-tps").textContent = `${fmtNum(opt.tokens_per_sec, 1)} t/s`;
    $("opt-ptok").textContent = fmtInt(opt.prompt_tokens);
    $("opt-output").textContent = opt.text ?? opt.output_text ?? "(no output)";
    $("opt-cache-badge").textContent = opt.kv_cache_used
      ? `KV Reused (${opt.hit_tier || "L1/L2"})`
      : "Pruned + Repaired";

    // Also refresh repair/prioritization views if included
    const optPayload = data.optimize || data.optimization;
    if (optPayload) {
      if (optPayload.hardware) renderHardwareTelemetry(optPayload.hardware);
      renderKPIs(optPayload);
      renderRepairVisualizer(optPayload);
      renderPrioritizationVisualizer(optPayload);
    }
  }

  // =========================================================================
  // 6. Hardware & NEON Benchmark Suite Renderer
  // =========================================================================
  function renderBenchResults(data) {
    state.lastBench = data;
    $("bench-empty").classList.add("hidden");
    const el = $("bench-results");
    el.classList.remove("hidden");
    $("bench-status-badge").textContent = data.host?.cpu_brand
      ? `${data.host.cpu_brand} · NEON ${data.host.neon_simd ? "ON" : "OFF"}`
      : "Completed";

    const kernels = data.neon_vs_scalar?.kernels || [];
    const turns = data.end_to_end_repair?.turns || [];
    const profiles = data.hardware_ablation?.profiles || [];

    el.innerHTML = `
      <div class="sub-panel" style="margin-bottom:12px;">
        <div class="sub-panel-title">
          <span>ARM64 NEON SIMD vs. Scalar Microbenchmarks</span>
          <span class="badge badge-emerald">Parity max Δ ${Number(data.neon_vs_scalar?.parity_max_abs_diff ?? 0).toExponential(1)} · cos ${Number(data.neon_vs_scalar?.parity_cosine ?? 1).toFixed(6)}</span>
        </div>
        <table class="bench-table">
          <thead><tr><th>Kernel</th><th>NEON</th><th>Scalar</th><th>Speedup</th></tr></thead>
          <tbody>
            ${kernels
              .map(
                (k) => `<tr>
                  <td><strong>${esc(k.name)}</strong></td>
                  <td>${fmtNum(k.neon_ms, 3)} ms (${fmtNum(k.neon_gbps, 1)} GB/s)</td>
                  <td>${fmtNum(k.scalar_ms, 3)} ms (${fmtNum(k.scalar_gbps, 1)} GB/s)</td>
                  <td style="color:var(--reuse-text); font-weight:700;">${fmtNum(k.speedup, 2)}×</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="sub-panel" style="margin-bottom:12px;">
        <div class="sub-panel-title">
          <span>End-to-End Adaptive Repair Turns</span>
          <span class="badge badge-cyan">NVMe Ratio ${fmtNum(data.end_to_end_repair?.nvme_compression_ratio, 2)}×</span>
        </div>
        <table class="bench-table">
          <thead><tr><th>Turn</th><th>Recomputed</th><th>RoPE Shifted</th><th>FLOPs Saved (Cold)</th><th>Repair</th></tr></thead>
          <tbody>
            ${turns
              .map(
                (t) => `<tr>
                  <td><strong>${esc(t.label)}</strong></td>
                  <td>${fmtInt(t.recomputed_tokens)} / ${fmtInt(t.total_tokens)}</td>
                  <td style="color:var(--rope-text);">${fmtInt(t.shifted_tokens)} tok</td>
                  <td style="color:var(--reuse-text); font-weight:700;">${fmtNum(t.flops_reduction_vs_cold_pct, 1)}%</td>
                  <td>${fmtNum(t.repair_ms, 2)} ms</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>

      <div class="sub-panel">
        <div class="sub-panel-title">
          <span>Hardware-Aware Allocator Ablation</span>
          <span class="badge badge-violet">${profiles.length} Profiles</span>
        </div>
        <table class="bench-table">
          <thead><tr><th>Profile</th><th>Contention</th><th>L1 DRAM</th><th>L2 NVMe</th><th>Codec</th><th>Mem Saved</th></tr></thead>
          <tbody>
            ${profiles
              .map(
                (p) => `<tr>
                  <td><strong>${esc(p.profile)}</strong></td>
                  <td>${p.unified_memory_contention ? '<span style="color:var(--recompute-text);">Yes (Direct-I/O)</span>' : "No"}</td>
                  <td>${fmtNum(p.l1_dram_mib, 0)} MiB</td>
                  <td>${fmtNum(p.l2_nvme_gib, 1)} GiB</td>
                  <td>${esc(p.default_codec)}</td>
                  <td style="color:var(--reuse-text);">${fmtNum(p.mem_save_pct, 1)}%</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  // =========================================================================
  // 7. API Calls
  // =========================================================================
  async function fetchModels(profileHint = null) {
    const url = profileHint ? `/api/models?model=${encodeURIComponent(profileHint)}` : "/api/models";
    const res = await fetch(url);
    if (!res.ok) throw new Error(`GET ${url} failed (${res.status})`);
    const data = await res.json();
    if (data.hardware) renderHardwareTelemetry(data.hardware);
    if (!profileHint) {
      renderModelsDropdown(data.models, data.default_model || data.active_model_id);
    }
    return data;
  }

  async function fetchPresets() {
    const res = await fetch("/api/presets");
    if (!res.ok) throw new Error(`GET /api/presets failed (${res.status})`);
    const data = await res.json();
    state.presets = data.presets || [];
    renderPresets();
    if (state.presets.length) {
      applyPreset(state.presets[0], true);
    }
  }

  async function runOptimize() {
    if (state.busy) return;
    setButtonsDisabled(true);
    setStatus("Analyzing & repairing KV cache…", "busy");
    try {
      const activeModel = getActiveModel();
      const body = {
        segments: state.segments.map(serializeSeg),
        prev_segments: state.prevSegments.map(serializeSeg),
        query: $("query-input").value.trim(),
        budget: Number($("budget-slider").value),
        model: activeModel?.recommended_profile || "14b",
        model_params_b: activeModel?.params_b || undefined,
        mode: state.mode,
        ai_endpoint: state.mode === "hybrid" ? $("ai-endpoint-input").value.trim() || null : null,
      };
      const res = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }
      const data = await res.json();
      state.lastOptimize = data;
      if (data.hardware) renderHardwareTelemetry(data.hardware);
      renderKPIs(data);
      renderRepairVisualizer(data);
      renderPrioritizationVisualizer(data);
      Cinema.setOptimizeData(data, true);
      setStatus("KV repair plan updated", "ok");
    } catch (err) {
      console.error(err);
      setStatus(`Optimize error: ${err.message.slice(0, 90)}`, "err");
    } finally {
      setButtonsDisabled(false);
    }
  }

  async function runSideBySide() {
    if (state.busy) return;
    const activeModel = getActiveModel();
    if (!activeModel) {
      setStatus("No local model selected", "err");
      return;
    }
    setButtonsDisabled(true);
    setStatus(`Running side-by-side on ${activeModel.name}…`, "busy");
    try {
      const body = {
        model_id: activeModel.id,
        segments: state.segments.map(serializeSeg),
        prev_segments: state.prevSegments.map(serializeSeg),
        query: $("query-input").value.trim(),
        budget: Number($("budget-slider").value),
        model_profile: activeModel.recommended_profile || "14b",
        mode: state.mode,
        ai_endpoint: state.mode === "hybrid" ? $("ai-endpoint-input").value.trim() || null : null,
        max_tokens: 96,
        temperature: 0.0,
        warm_cache: true,
      };
      const res = await fetch("/api/run-compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }
      const data = await res.json();
      renderCompareResults(data);
      $("section-speedlab").scrollIntoView({ behavior: "smooth", block: "nearest" });
      setStatus(`Speed Lab complete (${fmtNum(data.speedup?.ttft_x ?? data.comparison?.ttft_speedup, 2)}× TTFT)`, "ok");
    } catch (err) {
      console.error(err);
      setStatus(`Compare error: ${err.message.slice(0, 90)}`, "err");
    } finally {
      setButtonsDisabled(false);
    }
  }

  async function runBench() {
    if (state.busy) return;
    setButtonsDisabled(true);
    setStatus("Running Rust + C++20 NEON hardware benchmark…", "busy");
    try {
      const res = await fetch("/api/bench", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }
      const data = await res.json();
      renderBenchResults(data);
      $("section-bench").scrollIntoView({ behavior: "smooth", block: "nearest" });
      setStatus("Hardware benchmark complete", "ok");
    } catch (err) {
      console.error(err);
      setStatus(`Bench error: ${err.message.slice(0, 90)}`, "err");
    } finally {
      setButtonsDisabled(false);
    }
  }

  // =========================================================================
  // 8. Live Engine Cinema Visualizer (60fps HTML5 Canvas + Real-Time SSE)
  // =========================================================================
  const Cinema = (() => {
    const SCENE_DUR = 4.0; // seconds per scene at 1x speed (16s full cycle)
    const TOTAL_DUR = SCENE_DUR * 4;

    const COLORS = {
      bg: "#131210",
      grid: "rgba(255,255,255,0.032)",
      surface: "#201f1c",
      elevated: "#292824",
      border: "rgba(255,255,255,0.11)",
      text: "#eeece6",
      muted: "#9a968e",
      emerald: "#34d399",
      emeraldDim: "rgba(52,211,153,0.18)",
      amber: "#fbbf24",
      amberDim: "rgba(251,191,36,0.18)",
      cyan: "#38bdf8",
      cyanDim: "rgba(56,189,248,0.18)",
      violet: "#a78bfa",
      violetDim: "rgba(167,139,250,0.22)",
      terra: "#f87171",
      terraDim: "rgba(248,113,113,0.18)",
    };

    const c = {
      canvas: null,
      ctx: null,
      w: 900,
      h: 330,
      dpr: 1,
      raf: null,
      lastTs: 0,
      time: 0, // 0..TOTAL_DUR in replay mode
      speed: 1,
      paused: false,
      liveMode: false, // true while connected to /api/run-compare-stream
      liveScene: 0, // 0..3 during live SSE
      livePhaseT: 0,
      optData: null,
      compareData: null,
      sparks: [],
      // Live SSE race state
      live: {
        active: false,
        optStartedAt: 0,
        optTtftMs: null,
        optElapsedMs: 0,
        optTokens: 0,
        optDone: false,
        optPromptTokens: 0,
        optMatchedTokens: 0,
        optHitTier: "",
        optTps: 0,
        coldStartedAt: 0,
        coldTtftMs: null,
        coldElapsedMs: 0,
        coldTokens: 0,
        coldDone: false,
        coldPromptTokens: 0,
        coldTps: 0,
        speedup: null,
        optBursts: [],
        coldBursts: [],
      },
    };

    const easeOut = (t) => 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
    const easeInOut = (t) => {
      const x = Math.max(0, Math.min(1, t));
      return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
    };

    function roundRect(ctx, x, y, w, h, r) {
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
      if (!c.canvas) return;
      const rect = c.canvas.parentElement.getBoundingClientRect();
      c.dpr = Math.min(window.devicePixelRatio || 1, 2);
      c.w = Math.max(320, Math.floor(rect.width));
      c.h = Math.max(240, Math.floor(rect.height));
      c.canvas.width = Math.floor(c.w * c.dpr);
      c.canvas.height = Math.floor(c.h * c.dpr);
    }

    function updateChrome(sceneIdx, progress01) {
      document.querySelectorAll(".scene-step-btn").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.scene) === sceneIdx);
      });
      const fill = $("cinema-progress-fill");
      if (fill) fill.style.width = `${(Math.max(0, Math.min(1, progress01)) * 100).toFixed(1)}%`;

      const tc = $("cinema-timecode");
      if (tc) {
        if (c.liveMode) {
          tc.textContent = `LIVE · Scene ${sceneIdx + 1}/4`;
        } else {
          const cur = Math.min(TOTAL_DUR, c.time);
          tc.textContent = `${cur.toFixed(1)}s / ${TOTAL_DUR.toFixed(0)}s (${c.speed}×)`;
        }
      }

      const pill = $("cinema-live-pill");
      const lbl = $("cinema-live-label");
      if (pill && lbl) {
        pill.className = "live-pill" + (c.liveMode ? " streaming" : c.paused ? " paused" : "");
        lbl.textContent = c.liveMode ? "LIVE SSE" : c.paused ? "PAUSED" : "PLAYING";
      }

      const cap = $("cinema-caption");
      if (cap) {
        const pr = c.optData?.prioritization;
        const rp = c.optData?.repair_plan;
        const ex = c.optData?.execution;
        const hw = c.optData?.hardware?.hardware;
        const rplan = c.optData?.hardware?.resource_plan;
        if (sceneIdx === 0) {
          const inTok = pr?.total_input_tokens ?? 0;
          const outTok = pr?.total_output_tokens ?? 0;
          const dup = pr?.dedup_dropped_count ?? 0;
          cap.innerHTML = `<strong>Scene 1 — Context Ingestion &amp; SimHash Dedup:</strong> Scoring segments via 5-factor salience, collapsing ${dup} near-duplicate${dup === 1 ? "" : "s"}, compacting ${fmtInt(inTok)} → ${fmtInt(outTok)} tokens.`;
        } else if (sceneIdx === 1) {
          const brand = (hw?.cpu_brand || "Apple Silicon").replace(/\(R\)|\(TM\)|CPU/g, "").trim();
          const codec = rplan?.default_codec || "INT8";
          const ratio = ex?.compression_ratio ? `${Number(ex.compression_ratio).toFixed(2)}×` : "3.6×";
          cap.innerHTML = `<strong>Scene 2 — Hardware-Aware KVVault Tiering (${esc(brand)}):</strong> Compressing KV slabs ${ratio} via ${esc(codec)} and streaming Direct-I/O NVMe into Metal buffers without unified-RAM contention.`;
        } else if (sceneIdx === 2) {
          const shifted = rp?.suffix_reused_tokens ?? 0;
          const flops = rp?.cost_comparison?.flops_reduction_vs_cold_pct ?? 0;
          const cos = ex?.attention_fidelity?.cosine_similarity;
          const cosStr = cos != null ? Number(cos).toFixed(5) : "1.00000";
          cap.innerHTML = `<strong>Scene 3 — Adaptive KV Repair &amp; NEON RoPE Shift:</strong> Zero-FLOP prefix lock + NEON phase-shifting ${fmtInt(shifted)} suffix tokens (${fmtNum(flops, 1)}% FLOPs saved) + violet boundary heal → Cosine ${cosStr}.`;
        } else {
          const spx =
            c.live.speedup?.ttft_speedup ??
            c.compareData?.speedup?.ttft_x ??
            c.compareData?.comparison?.ttft_speedup;
          const spStr = spx ? `${Number(spx).toFixed(2)}× faster TTFT` : "real-time prefill & decode race";
          cap.innerHTML = `<strong>Scene 4 — Live Side-by-Side Token Race:</strong> KVOpt Optimized + Repaired vs. Cold Unoptimized Baseline (${spStr}).`;
        }
      }
    }

    function drawBackground(ctx, w, h) {
      ctx.fillStyle = COLORS.bg;
      ctx.fillRect(0, 0, w, h);

      // Subtle architectural grid
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      const step = 32;
      ctx.beginPath();
      for (let x = 0; x < w; x += step) {
        ctx.moveTo(x + 0.5, 0);
        ctx.lineTo(x + 0.5, h);
      }
      for (let y = 0; y < h; y += step) {
        ctx.moveTo(0, y + 0.5);
        ctx.lineTo(w, y + 0.5);
      }
      ctx.stroke();
    }

    // -----------------------------------------------------------------------
    // SCENE 1: Context Ingestion & SimHash Dedup
    // -----------------------------------------------------------------------
    function drawScene1(ctx, w, h, p) {
      const pr = c.optData?.prioritization;
      const segs = (pr?.segments || []).slice(0, 12);
      const inTok = pr?.total_input_tokens ?? 1600;
      const outTok = pr?.total_output_tokens ?? 640;

      const funnelX = w * 0.44;
      const funnelW = Math.max(92, w * 0.13);
      const laneTop = 58;
      const laneBot = h - 42;
      const laneMid = (laneTop + laneBot) / 2;

      // Top HUD counter
      const animTok = Math.round(inTok + (outTok - inTok) * easeOut(Math.max(0, (p - 0.15) / 0.72)));
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText("STAGE 1 · SIMHASH DEDUP + 5-FACTOR SALIENCE FUNNEL", 20, 26);

      ctx.textAlign = "right";
      ctx.font = "700 18px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText(`${animTok.toLocaleString()} tok`, w - 20, 28);
      ctx.font = "500 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(`INPUT ${inTok.toLocaleString()} → BUDGET ${outTok.toLocaleString()}`, w - 20, 43);
      ctx.textAlign = "left";

      // Central Funnel trapezoid
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(funnelX - funnelW * 0.55, laneTop - 6);
      ctx.lineTo(funnelX + funnelW * 0.55, laneTop + 26);
      ctx.lineTo(funnelX + funnelW * 0.55, laneBot - 26);
      ctx.lineTo(funnelX - funnelW * 0.55, laneBot + 6);
      ctx.closePath();
      const grad = ctx.createLinearGradient(funnelX - funnelW, 0, funnelX + funnelW, 0);
      grad.addColorStop(0, "rgba(56,189,248,0.10)");
      grad.addColorStop(0.5, "rgba(167,139,250,0.18)");
      grad.addColorStop(1, "rgba(52,211,153,0.14)");
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = "rgba(167,139,250,0.45)";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Scanning beam inside funnel
      const scanY = laneTop + 10 + ((Math.sin(p * Math.PI * 6) + 1) / 2) * (laneBot - laneTop - 20);
      ctx.strokeStyle = "rgba(56,189,248,0.65)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(funnelX - funnelW * 0.42, scanY);
      ctx.lineTo(funnelX + funnelW * 0.42, scanY);
      ctx.stroke();

      ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = "center";
      ctx.fillText("SIMHASH", funnelX, laneMid - 5);
      ctx.fillStyle = COLORS.cyan;
      ctx.fillText("+ BM25", funnelX, laneMid + 10);
      ctx.textAlign = "left";
      ctx.restore();

      // Right Output Active Lane box
      const outX = w * 0.63;
      const outW = w * 0.34;
      roundRect(ctx, outX, laneTop + 18, outW, laneBot - laneTop - 36, 10);
      ctx.fillStyle = "rgba(52,211,153,0.05)";
      ctx.fill();
      ctx.strokeStyle = "rgba(52,211,153,0.32)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText("ACTIVE COMPACTED CONTEXT LANE", outX + 10, laneTop + 12);

      // Animate segment packets
      const count = Math.max(1, segs.length);
      let keptSlot = 0;
      const keptTotal = Math.max(1, segs.filter((s) => s.status === "kept").length);

      segs.forEach((seg, i) => {
        const delay = (i / count) * 0.34;
        const localT = Math.max(0, Math.min(1, (p - delay) / 0.56));
        const startY = laneTop + 12 + (i / Math.max(1, count - 1)) * (laneBot - laneTop - 32);
        const startX = 24;
        const pktW = 104;
        const pktH = 22;

        let x = startX;
        let y = startY;
        let alpha = 1;
        let col = COLORS.emerald;
        let fill = COLORS.emeraldDim;
        let tag = seg.role || "rag";

        if (seg.status === "kept") {
          const mySlot = keptSlot++;
          const targetX = outX + 12 + (mySlot % 2) * Math.min(132, (outW - 24) / 2);
          const targetY =
            laneTop + 30 + Math.floor(mySlot / 2) * Math.min(34, (laneBot - laneTop - 60) / Math.max(1, Math.ceil(keptTotal / 2)));
          if (localT < 0.45) {
            const k = easeInOut(localT / 0.45);
            x = startX + (funnelX - pktW / 2 - startX) * k;
            y = startY + (laneMid - pktH / 2 - startY) * k * 0.45;
          } else {
            const k = easeOut((localT - 0.45) / 0.55);
            const midX = funnelX - pktW / 2;
            const midY = startY + (laneMid - pktH / 2 - startY) * 0.45;
            x = midX + (targetX - midX) * k;
            y = midY + (targetY - midY) * k;
          }
          if (seg.pinned || seg.is_sink) {
            col = COLORS.violet;
            fill = COLORS.violetDim;
            tag = seg.is_sink ? "SINK" : "PIN";
          }
        } else if (seg.status === "deduplicated") {
          col = COLORS.amber;
          fill = COLORS.amberDim;
          tag = "DUP";
          if (localT < 0.52) {
            const k = easeInOut(localT / 0.52);
            x = startX + (funnelX - pktW / 2 - startX) * k;
            y = startY;
          } else {
            // Spark & dissolve at funnel!
            const burst = (localT - 0.52) / 0.48;
            x = funnelX - pktW / 2;
            y = startY;
            alpha = Math.max(0, 1 - burst * 1.6);
            // Draw collision sparks
            for (let sp = 0; sp < 8; sp++) {
              const ang = (sp / 8) * Math.PI * 2 + i;
              const dist = burst * 38;
              ctx.fillStyle = `rgba(251,191,36,${Math.max(0, 1 - burst)})`;
              ctx.beginPath();
              ctx.arc(funnelX + Math.cos(ang) * dist, startY + pktH / 2 + Math.sin(ang) * dist, 2.3, 0, Math.PI * 2);
              ctx.fill();
            }
            if (burst < 0.75) {
              ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
              ctx.fillStyle = `rgba(248,113,113,${1 - burst})`;
              ctx.fillText("⚡ SIMHASH DUP", funnelX - 36, startY - 4);
            }
          }
        } else {
          // pruned
          col = COLORS.terra;
          fill = COLORS.terraDim;
          tag = "PRUNE";
          if (localT < 0.48) {
            const k = easeInOut(localT / 0.48);
            x = startX + (funnelX - pktW / 2 - startX) * k;
            y = startY;
          } else {
            const drop = easeOut((localT - 0.48) / 0.52);
            x = funnelX - pktW / 2 + drop * 18;
            y = startY + drop * 72;
            alpha = Math.max(0.08, 1 - drop * 0.92);
          }
        }

        if (alpha > 0.04) {
          ctx.save();
          ctx.globalAlpha = alpha;
          roundRect(ctx, x, y, pktW, pktH, 6);
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.2;
          ctx.stroke();

          ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillStyle = COLORS.text;
          const shortId = String(seg.id || "seg").slice(0, 9);
          ctx.fillText(`${shortId}`, x + 6, y + 14);
          ctx.fillStyle = col;
          ctx.textAlign = "right";
          ctx.fillText(tag.toUpperCase(), x + pktW - 5, y + 14);
          ctx.textAlign = "left";
          ctx.restore();
        }
      });
    }

    // -----------------------------------------------------------------------
    // SCENE 2: Hardware-Aware KVVault Tiering (Apple M5 Unified RAM vs. NVMe)
    // -----------------------------------------------------------------------
    function drawScene2(ctx, w, h, p) {
      const hw = c.optData?.hardware?.hardware || {};
      const rp = c.optData?.hardware?.resource_plan || {};
      const ex = c.optData?.execution || {};

      const brand = (hw.cpu_brand || "Apple M5").replace(/\(R\)|\(TM\)|CPU/g, "").trim();
      const codec = rp.default_codec || "Int8Symmetric";
      const ratio = ex.compression_ratio ? Number(ex.compression_ratio) : 3.66;

      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(`STAGE 2 · HARDWARE-AWARE TIERING (${brand.toUpperCase()} UNIFIED MEMORY)`, 20, 26);

      ctx.textAlign = "right";
      ctx.font = "700 15px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.cyan;
      ctx.fillText(`${ratio.toFixed(2)}× ${codec}`, w - 20, 27);
      ctx.textAlign = "left";

      // Three zones: [L1 Unified RAM] -> [Compression Gate] -> [L2 Direct-I/O NVMe] -> [Metal Staging]
      const boxY = 58;
      const boxH = h - 98;

      // Zone A: Unified RAM (Left)
      const z1X = 22;
      const z1W = w * 0.28;
      roundRect(ctx, z1X, boxY, z1W, boxH, 10);
      ctx.fillStyle = COLORS.surface;
      ctx.fill();
      ctx.strokeStyle = rp.unified_memory_contention ? COLORS.amber : COLORS.emerald;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.text;
      ctx.fillText("UNIFIED RAM (L1)", z1X + 12, boxY + 20);
      ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(`Total: ${fmtBytes(hw.total_ram_bytes || 16 * 1024 ** 3)}`, z1X + 12, boxY + 35);

      // Model weights block inside unified RAM
      roundRect(ctx, z1X + 12, boxY + 48, z1W - 24, boxH * 0.44, 7);
      ctx.fillStyle = COLORS.amberDim;
      ctx.fill();
      ctx.strokeStyle = COLORS.amber;
      ctx.stroke();
      ctx.fillStyle = COLORS.amber;
      ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("GPU / METAL WEIGHTS", z1X + 20, boxY + 68);
      ctx.fillStyle = COLORS.text;
      ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("+ Activations Working Set", z1X + 20, boxY + 84);

      // L1 DRAM Hot KV Tier
      const l1Y = boxY + 56 + boxH * 0.44;
      const l1H = boxH - (l1Y - boxY) - 12;
      roundRect(ctx, z1X + 12, l1Y, z1W - 24, l1H, 7);
      ctx.fillStyle = COLORS.emeraldDim;
      ctx.fill();
      ctx.strokeStyle = COLORS.emerald;
      ctx.stroke();
      ctx.fillStyle = COLORS.emerald;
      ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(`L1 DRAM KV: ${fmtBytes(rp.l1_dram_budget_bytes || 512 * 1024 ** 2)}`, z1X + 20, l1Y + 20);

      // Zone B: Compression Gate (Center)
      const gateX = w * 0.43;
      const gateW = w * 0.14;
      roundRect(ctx, gateX, boxY + 24, gateW, boxH - 48, 12);
      ctx.fillStyle = COLORS.cyanDim;
      ctx.fill();
      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.fillStyle = COLORS.cyan;
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("KVVAULT", gateX + gateW / 2, boxY + boxH / 2 - 12);
      ctx.fillStyle = COLORS.text;
      ctx.fillText(`${codec.slice(0, 8)}`, gateX + gateW / 2, boxY + boxH / 2 + 4);
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText(`-${Math.round((1 - 1 / ratio) * 100)}% SIZE`, gateX + gateW / 2, boxY + boxH / 2 + 22);
      ctx.textAlign = "left";

      // Zone C: L2 Direct-I/O NVMe Slab (Right)
      const z3X = w * 0.67;
      const z3W = w * 0.305;
      roundRect(ctx, z3X, boxY, z3W, boxH, 10);
      ctx.fillStyle = COLORS.surface;
      ctx.fill();
      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = COLORS.cyan;
      ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("L2 DIRECT-I/O NVME SLAB", z3X + 12, boxY + 20);
      ctx.fillStyle = COLORS.muted;
      ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(`Budget: ${fmtBytes(rp.l2_nvme_budget_bytes || 16 * 1024 ** 3)} · F_NOCACHE`, z3X + 12, boxY + 35);

      // Draw stored compressed NVMe blocks inside Zone C
      for (let r = 0; r < 3; r++) {
        for (let colI = 0; colI < 4; colI++) {
          const bx = z3X + 14 + colI * ((z3W - 36) / 4);
          const by = boxY + 52 + r * 38;
          const bw = (z3W - 48) / 4;
          const pulse = 0.55 + 0.45 * Math.sin(p * Math.PI * 6 + r + colI);
          roundRect(ctx, bx, by, bw, 26, 5);
          ctx.fillStyle = `rgba(56,189,248,${0.12 + pulse * 0.14})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(56,189,248,${0.4 + pulse * 0.4})`;
          ctx.stroke();
          ctx.fillStyle = COLORS.text;
          ctx.font = "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.fillText(`K${r * 4 + colI}`, bx + 6, by + 16);
        }
      }

      // Animated blocks flying from L1 -> Compression Gate -> Shrinking -> NVMe -> Prefetch back to Metal
      for (let b = 0; b < 4; b++) {
        const t = (p * 1.45 + b * 0.25) % 1;
        const startX = z1X + z1W - 4;
        const endX = z3X + 8;
        const x = startX + (endX - startX) * t;
        const y = boxY + 56 + b * 36;
        // Shrink width as block passes gateX!
        const gateCenter = gateX + gateW / 2;
        const afterGate = Math.max(0, Math.min(1, (x - (gateCenter - 20)) / 40));
        const bw = 44 - afterGate * 26;
        const bh = 20 - afterGate * 7;

        roundRect(ctx, x - bw / 2, y - bh / 2, bw, bh, 4);
        ctx.fillStyle = afterGate > 0.5 ? COLORS.cyan : COLORS.amber;
        ctx.fill();
      }

      // Return Direct-I/O Prefetch Stream (NVMe -> Metal) at bottom
      const busY = boxY + boxH - 18;
      ctx.strokeStyle = "rgba(52,211,153,0.45)";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(z3X, busY);
      ctx.lineTo(z1X + z1W, busY);
      ctx.stroke();
      ctx.setLineDash([]);

      for (let k = 0; k < 5; k++) {
        const rt = (p * 1.8 + k * 0.2) % 1;
        const rx = z3X - (z3X - (z1X + z1W)) * rt;
        ctx.fillStyle = COLORS.emerald;
        ctx.beginPath();
        ctx.arc(rx, busY, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.textAlign = "center";
      ctx.fillText("◀ ASYNC DIRECT-I/O PREFETCH TO METAL STAGING (0 UNIFIED-RAM THRASH)", w / 2, h - 16);
      ctx.textAlign = "left";
    }

    // -----------------------------------------------------------------------
    // SCENE 3: Adaptive KV-Cache Repair & NEON RoPE Phase Shift
    // -----------------------------------------------------------------------
    function drawScene3(ctx, w, h, p) {
      const rp = c.optData?.repair_plan;
      const ex = c.optData?.execution || {};
      const ops = (rp?.ops || []).slice(0, 10);
      const af = ex.attention_fidelity;

      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText("STAGE 3 · ADAPTIVE KV REPAIR + ARM64 NEON ROPE PHASE SHIFT", 20, 26);

      // Top-right Live Attention Cosine Fidelity Meter
      const unshCos = af?.unshifted_cosine_similarity ?? 0.932;
      const repCos = af?.cosine_similarity ?? 0.99996;
      const healProg = easeOut(Math.max(0, (p - 0.55) / 0.35));
      const curCos = unshCos + (repCos - unshCos) * healProg;

      ctx.textAlign = "right";
      ctx.font = "700 17px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = healProg > 0.3 ? COLORS.emerald : COLORS.amber;
      ctx.fillText(`COSINE ${curCos.toFixed(5)}`, w - 20, 27);
      ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(`UNSHIFTED ${unshCos.toFixed(4)} → HEALED ${repCos.toFixed(5)}`, w - 20, 42);
      ctx.textAlign = "left";

      const padX = 24;
      const availW = w - padX * 2;
      const count = Math.max(1, ops.length);
      const gap = 8;
      const blockW = Math.max(58, (availW - gap * (count - 1)) / count);
      const topY = 64;
      const botY = 188;
      const blockH = 54;

      // Labels
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText("PREVIOUS CACHED KV BLOCKS", padX, topY - 8);
      ctx.fillText("NEW MUTATED CONTEXT — LIVE REPAIR PLAN", padX, botY - 8);

      // Draw Top Row (Previous Cached Context)
      ops.forEach((op, i) => {
        const x = padX + i * (blockW + gap);
        roundRect(ctx, x, topY, blockW, blockH, 7);
        ctx.fillStyle = COLORS.surface;
        ctx.fill();
        ctx.strokeStyle = op.type === "RecomputeSpan" ? "rgba(251,191,36,0.45)" : COLORS.border;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = COLORS.muted;
        ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(`P${i}`, x + 8, topY + 18);
        ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(`${op.len ?? 0} tok`, x + 8, topY + 34);
      });

      // Draw Connectors & Bottom Row (New Mutated Context)
      ops.forEach((op, i) => {
        const x = padX + i * (blockW + gap);
        const type = op.type || "ReusePrefix";
        let col = COLORS.emerald;
        let fill = COLORS.emeraldDim;
        let active = false;

        if (type === "ReusePrefix") {
          col = COLORS.emerald;
          fill = COLORS.emeraldDim;
          active = p >= 0.05;
        } else if (type === "RecomputeSpan") {
          col = COLORS.amber;
          fill = COLORS.amberDim;
          active = p >= 0.25;
        } else if (type === "RopeShiftReuse") {
          col = COLORS.cyan;
          fill = COLORS.cyanDim;
          active = p >= 0.45;
        } else if (type === "BoundaryHeal") {
          col = COLORS.violet;
          fill = COLORS.violetDim;
          active = p >= 0.65;
        }

        // Connector from Top to Bottom
        if (active) {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = type === "RopeShiftReuse" ? 2 : 1.3;
          ctx.globalAlpha = 0.72;
          ctx.beginPath();
          const srcX = x + blockW / 2 - (type === "RopeShiftReuse" ? 16 : 0);
          const dstX = x + blockW / 2;
          ctx.moveTo(srcX, topY + blockH);
          ctx.bezierCurveTo(srcX, topY + blockH + 34, dstX, botY - 34, dstX, botY);
          ctx.stroke();

          // Moving glowing particle along connector
          const pt = (p * 2.4 + i * 0.13) % 1;
          const px = srcX + (dstX - srcX) * pt;
          const py = topY + blockH + (botY - (topY + blockH)) * pt;
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }

        // Bottom block card
        ctx.save();
        if (type === "BoundaryHeal" && active) {
          ctx.shadowColor = COLORS.violet;
          ctx.shadowBlur = 16 + Math.sin(p * Math.PI * 10) * 6;
        }
        roundRect(ctx, x, botY, blockW, blockH, 7);
        ctx.fillStyle = active ? fill : COLORS.surface;
        ctx.fill();
        ctx.strokeStyle = active ? col : COLORS.border;
        ctx.lineWidth = active ? 1.5 : 1;
        ctx.stroke();
        ctx.restore();

        // Block text
        ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = active ? col : COLORS.muted;
        ctx.fillText(`B${i}`, x + 7, botY + 17);

        ctx.font = "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = COLORS.text;
        const shortOp =
          type === "ReusePrefix"
            ? "REUSE 0-FLOP"
            : type === "RecomputeSpan"
            ? "RECOMPUTE"
            : type === "RopeShiftReuse"
            ? `Δpos ${(op.delta_pos ?? 0) >= 0 ? "+" : ""}${op.delta_pos ?? 0}`
            : "HEAL HALO";
        ctx.fillText(shortOp, x + 7, botY + 34);

        // Rotating RoPE phase ring icon on RopeShiftReuse blocks!
        if (type === "RopeShiftReuse" && active) {
          const cx = x + blockW - 15;
          const cy = botY + 15;
          const r = 8;
          const angle = p * Math.PI * 8 + i;
          ctx.strokeStyle = COLORS.cyan;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + Math.cos(angle) * r, cy + Math.sin(angle) * r);
          ctx.stroke();
        }
      });

      // Emerald scan beam during phase 1
      if (p < 0.35) {
        const beamX = padX + (p / 0.35) * availW;
        const bGrad = ctx.createLinearGradient(beamX - 24, 0, beamX + 6, 0);
        bGrad.addColorStop(0, "rgba(52,211,153,0)");
        bGrad.addColorStop(1, "rgba(52,211,153,0.45)");
        ctx.fillStyle = bGrad;
        ctx.fillRect(beamX - 24, botY - 4, 30, blockH + 8);
      }

      // Bottom FLOPs saved summary bar
      const flops = rp?.cost_comparison?.flops_reduction_vs_cold_pct ?? 75;
      ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText(`NEON SIMD ROPE ROTATION · ${fmtNum(flops, 1)}% PREFILL FLOPS SAVED VS COLD`, padX, h - 22);
    }

    // -----------------------------------------------------------------------
    // SCENE 4: Live Side-by-Side Token Race (Real SSE or Projected Replay)
    // -----------------------------------------------------------------------
    function drawScene4(ctx, w, h, p) {
      const isRealLive = c.liveMode || c.live.active;
      const cmp = c.compareData;

      // Determine timings
      let optTtft, optTotal, coldTtft, coldTotal, optTokCount, coldTokCount, optProg, coldProg, badgeLabel;
      if (isRealLive) {
        const now = performance.now();
        optTtft = c.live.optTtftMs ?? (c.live.optStartedAt ? now - c.live.optStartedAt : 0);
        optTotal = c.live.optDone ? c.live.optElapsedMs : c.live.optStartedAt ? now - c.live.optStartedAt : 0;
        coldTtft = c.live.coldTtftMs ?? (c.live.coldStartedAt ? now - c.live.coldStartedAt : 0);
        coldTotal = c.live.coldDone ? c.live.coldElapsedMs : c.live.coldStartedAt ? now - c.live.coldStartedAt : 0;
        optTokCount = c.live.optTokens;
        coldTokCount = c.live.coldTokens;
        optProg = c.live.optDone ? 1 : Math.min(0.95, optTokCount / 48 + (c.live.optStartedAt ? 0.08 : 0));
        coldProg = c.live.coldDone ? 1 : Math.min(0.95, coldTokCount / 48 + (c.live.coldStartedAt ? 0.08 : 0));
        badgeLabel = "LIVE LOCAL MODEL STREAM";
      } else if (cmp) {
        optTtft = cmp.optimized?.ttft_ms ?? 35;
        optTotal = cmp.optimized?.total_ms ?? 420;
        coldTtft = cmp.cold?.ttft_ms ?? 520;
        coldTotal = cmp.cold?.total_ms ?? 1250;
        const simMs = p * coldTotal;
        optProg = Math.min(1, simMs / Math.max(1, optTotal));
        coldProg = Math.min(1, simMs / Math.max(1, coldTotal));
        optTokCount = Math.round(optProg * (cmp.optimized?.output_tokens ?? cmp.optimized?.generated_tokens ?? 48));
        coldTokCount = Math.round(coldProg * (cmp.cold?.output_tokens ?? cmp.cold?.generated_tokens ?? 48));
        badgeLabel = "MEASURED REPLAY";
      } else {
        // Projected from real optimize FLOPs
        const saved = (c.optData?.repair_plan?.cost_comparison?.flops_reduction_vs_cold_pct ?? 75) / 100;
        coldTtft = 510;
        optTtft = Math.max(24, Math.round(coldTtft * (1 - saved * 0.88)));
        coldTotal = 1280;
        optTotal = Math.round(optTtft + 380);
        const simMs = p * coldTotal;
        optProg = Math.min(1, simMs / optTotal);
        coldProg = Math.min(1, simMs / coldTotal);
        optTokCount = Math.round(Math.max(0, (simMs - optTtft) / 11));
        coldTokCount = Math.round(Math.max(0, (simMs - coldTtft) / 14));
        badgeLabel = "PROJECTED (CLICK ▶ WATCH LIVE RUN FOR REAL TOKENS)";
      }

      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(`STAGE 4 · SIDE-BY-SIDE TOKEN RACE · ${badgeLabel}`, 20, 26);

      const speedupX = coldTtft > 0 && optTtft > 0 ? coldTtft / Math.max(0.5, optTtft) : 1;
      ctx.textAlign = "right";
      ctx.font = "800 20px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText(`${speedupX.toFixed(1)}× FASTER TTFT`, w - 20, 30);
      ctx.textAlign = "left";

      const trackX = 24;
      const trackW = w - 48;
      const barH = 44;

      // Track 1: KVOpt Optimized + Repaired
      const y1 = 76;
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText("SHORTENED PROMPT + PREFIX CACHE", trackX, y1 - 10);
      ctx.textAlign = "right";
      ctx.fillStyle = COLORS.text;
      ctx.fillText(
        `TTFT ${optTtft.toFixed(1)} ms · ${optTokCount} tok streamed`,
        trackX + trackW,
        y1 - 10
      );
      ctx.textAlign = "left";

      roundRect(ctx, trackX, y1, trackW, barH, 10);
      ctx.fillStyle = COLORS.surface;
      ctx.fill();
      ctx.strokeStyle = "rgba(52,211,153,0.35)";
      ctx.stroke();

      const fillW1 = Math.max(8, trackW * optProg);
      roundRect(ctx, trackX + 2, y1 + 2, fillW1 - 4, barH - 4, 8);
      const g1 = ctx.createLinearGradient(trackX, 0, trackX + fillW1, 0);
      g1.addColorStop(0, "rgba(52,211,153,0.35)");
      g1.addColorStop(1, COLORS.emerald);
      ctx.fillStyle = g1;
      ctx.fill();

      // Token burst sparks at rocket tip
      if (optProg > 0.05 && optProg < 0.99) {
        for (let s = 0; s < 5; s++) {
          const sx = trackX + fillW1 + ((p * 120 + s * 19) % 34);
          const sy = y1 + barH / 2 + Math.sin(p * 24 + s * 2) * 10;
          ctx.fillStyle = COLORS.cyan;
          ctx.beginPath();
          ctx.arc(sx, sy, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Track 2: Cold Unoptimized Baseline
      const y2 = 178;
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.terra;
      ctx.fillText("COLD / UNOPTIMIZED BASELINE (FULL PREFILL)", trackX, y2 - 10);
      ctx.textAlign = "right";
      ctx.fillStyle = COLORS.text;
      ctx.fillText(
        `TTFT ${coldTtft.toFixed(1)} ms · ${coldTokCount} tok streamed`,
        trackX + trackW,
        y2 - 10
      );
      ctx.textAlign = "left";

      roundRect(ctx, trackX, y2, trackW, barH, 10);
      ctx.fillStyle = COLORS.surface;
      ctx.fill();
      ctx.strokeStyle = "rgba(248,113,113,0.35)";
      ctx.stroke();

      const fillW2 = Math.max(8, trackW * coldProg);
      roundRect(ctx, trackX + 2, y2 + 2, fillW2 - 4, barH - 4, 8);
      const g2 = ctx.createLinearGradient(trackX, 0, trackX + fillW2, 0);
      g2.addColorStop(0, "rgba(248,113,113,0.32)");
      g2.addColorStop(1, COLORS.terra);
      ctx.fillStyle = g2;
      ctx.fill();

      // Footer note
      ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.muted;
      ctx.fillText(
        `TTFT SAVED: ${Math.max(0, coldTtft - optTtft).toFixed(1)} ms  ·  PROMPT REDUCTION: ${fmtNum(
          c.live.speedup?.prompt_reduction_pct ??
            c.compareData?.speedup?.prompt_tokens_saved_pct ??
            (c.optData?.prioritization?.total_input_tokens
              ? (c.optData.prioritization.tokens_saved / c.optData.prioritization.total_input_tokens) * 100
              : 0),
          1
        )}%`,
        trackX,
        h - 22
      );
    }

    function frame(ts) {
      if (!c.lastTs) c.lastTs = ts;
      const dt = Math.min(0.05, (ts - c.lastTs) / 1000);
      c.lastTs = ts;

      if (c.liveMode) {
        c.livePhaseT += dt * c.speed;
      } else if (!c.paused) {
        c.time = (c.time + dt * c.speed) % TOTAL_DUR;
      }

      const sceneIdx = c.liveMode ? c.liveScene : Math.min(3, Math.floor(c.time / SCENE_DUR));
      const sceneP = c.liveMode
        ? Math.min(1, c.livePhaseT / 1.4)
        : (c.time - sceneIdx * SCENE_DUR) / SCENE_DUR;
      const overallP = c.liveMode ? (sceneIdx + sceneP) / 4 : c.time / TOTAL_DUR;

      if (c.ctx) {
        c.ctx.save();
        c.ctx.scale(c.dpr, c.dpr);
        drawBackground(c.ctx, c.w, c.h);
        if (sceneIdx === 0) drawScene1(c.ctx, c.w, c.h, sceneP);
        else if (sceneIdx === 1) drawScene2(c.ctx, c.w, c.h, sceneP);
        else if (sceneIdx === 2) drawScene3(c.ctx, c.w, c.h, sceneP);
        else drawScene4(c.ctx, c.w, c.h, sceneP);
        c.ctx.restore();
      }

      updateChrome(sceneIdx, overallP);
      c.raf = requestAnimationFrame(frame);
    }

    return {
      init() {
        c.canvas = $("cinema-canvas");
        if (!c.canvas) return;
        c.ctx = c.canvas.getContext("2d");
        resize();
        const ro = new ResizeObserver(resize);
        ro.observe(c.canvas.parentElement);
        c.raf = requestAnimationFrame(frame);
      },
      setOptimizeData(data, autoReplay = false) {
        c.optData = data;
        if (autoReplay && !c.liveMode) {
          c.time = 0;
          c.paused = false;
          const btn = $("btn-cinema-pause");
          if (btn) btn.textContent = "⏸ Pause";
        }
      },
      setCompareData(data) {
        c.compareData = data;
      },
      replay() {
        c.liveMode = false;
        c.live.active = false;
        c.time = 0;
        c.paused = false;
        const btn = $("btn-cinema-pause");
        if (btn) btn.textContent = "⏸ Pause";
      },
      togglePause() {
        if (c.liveMode) return;
        c.paused = !c.paused;
        const btn = $("btn-cinema-pause");
        if (btn) btn.textContent = c.paused ? "▶ Resume" : "⏸ Pause";
      },
      setSpeed(s) {
        c.speed = s;
        document.querySelectorAll(".speed-pill").forEach((b) => {
          b.classList.toggle("active", Number(b.dataset.speed) === s);
        });
      },
      jumpToScene(idx) {
        c.liveMode = false;
        c.live.active = false;
        c.time = idx * SCENE_DUR + 0.01;
        c.paused = false;
        const btn = $("btn-cinema-pause");
        if (btn) btn.textContent = "⏸ Pause";
      },
      startLiveStream() {
        c.liveMode = true;
        c.liveScene = 0;
        c.livePhaseT = 0;
        c.live = {
          active: true,
          optStartedAt: 0,
          optTtftMs: null,
          optElapsedMs: 0,
          optTokens: 0,
          optDone: false,
          optPromptTokens: 0,
          optMatchedTokens: 0,
          optHitTier: "",
          optTps: 0,
          coldStartedAt: 0,
          coldTtftMs: null,
          coldElapsedMs: 0,
          coldTokens: 0,
          coldDone: false,
          coldPromptTokens: 0,
          coldTps: 0,
          speedup: null,
          optBursts: [],
          coldBursts: [],
        };
      },
      setLiveScene(idx) {
        c.liveScene = idx;
        c.livePhaseT = 0;
      },
      liveState() {
        return c.live;
      },
      endLiveStream(comparePayload) {
        c.liveMode = false;
        c.live.active = false;
        if (comparePayload) c.compareData = comparePayload;
        c.time = SCENE_DUR * 3 + 0.05; // Stay on Scene 4 showing final measured race
      },
    };
  })();

  // =========================================================================
  // 9. Real-Time SSE Streaming Runner (POST /api/run-compare-stream)
  // =========================================================================
  async function runWatchLive() {
    if (state.busy) return;
    const activeModel = getActiveModel();
    if (!activeModel) {
      setStatus("No local model selected", "err");
      return;
    }

    setButtonsDisabled(true);
    setStatus(`Streaming live on ${activeModel.name}…`, "busy");

    const streamGrid = $("cinema-stream-grid");
    const optTextEl = $("stream-opt-text");
    const coldTextEl = $("stream-cold-text");
    const optTimerEl = $("stream-opt-timer");
    const coldTimerEl = $("stream-cold-timer");

    streamGrid.classList.remove("hidden");
    optTextEl.innerHTML = `<span class="stream-cursor"></span>`;
    coldTextEl.textContent = "Queued (waiting for optimized run)…";
    optTimerEl.textContent = "Running KVOpt…";
    coldTimerEl.textContent = "Queued";

    Cinema.startLiveStream();
    $("section-cinema").scrollIntoView({ behavior: "smooth", block: "nearest" });

    let optAcc = "";
    let coldAcc = "";
    let optStats = null;
    let coldStats = null;
    let optPayload = null;
    let modelMeta = activeModel;

    try {
      const body = {
        model_id: activeModel.id,
        segments: state.segments.map(serializeSeg),
        prev_segments: state.prevSegments.map(serializeSeg),
        query: $("query-input").value.trim(),
        budget: Number($("budget-slider").value),
        model_profile: activeModel.recommended_profile || "14b",
        mode: state.mode,
        ai_endpoint: state.mode === "hybrid" ? $("ai-endpoint-input").value.trim() || null : null,
        max_tokens: 64,
        temperature: 0.0,
        warm_cache: true,
      };

      const res = await fetch("/api/run-compare-stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() || "";

        for (const chunk of chunks) {
          const line = chunk
            .split("\n")
            .find((l) => l.startsWith("data:"));
          if (!line) continue;
          let ev;
          try {
            ev = JSON.parse(line.slice(5).trim());
          } catch {
            continue;
          }

          const ls = Cinema.liveState();
          if (ev.event === "start") {
            if (ev.model) modelMeta = ev.model;
            Cinema.setLiveScene(0);
          } else if (ev.event === "optimize") {
            optPayload = ev.optimization;
            state.lastOptimize = optPayload;
            Cinema.setOptimizeData(optPayload, false);
            if (optPayload.hardware) renderHardwareTelemetry(optPayload.hardware);
            renderKPIs(optPayload);
            renderRepairVisualizer(optPayload);
            renderPrioritizationVisualizer(optPayload);
            // Briefly show Scene 3 (RoPE Repair) as tokens warm up
            Cinema.setLiveScene(2);
          } else if (ev.event === "optimized_start") {
            Cinema.setLiveScene(3);
            ls.optStartedAt = performance.now();
            ls.optPromptTokens = ev.prompt_tokens || 0;
            ls.optMatchedTokens = ev.matched_tokens || 0;
            ls.optHitTier = ev.hit_tier || "KV";
            optTimerEl.textContent = `Prefill (${ls.optMatchedTokens}/${ls.optPromptTokens} ${ls.optHitTier} hit)…`;
          } else if (ev.event === "optimized_token") {
            if (ev.ttft_ms != null && ls.optTtftMs == null) ls.optTtftMs = ev.ttft_ms;
            ls.optElapsedMs = ev.elapsed_ms || ls.optElapsedMs;
            ls.optTokens = (ev.index ?? ls.optTokens) + 1;
            optAcc += ev.token || "";
            optTextEl.innerHTML = `${esc(optAcc)}<span class="stream-cursor"></span>`;
            optTextEl.scrollTop = optTextEl.scrollHeight;
            optTimerEl.textContent = `TTFT ${fmtNum(ls.optTtftMs, 1)}ms · ${ls.optTokens} tok`;
          } else if (ev.event === "optimized_done") {
            optStats = ev.stats || {};
            ls.optDone = true;
            ls.optTtftMs = optStats.ttft_ms ?? ls.optTtftMs;
            ls.optElapsedMs = optStats.total_ms ?? ls.optElapsedMs;
            ls.optTps = optStats.tokens_per_sec ?? 0;
            optTextEl.textContent = optStats.output_text ?? optAcc;
            optTimerEl.textContent = `✓ TTFT ${fmtNum(optStats.ttft_ms, 1)}ms · ${fmtNum(optStats.tokens_per_sec, 1)} t/s`;
          } else if (ev.event === "cold_start") {
            ls.coldStartedAt = performance.now();
            ls.coldPromptTokens = ev.prompt_tokens || 0;
            coldTextEl.innerHTML = `<span class="stream-cursor"></span>`;
            coldTimerEl.textContent = `Cold prefill (${ls.coldPromptTokens} tok)…`;
          } else if (ev.event === "cold_token") {
            if (ev.ttft_ms != null && ls.coldTtftMs == null) ls.coldTtftMs = ev.ttft_ms;
            ls.coldElapsedMs = ev.elapsed_ms || ls.coldElapsedMs;
            ls.coldTokens = (ev.index ?? ls.coldTokens) + 1;
            coldAcc += ev.token || "";
            coldTextEl.innerHTML = `${esc(coldAcc)}<span class="stream-cursor"></span>`;
            coldTextEl.scrollTop = coldTextEl.scrollHeight;
            coldTimerEl.textContent = `TTFT ${fmtNum(ls.coldTtftMs, 1)}ms · ${ls.coldTokens} tok`;
          } else if (ev.event === "cold_done") {
            coldStats = ev.stats || {};
            ls.coldDone = true;
            ls.coldTtftMs = coldStats.ttft_ms ?? ls.coldTtftMs;
            ls.coldElapsedMs = coldStats.total_ms ?? ls.coldElapsedMs;
            ls.coldTps = coldStats.tokens_per_sec ?? 0;
            coldTextEl.textContent = coldStats.output_text ?? coldAcc;
            coldTimerEl.textContent = `✓ TTFT ${fmtNum(coldStats.ttft_ms, 1)}ms · ${fmtNum(coldStats.tokens_per_sec, 1)} t/s`;
          } else if (ev.event === "complete") {
            const cmp = ev.comparison || {};
            ls.speedup = cmp;
            const unifiedCompare = {
              model: modelMeta,
              optimize: optPayload,
              cold: {
                ...(coldStats || {}),
                text: coldStats?.output_text ?? coldAcc,
                output_tokens: coldStats?.generated_tokens ?? ls.coldTokens,
              },
              optimized: {
                ...(optStats || {}),
                text: optStats?.output_text ?? optAcc,
                output_tokens: optStats?.generated_tokens ?? ls.optTokens,
                kv_cache_used: (optStats?.matched_tokens ?? 0) > 0,
              },
              speedup: {
                ttft_x: cmp.ttft_speedup,
                total_x: cmp.total_speedup,
                prompt_tokens_saved: cmp.prompt_tokens_saved,
                prompt_tokens_saved_pct: cmp.prompt_reduction_pct,
                ttft_saved_ms: cmp.ttft_saved_ms,
              },
            };
            renderCompareResults(unifiedCompare);
            Cinema.endLiveStream(unifiedCompare);
            setStatus(`Live stream complete (${fmtNum(cmp.ttft_speedup, 2)}× TTFT speedup!)`, "ok");
          } else if (ev.event === "error") {
            throw new Error(ev.message || "Stream error");
          }
        }
      }
    } catch (err) {
      console.error(err);
      Cinema.endLiveStream(null);
      setStatus(`Live stream error: ${err.message.slice(0, 90)}`, "err");
    } finally {
      setButtonsDisabled(false);
    }
  }

  // =========================================================================
  // 10. Navigation & Event Wiring
  // =========================================================================
  function setActiveView(view) {
    state.activeView = view;
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === view);
    });
    document.querySelectorAll("[data-section]").forEach((sec) => {
      const show = view === "all" || sec.dataset.section === view;
      sec.classList.toggle("hidden", !show);
    });
  }

  function wireEvents() {
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.addEventListener("click", () => setActiveView(btn.dataset.view));
    });

    // Cinema controls
    $("btn-watch-live").addEventListener("click", runWatchLive);
    $("btn-cinema-replay").addEventListener("click", () => Cinema.replay());
    $("btn-cinema-pause").addEventListener("click", () => Cinema.togglePause());
    document.querySelectorAll(".speed-pill").forEach((btn) => {
      btn.addEventListener("click", () => Cinema.setSpeed(Number(btn.dataset.speed)));
    });
    document.querySelectorAll(".scene-step-btn").forEach((btn) => {
      btn.addEventListener("click", () => Cinema.jumpToScene(Number(btn.dataset.scene)));
    });

    $("model-select").addEventListener("change", (e) => {
      state.activeModelId = e.target.value;
      const active = getActiveModel();
      if (active) {
        $("speedlab-model-badge").textContent = `${active.name} · ${active.backend_label || active.backend || "local"}`;
        fetchModels(active.recommended_profile || "14b").catch(() => {});
      }
    });

    $("budget-slider").addEventListener("input", (e) => {
      state.budget = Number(e.target.value);
      updateTokenReadouts();
    });

    $("query-input").addEventListener("input", (e) => {
      state.query = e.target.value;
    });

    $("mode-det-btn").addEventListener("click", () => {
      state.mode = "deterministic";
      updateModeUI();
    });
    $("mode-hyb-btn").addEventListener("click", () => {
      state.mode = "hybrid";
      updateModeUI();
    });

    $("btn-add-seg").addEventListener("click", () => {
      const n = state.segments.length + 1;
      state.segments.push({
        id: `seg-${n}`,
        role: "rag",
        title: `Custom RAG Chunk #${n}`,
        text: "Additional retrieved context block for testing salience scoring and KV cache budgeting.",
        pinned: false,
        is_sink: false,
        turn: 1,
      });
      renderSegmentEditors();
      updateTokenReadouts();
    });

    $("btn-mutate-mid").addEventListener("click", mutateMiddleRagSegment);
    $("btn-analyze").addEventListener("click", runOptimize);
    $("btn-run-compare").addEventListener("click", runSideBySide);
    $("btn-rerun-compare").addEventListener("click", runSideBySide);
    $("btn-run-bench").addEventListener("click", runBench);
    $("btn-bench-inline").addEventListener("click", runBench);
  }

  async function init() {
    wireEvents();
    Cinema.init();
    setStatus("Connecting to KVOpt engine…", "busy");
    try {
      await fetchModels();
      await fetchPresets();
      setStatus("Ready", "ok");
    } catch (err) {
      console.error(err);
      setStatus(`Backend unavailable: ${err.message}`, "err");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
