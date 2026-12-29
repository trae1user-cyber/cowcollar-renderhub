/* CowCollar phone page (PWA). Polls the RenderHub API and draws the band view. */
(function () {
  "use strict";

  var COLORS = {
    EATING: "#f59e0b",
    RUMINATING: "#22c55e",
    DRINKING: "#38bdf8",
    WALKING: "#a78bfa",
    IDLE: "#94a3b8",
    OTHER: "#64748b"
  };
  var ORDER = ["EATING", "RUMINATING", "IDLE", "WALKING", "DRINKING", "OTHER"];
  var ALERT_TITLES = { heat: "Heat likely", illness: "Possible illness", offline: "Collar quiet" };
  var ALERT_COLORS = { heat: "#f59e0b", illness: "#ef4444", offline: "#94a3b8" };

  var stateData = null;
  var windowSeconds = 13;

  function $(id) { return document.getElementById(id); }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }

  function color(label) { return COLORS[label] || COLORS.OTHER; }

  function fmtDuration(seconds) {
    seconds = Math.max(0, Math.round(Number(seconds) || 0));
    if (seconds < 60) return seconds + " s";
    var minutes = seconds / 60;
    if (minutes < 60) return (minutes < 10 ? minutes.toFixed(1) : Math.round(minutes)) + " min";
    return (minutes / 60).toFixed(1) + " h";
  }

  function fmtClock(iso) {
    if (!iso) return "--";
    var d = new Date(iso);
    if (isNaN(d.getTime())) return "--";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function ago(iso) {
    if (!iso) return "never";
    var d = new Date(iso);
    if (isNaN(d.getTime())) return "never";
    var s = Math.max(0, Math.round((Date.now() - d.getTime()) / 1000));
    if (s < 5) return "just now";
    if (s < 60) return s + " s ago";
    if (s < 3600) return Math.round(s / 60) + " min ago";
    if (s < 86400) return Math.round(s / 3600) + " h ago";
    return Math.round(s / 86400) + " d ago";
  }

  function getJSON(url) {
    return fetch(url, { cache: "no-store" }).then(function (res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    });
  }

  // -- tabs ------------------------------------------------------------------
  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (tab) {
    tab.addEventListener("click", function () {
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (t) {
        t.classList.toggle("active", t === tab);
      });
      Array.prototype.forEach.call(document.querySelectorAll(".page"), function (page) {
        page.classList.toggle("hidden", page.id !== "page-" + tab.dataset.page);
      });
      window.scrollTo({ top: 0 });
    });
  });

  // -- render: header + hero -------------------------------------------------
  function renderState(s) {
    stateData = s;
    windowSeconds = s.window_seconds || 13;
    var dev = s.device || {};
    $("cowName").textContent = "Cow " + (s.cow_id || "cow-001");

    var live = $("livePill");
    live.classList.toggle("on", !!dev.online);
    $("liveText").textContent = dev.online ? "Live" : "Offline";
    $("updated").textContent = dev.total
      ? (dev.hz ? dev.hz + " Hz · " : "") + "seen " + ago(dev.last_seen)
      : "no samples yet";

    // current window
    var cur = s.current;
    var ring = $("ring");
    if (!cur) {
      ring.style.setProperty("--p", "0");
      ring.style.setProperty("--c", "#334155");
      $("curBehavior").textContent = "--";
      $("curConf").textContent = "waiting for data";
      $("postureChip").textContent = "Posture --";
      $("rawChip").classList.add("hidden");
      $("heroNote").textContent = "Waiting for the first " + windowSeconds + " s window after the collar connects.";
    } else {
      var conf = Number(cur.behavior_conf || 0);
      ring.style.setProperty("--p", String(Math.max(0.04, Math.min(1, conf))));
      ring.style.setProperty("--c", color(cur.behavior));
      $("curBehavior").textContent = cur.behavior || "--";
      $("curConf").textContent = Math.round(conf * 100) + "% sure";
      $("postureChip").textContent = "Posture " + (cur.posture || "UNKNOWN");
      var raw = $("rawChip");
      if (cur.behavior_raw && cur.behavior_raw !== cur.behavior) {
        raw.textContent = "raw " + cur.behavior_raw;
        raw.classList.remove("hidden");
      } else {
        raw.classList.add("hidden");
      }
      var note = "Updated " + ago(cur.at) + " · " + windowSeconds + " s window";
      if (cur.changed) note += " · new bout";
      if (!dev.online) note += " · collar offline, showing last decision";
      $("heroNote").textContent = note;
    }

    // today bars
    var today = s.today || { labels: {}, total: 0, seconds: 0 };
    $("todayTotal").textContent = fmtDuration(today.seconds) + " tracked";
    var labels = today.labels || {};
    var maxSeconds = 1;
    ORDER.forEach(function (label) {
      maxSeconds = Math.max(maxSeconds, (labels[label] || {}).seconds || 0);
    });
    var html = "";
    ORDER.forEach(function (label) {
      var item = labels[label] || { decisions: 0, seconds: 0, share: 0 };
      var pct = item.seconds ? Math.max(2, Math.round((item.seconds / maxSeconds) * 100)) : 0;
      html += '<div class="bar-row" title="' + Math.round((item.share || 0) * 100) + '% of today">' +
        '<span class="bar-name"><span class="dot" style="background:' + color(label) + '"></span>' + label + "</span>" +
        '<div class="track"><div class="fill" style="width:' + pct + "%;background:" + color(label) + '"></div></div>' +
        '<span class="bar-val">' + fmtDuration(item.seconds) + "</span></div>";
    });
    $("todayList").innerHTML = html;

    // device tab
    var storage = s.storage || {};
    $("storageMode").textContent = storage.mode === "mongodb" ? "MongoDB" : "memory (not saved)";
    var deviceRows = [
      ["Cow", s.cow_id || "--"],
      ["Device", dev.device_id || "--"],
      ["Status", dev.online ? "Online" : "Offline", dev.online ? "good" : "bad"],
      ["Last sample", ago(dev.last_seen)],
      ["Sample rate", (dev.hz || 0) + " Hz"],
      ["Samples received", String(dev.total || 0)],
      ["Data gaps", String(dev.gaps || 0)],
      ["Window fill", Math.round((dev.fill || 0) * 100) + "% of " + (dev.need || 325)],
      ["Decisions saved", String(dev.windows || 0) + " this run"],
      ["Storage", storage.mode === "mongodb" ? "MongoDB Atlas" : "memory only"],
      ["Last sync", fmtClock(s.now)]
    ];
    if (dev.predict_error) deviceRows.push(["Error", dev.predict_error, "bad"]);
    $("deviceInfo").innerHTML = deviceRows.map(function (row) {
      return '<div class="kv-row"><span class="k">' + esc(row[0]) + '</span><span class="v ' +
        (row[2] || "") + '">' + esc(row[1]) + "</span></div>";
    }).join("");

    var m = s.model || {};
    function pct(value) { return value == null ? "--" : (Number(value) * 100).toFixed(1) + "%"; }
    var modelRows = [
      ["Ready", m.ready ? "Yes" : "No: " + (m.error || "no model"), m.ready ? "good" : "bad"],
      ["Trained", m.trained_at ? String(m.trained_at).slice(0, 16).replace("T", " ") : "--"],
      ["Behavior accuracy", pct(m.accuracy)],
      ["After smoothing", pct(m.accuracy_smoothed)],
      ["Posture accuracy", pct(m.posture_accuracy)],
      ["Trust", m.trust || "--"],
      ["Recordings", m.recording_count == null ? "--" : String(m.recording_count)],
      ["Window", (m.window_seconds || windowSeconds) + " s"]
    ];
    $("modelInfo").innerHTML = modelRows.map(function (row) {
      return '<div class="kv-row"><span class="k">' + esc(row[0]) + '</span><span class="v ' +
        (row[2] || "") + '">' + esc(row[1]) + "</span></div>";
    }).join("");

    renderOpenAlerts(s.alerts || []);
  }

  function renderOpenAlerts(open) {
    var badge = $("alertBadge");
    if (open && open.length) {
      badge.textContent = String(open.length);
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  }

  // -- render: insights + alerts ---------------------------------------------
  function renderInsights(ins) {
    var base = ins.baseline || {};
    var indices = ins.today_indices || {};
    $("baselineNote").textContent = base.sufficient
      ? "Baseline: " + base.clean_days + " clean days"
      : "Learning: " + (base.clean_days || 0) + " clean days";

    var tiles = [
      { key: "activity", name: "Activity", hint: "walking vs normal" },
      { key: "rumination", name: "Rumination", hint: "chewing vs normal" },
      { key: "eating", name: "Eating", hint: "feed vs normal" },
      { key: "idle", name: "Idle", hint: "rest vs normal" }
    ];
    $("insightTiles").innerHTML = tiles.map(function (tile) {
      var value = indices[tile.key];
      var cls = "";
      var text = "--";
      if (value != null) {
        text = Math.round(value) + "%";
        if (value > 140) cls = "warn";
        else if (value < 65) cls = "bad";
        else if (value >= 85 && value <= 115) cls = "good";
      }
      return '<div class="tile ' + cls + '"><div class="tile-name">' + tile.name +
        '</div><div class="tile-value">' + text + '</div><div class="tile-note">' +
        (value == null ? "needs baseline" : "100% = " + tile.hint) + "</div></div>";
    }).join("");
    $("baselineHint").textContent = base.sufficient
      ? (base.note || "Alerts compare each hour with this cow's own normal days.")
      : (base.note || "The baseline builds from finished days. Alerts start after 7 clean days.");

    // alerts tab
    var alerts = ins.alerts || [];
    var open = alerts.filter(function (a) { return a.status === "open"; });
    $("alertCount").textContent = open.length ? open.length + " open" : "all clear";
    renderOpenAlerts(open);
    if (!alerts.length) {
      $("alertList").innerHTML = '<div class="empty">No alerts yet. Heat, illness and collar-offline checks run every hour.</div>';
      return;
    }
    $("alertList").innerHTML = alerts.map(function (a) {
      var kind = a.type || "alert";
      var title = ALERT_TITLES[kind] || kind;
      var sev = a.severity === "high" ? "bad" : (a.severity === "medium" ? "warn" : "");
      var cls = a.status === "open" ? sev : "closed";
      var when = a.status === "open"
        ? "opened " + fmtClock(a.opened_at)
        : "closed " + fmtClock(a.closed_at) + " · opened " + fmtClock(a.opened_at);
      return '<div class="row ' + cls + '"><span class="dot" style="background:' +
        (ALERT_COLORS[kind] || "#94a3b8") + '"></span><div class="grow"><div class="title">' +
        esc(title) + (a.status === "open" ? "" : " (closed)") + '</div><div class="desc">' +
        esc(a.message || "") + '</div></div><div class="side">' + esc(when) + "</div></div>";
    }).join("");
  }

  // -- render: timeline ------------------------------------------------------
  function renderTimeline(rows, decisions) {
    var byHour = {};
    (rows || []).forEach(function (row) { byHour[row.hour] = row; });

    var now = new Date();
    now.setMinutes(0, 0, 0);
    var slots = [];
    var html = "";
    for (var i = 23; i >= 0; i--) {
      var d = new Date(now.getTime());
      d.setHours(d.getHours() - i);
      var key = d.toISOString().slice(0, 13);
      var row = byHour[key];
      var bg = "#1e293b";
      var tip = d.getHours() + ":00 · no data";
      if (row && row.decisions) {
        var best = "OTHER";
        var bestShare = -1;
        ["EATING", "RUMINATING", "DRINKING", "WALKING", "IDLE", "OTHER"].forEach(function (label) {
          var share = row[label.toLowerCase() + "_share"] || 0;
          if (share > bestShare) { bestShare = share; best = label; }
        });
        bg = color(best);
        tip = d.getHours() + ":00 · " + best + " " + Math.round(bestShare * 100) + "% · " + row.decisions + " decisions";
      }
      html += '<div class="slot" style="background:' + bg + '" title="' + esc(tip) + '"></div>';
    }
    $("strip").innerHTML = html;

    $("legend").innerHTML = ORDER.map(function (label) {
      return '<span><i style="background:' + color(label) + '"></i>' + label + "</span>";
    }).join("");

    if (!decisions || !decisions.length) {
      $("recentList").innerHTML = '<div class="empty">No decisions in the last 24 hours.</div>';
      return;
    }
    $("recentList").innerHTML = decisions.map(function (d) {
      return '<div class="row"><span class="dot" style="background:' + color(d.behavior) +
        '"></span><div class="grow"><div class="title">' + esc(d.behavior) +
        ' <span class="muted">· ' + esc(d.posture || "UNKNOWN") + '</span></div><div class="desc">' +
        (d.changed ? "new bout · " : "") + "raw " + esc(d.behavior_raw || d.behavior) +
        '</div></div><div class="side">' + Math.round((d.behavior_conf || 0) * 100) +
        "% · " + fmtClock(d.at) + "</div></div>";
    }).join("");
  }

  // -- polling ---------------------------------------------------------------
  function refreshState() {
    getJSON("/api/state").then(renderState).catch(function (err) {
      $("livePill").classList.remove("on");
      $("liveText").textContent = "Offline";
      $("updated").textContent = "cannot reach server (" + err.message + ")";
    });
  }

  function refreshInsights() {
    getJSON("/api/insights").then(renderInsights).catch(function () { /* keep old view */ });
  }

  function refreshTimeline() {
    Promise.all([
      getJSON("/api/decisions?hours=24&limit=30"),
      getJSON("/api/timeline?hours=24")
    ]).then(function (out) {
      renderTimeline(out[1].rows || [], out[0].decisions || []);
    }).catch(function () { /* keep old view */ });
  }

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", function () {
      navigator.serviceWorker.register("/sw.js").catch(function () { /* optional */ });
    });
  }

  refreshState();
  refreshInsights();
  refreshTimeline();
  setInterval(refreshState, 4000);
  setInterval(refreshInsights, 15000);
  setInterval(refreshTimeline, 15000);
})();
