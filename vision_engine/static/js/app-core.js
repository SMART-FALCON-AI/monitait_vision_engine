// v4.0.140 — global length formatter, decoupled from "meter".
// Reads `encoder_unit` (any operator-chosen label — Meter, Batch, Cubic
// Meter, mm, tile, …) and `encoder_units_per_unit` (encoder pulses per 1
// of those units) from a small cache seeded on every /api/status tick.
// When upu > 0, returns "12.3 Batch"; otherwise "12,345 units".
// Used by dashboard tile, score-per-shipment chart, quality strip, and
// camera×length axis so every length display in the UI is in the SAME
// operator-chosen unit.
//
// Legacy: v4.0.137 called this cache `upm` (units-per-meter). v4.0.140
// renames the field to `upu` (units-per-unit); still seeded from either
// wire field name so an older backend on the same LAN keeps working.
window._lengthCache = { upu: 0, unit: 'units' };
window.formatLength = function (value, opts) {
    opts = opts || {};
    const raw = Number(value);
    if (!Number.isFinite(raw)) return '—';
    const upu  = Number(window._lengthCache.upu)  || 0;
    const unit = window._lengthCache.unit || 'units';
    if (upu > 0) {
        const converted = raw / upu;
        if (opts.numeric) return converted;
        const abs = Math.abs(converted);
        // < 10 units → one decimal so operators see "3.2 Batch", not "3 Batch";
        // else round to the nearest whole unit so long rolls read as
        // "1,234 Meter" not "1,234.7 Meter".
        const s = abs < 10 ? converted.toFixed(1) : Math.round(converted).toLocaleString();
        return s + ' ' + unit;
    }
    if (opts.numeric) return raw;
    return raw.toLocaleString() + ' ' + unit;
};

// Update UI with status data (used by SSE stream)
function updateStatusUI(data) {
    // v4.0.140 — seed the length cache from every /api/status tick. Reads
    // the new `encoder_units_per_unit` field first, falls back to legacy
    // `encoder_units_per_meter` so a page loaded before v4.0.140 backend
    // was deployed keeps working. Kept BEFORE the tile updates below so
    // #length-value formats with the fresh conversion the moment the
    // operator saves it in Advanced tab.
    if (data && data.encoder_unit) window._lengthCache.unit = data.encoder_unit;
    if (data) {
        const rawUpu = (data.encoder_units_per_unit !== undefined)
            ? data.encoder_units_per_unit
            : data.encoder_units_per_meter;
        if (rawUpu === null || rawUpu === undefined) {
            window._lengthCache.upu = 0;
        } else {
            const _v = Number(rawUpu);
            window._lengthCache.upu = Number.isFinite(_v) && _v > 0 ? _v : 0;
        }
    }
    // v4.0.156 — Auto-cutoff on/off badge next to Shipment. Reads three
    // fields the backend now exposes on /api/status: auto_cutoff_enabled,
    // auto_cutoff_metric, auto_cutoff_threshold. Grey when disabled,
    // green with the active threshold + unit when enabled.
    try {
        const badge = document.getElementById('auto-cutoff-badge');
        if (badge && (data.auto_cutoff_enabled !== undefined)) {
            const enabled = !!data.auto_cutoff_enabled;
            const metric = data.auto_cutoff_metric || 'length';
            const thr = Number(data.auto_cutoff_threshold);
            // 4.0.176 — rule-based cutoff procedures (procedures with
            // action=shipment_close) run INDEPENDENTLY of the time/encoder
            // metric. Backend surfaces them as `cutoff_rules` (array of
            // names). Badge shows the union so operators see BOTH sources
            // active at once, e.g. "Auto Cut-Off: on (1800 sec) + rules:
            // MyRuleA, MyRuleB".
            const rules = Array.isArray(data.cutoff_rules) ? data.cutoff_rules : [];
            const rulesActive = rules.length > 0;
            badge.style.display = 'inline-block';
            if (enabled || rulesActive) {
                const parts = [];
                if (enabled) {
                    let unit;
                    if (metric === 'encoder')       unit = 'pulses';
                    else if (metric === 'time_sec') unit = 'sec';
                    else                            unit = (window._lengthCache && window._lengthCache.unit) || 'unit';
                    const val = Number.isFinite(thr) ? thr : 0;
                    parts.push(`${val} ${unit}`);
                }
                if (rulesActive) {
                    const shown = rules.slice(0, 3).join(', ');
                    const suffix = rules.length > 3 ? ` +${rules.length - 3}` : '';
                    parts.push(`rules: ${shown}${suffix}`);
                }
                // 4.0.480 — short form ("Cut-Off: rules: TB") so the rule names fit on the
                // one-line Shipment header; the full description stays in the tooltip.
                badge.textContent = `Cut-Off: ${parts.join(' + ')}`;
                badge.style.background = 'rgba(34,197,94,0.20)';
                badge.style.color = '#86efac';
                badge.style.border = '1px solid rgba(34,197,94,0.55)';
                const timeDesc = enabled
                    ? `time/encoder cutoff fires when ${metric === 'length' ? 'length' : metric === 'encoder' ? 'encoder pulses' : 'seconds elapsed'} reaches ${Number.isFinite(thr) ? thr : 0}`
                    : 'time/encoder cutoff disabled';
                const ruleDesc = rulesActive
                    ? `Rule-based cutoff enabled: ${rules.join(', ')}`
                    : 'No rule-based cutoff procedures enabled';
                badge.title = `${timeDesc}. ${ruleDesc}.`;
            } else {
                badge.textContent = 'Cut-Off: off';
                badge.style.background = 'rgba(148,163,184,0.15)';
                badge.style.color = '#94a3b8';
                badge.style.border = '1px solid rgba(148,163,184,0.35)';
                badge.title = 'Auto-cutoff disabled. Enable in Advanced tab (time/encoder/length) or add a rule-based procedure (Advanced → Rules → Action: Close shipment).';
            }
        }
    } catch (_e) {}
    document.getElementById('encoder-value').textContent = data.encoder_value || 0;
    // 4.0.54 — Length = encoder_value - shipment_start_encoder. Server clamps
    // to 0 when shipment is inactive so this line stays simple.
    // v4.0.137 — formatted through window.formatLength so the dashboard tile
    // shows meters when calibration is set.
    const _lengthEl = document.getElementById('length-value');
    if (_lengthEl) _lengthEl.textContent = window.formatLength(data.length || 0);
    document.getElementById('speed-value').textContent = (data.ppm || 0).toFixed ? (data.ppm || 0).toFixed(2) : data.ppm || 0;
    document.getElementById('pps-value').textContent = data.pps || 0;
    document.getElementById('ok-counter').textContent = data.ok_counter || 0;
    document.getElementById('ng-counter').textContent = data.ng_counter || 0;
    document.getElementById('eject-ok-counter').textContent = data.eject_ok_counter || 0;
    document.getElementById('eject-ng-counter').textContent = data.eject_ng_counter || 0;
    document.getElementById('downtime-value').textContent = data.downtime_seconds || 0;
    document.getElementById('analog-value').textContent = data.analog_value || 0;
    document.getElementById('power-value').textContent = data.power_value || 0;
    const shipmentText = document.getElementById('shipment-text');
    if (shipmentText) {
        shipmentText.textContent = data.shipment || 'no_shipment';
    }
    document.getElementById('ejector-queue').textContent = data.ejector_queue_length || 0;
    document.getElementById('ejector-offset').textContent = data.ejector_offset || 0;

    // Ejector Active indicator
    const ejRunInd = document.getElementById('ejector-running-indicator');
    const ejRunVal = document.getElementById('ejector-running');
    if (data.ejector_running) {
        ejRunInd.className = 'movement-indicator movement-moving';
        ejRunVal.textContent = '';
    } else {
        ejRunInd.className = 'movement-indicator movement-stopped';
        ejRunVal.textContent = '';
    }

    // Ejector Enabled indicator
    const ejEnInd = document.getElementById('ejector-enabled-indicator');
    const ejEnVal = document.getElementById('ejector-enabled');
    if (data.ejector_enabled) {
        ejEnInd.className = 'movement-indicator movement-moving';
        ejEnVal.textContent = '';
    } else {
        ejEnInd.className = 'movement-indicator movement-stopped';
        ejEnVal.textContent = '';
    }

    // Update movement status
    const movementIndicator = document.getElementById('movement-indicator');
    const movementValue = document.getElementById('movement-value');
    if (data.is_moving) {
        movementIndicator.className = 'movement-indicator movement-moving';
        movementValue.textContent = '';
    } else {
        movementIndicator.className = 'movement-indicator movement-stopped';
        movementValue.textContent = '';
    }

    // Update U/B/Warning status circles
    const status = data.status || {};
    const uEl = document.getElementById('U-status');
    const bEl = document.getElementById('B-status');
    const wEl = document.getElementById('warning-status');
    if (uEl) uEl.className = 'status-circle U' + (status.U ? ' active' : '');
    if (bEl) bEl.className = 'status-circle B' + (status.B ? ' active' : '');
    if (wEl) wEl.className = 'status-circle warning' + (status.warning ? ' active' : '');

    // Update serial device status
    const serialDevice = data.serial_device || {};
    const serialDot = document.getElementById('serial-device-dot');
    const serialText = document.getElementById('serial-device-text');
    const serialInfo = document.getElementById('serial-device-info');
    if (serialDot && serialText && serialInfo) {
        if (serialDevice.connected) {
            serialDot.style.background = '#28a745';
            serialText.textContent = 'Connected';
            serialText.style.color = '#28a745';
            serialInfo.textContent = `${serialDevice.port} @ ${serialDevice.baudrate} (${serialDevice.mode})`;
        } else {
            serialDot.style.background = '#dc3545';
            serialText.textContent = 'Disconnected';
            serialText.style.color = '#dc3545';
            serialInfo.textContent = `${serialDevice.port} not accessible`;
        }
    }

    // Update device status in sidebar
    const deviceStatus = document.getElementById('device-status');
    if (deviceStatus) {
        if (serialDevice.connected) {
            deviceStatus.textContent = 'Device connected';
            deviceStatus.style.color = 'var(--success-color)';
        } else {
            deviceStatus.textContent = 'Serial not connected';
            deviceStatus.style.color = 'var(--text-secondary)';
        }
    }

    // Update verbose configuration values
    const v = data.verbose_data || {};
    const setVerbose = (id, key) => {
        const el = document.getElementById(id);
        if (el) el.textContent = (v[key] === undefined || v[key] === null) ? '-' : v[key];
    };
    setVerbose('v-ood', 'OOD');
    setVerbose('v-odp', 'ODP');
    setVerbose('v-odl', 'ODL');
    setVerbose('v-oef', 'OEF');
    setVerbose('v-nod', 'NOD');
    setVerbose('v-ndp', 'NDP');
    setVerbose('v-ndl', 'NDL');
    setVerbose('v-nef', 'NEF');
    setVerbose('v-ext', 'EXT');
    setVerbose('v-bud', 'BUD');
    setVerbose('v-dwt', 'DWT');

    // Populate OK/NG config inputs from verbose data (skip if user is editing)
    // 4.0.453 — also skip a value the operator TYPED and has not sent yet: pressing Set moves
    // the focus to the button, the next status tick (up to 10/s) rewrote the input, and the
    // click then sent the board's OLD value (shown as "OK").
    const setInput = (id, key) => {
        const el = document.getElementById(id);
        if (el && document.activeElement !== el && el.dataset.dirty !== '1'
                && v[key] !== undefined && v[key] !== null) {
            el.value = v[key];
        }
    };
    setInput('ok-offset-delay', 'OOD');
    setInput('ok-duration-pulses', 'ODP');
    setInput('ok-duration-percent', 'ODL');
    setInput('ok-encoder-factor', 'OEF');
    setInput('ng-offset-delay', 'NOD');
    setInput('ng-duration-pulses', 'NDP');
    setInput('ng-duration-percent', 'NDL');
    setInput('ng-encoder-factor', 'NEF');
}

// Server-Sent Events for real-time status updates
let statusEventSource = null;
let _lastSSETime = Date.now();
let _sseWatchdog = null;

function startStatusStream() {
    if (statusEventSource) {
        statusEventSource.close();
    }

    statusEventSource = new EventSource('/api/status/stream');
    const dataSource = document.getElementById('dataSource');

    // Watchdog: if no SSE message received for 15s, force reconnect
    if (_sseWatchdog) clearInterval(_sseWatchdog);
    _sseWatchdog = setInterval(function() {
        if (Date.now() - _lastSSETime > 15000) {
            console.log('[SSE] No data for 15s, reconnecting...');
            if (statusEventSource) statusEventSource.close();
            statusEventSource = null;
            startStatusStream();
        }
    }, 5000);

    statusEventSource.onmessage = function(event) {
        try {
            _lastSSETime = Date.now();
            const data = JSON.parse(event.data);
            // 4.0.455 — the server's keep-alive / wake packet ({"wake": true}) is not a status:
            // fed to updateStatusUI it zeroed the counters and flashed "Serial: Disconnected /
            // undefined not accessible" on every reconnect
            if (data && data.wake && Object.keys(data).length <= 2) return;

            // 4.0.7 — removed per-event console.log. At 45 FPS this was flooding
            // the console with hundreds of thousands of messages per shift,
            // which DevTools' message buffer eventually chokes on. Re-enable
            // with `?debug=sse` if needed:
            if (data.detection_event && /(\?|&)debug=sse(\b|&)/.test(location.search)) {
                console.log('[SSE] Detection event:', data.detection_event);
            }

            updateStatusUI(data);

            // Update cameras from SSE
            if (data.cameras) {
                updateCameraTable(data.cameras);
            }

            // Update inference stats from SSE
            if (data.inference) {
                const inf = data.inference;
                const avgTimeEl = document.getElementById('avg-inference-time');
                const fpsEl = document.getElementById('inference-fps');
                if (avgTimeEl) avgTimeEl.textContent = inf.avg_time_ms.toFixed(1) + ' ms';
                if (fpsEl) fpsEl.textContent = (inf.inference_fps || 0).toFixed(1) + ' FPS';

                // Process detections for audio alerts
                if (inf.last_detection) {
                    processDetectionForAudio(inf.last_detection);
                }
            }

            // Update health/infrastructure from SSE
            if (data.health) {
                const updateInfraStatus = (prefix, available) => {
                    const dot = document.getElementById(`${prefix}-dot`);
                    const text = document.getElementById(`${prefix}-text`);
                    if (dot && text) {
                        dot.style.background = available ? '#28a745' : '#6c757d';
                        text.textContent = available ? 'Connected' : 'Not Available';
                        text.style.color = available ? '#28a745' : '#6c757d';
                    }
                };
                updateInfraStatus('redis', data.health.redis === 'connected');

                // Update DB status from SSE health
                const dbStatusSSE = document.getElementById('db-status');
                if (dbStatusSSE && data.health.db) {
                    const dbOk = data.health.db === 'connected';
                    dbStatusSSE.textContent = dbOk ? 'Connected' : 'Disconnected';
                    dbStatusSSE.style.background = dbOk ? '#28a745' : '#dc3545';
                }

                const restartWarning = document.getElementById('gradio-restart-warning');
                if (restartWarning) {
                    restartWarning.style.display = data.health.gradio_needs_restart ? 'inline' : 'none';
                }
            }

            // Process detection events for audio alerts
            // 4.0.428 — the server re-sends the newest event on every 100 ms tick while it
            // is < 5 s old; handle each event ONCE (by its timestamp). Without this, one
            // defect gave ~5 beeps and ~3 narrations (only the cooldowns capped it).
            if (data.detection_event && data.detection_event.details && data.detection_event.details.detections
                    && data.detection_event.timestamp !== window._mveLastDetEventTs) {
                window._mveLastDetEventTs = data.detection_event.timestamp;
                processDetectionForAudio(data.detection_event.details);
            }

            // Process detections for audio alerts (if detections come directly in data)
            if (data.detections) {
                processDetectionForAudio(data);
            }
        } catch (e) {
            console.error('Error parsing SSE data:', e);
        }
    };

    statusEventSource.onerror = function(error) {
        console.log('SSE reconnecting...');
        if (dataSource) { dataSource.textContent = 'RECONNECTING'; dataSource.className = 'data-source'; }
    };

    statusEventSource.onopen = function() {
        console.log('SSE connected');
        _lastSSETime = Date.now();
        if (dataSource) { dataSource.textContent = 'LIVE'; dataSource.className = 'data-source serial'; }
    };
}

// Auto-resume when tab becomes visible again (after inactivity/sleep)
document.addEventListener('visibilitychange', function() {
    if (!document.hidden) {
        console.log('[Dashboard] Tab visible again, reconnecting...');
        startStatusStream();
        // 4.0.428 — not while a reconnect is already scheduled (timelineWs is null for the
        // whole 2 s gap): that opened a second socket, and both kept their own reconnect
        // loops — duplicate timeline sockets for days.
        if (typeof connectTimelineWs === 'function' && !timelineWs && !window._mveTlReconnectTimer) {
            connectTimelineWs();
        }
        // Auto-resume timeline if it was paused
        const toggleBtn = document.getElementById('timeline-toggle-auto');
        if (toggleBtn && !window.timelineAutoUpdate) {
            toggleBtn.click(); // triggers resume
        }
    }
});

// Timeline WebSocket — event-driven push (replaces polling)
let timelineWs = null;
let timelineWsPage = 0;
function connectTimelineWs() {
    // 4.0.428 — never a second socket next to a live / connecting one
    if (timelineWs && (timelineWs.readyState === WebSocket.OPEN || timelineWs.readyState === WebSocket.CONNECTING)) return;
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    // 4.0.377 — pass mark/thickness on the connect URL so the very first frame after a
    // (re)connect already carries the red box (no no-box flash while the server waits
    // for our first message).
    const _m = (window._markEjectsOn && window._markEjectsOn()) ? '1' : '0';
    const _t = (window._markEjectsThickness ? window._markEjectsThickness() : 3);
    // 4.0.389 ONE-GATE - no per-client mark flag. The server decides from
    // timeline_config, so a reconnect can never deliver a red strip whose
    // outline has not arrived yet.
    timelineWs = new WebSocket(`${proto}//${location.host}/ws/timeline`);
    timelineWs.binaryType = 'arraybuffer';
    timelineWs.onopen = () => {
        // 4.0.374 — announce our page + mark-ejects + thickness on every (re)connect
        // so server-pushed live frames carry the red box immediately. Without this a
        // silent WS reconnect reset the server's mark state to OFF, so the box would
        // "sometimes" vanish until the operator next toggled or navigated.
        try { timelineWsSendPage(timelineWsPage || 0); } catch (e) {}
    };
    timelineWs.onmessage = (e) => {
        if (typeof e.data === 'string') {
            // Parse timeline metadata JSON
            try {
                const meta = JSON.parse(e.data);
                if (meta.type === 'timeline_meta') {
                    // 4.0.453 — held until ITS image arrives (the server sends meta, then the
                    // JPEG). It was applied at once even while paused, when the image is
                    // dropped: a click on the frozen picture was mapped through the NEWER
                    // meta and the drawer opened another product's frame.
                    window._timelineMetaPending = meta;
                }
            } catch(err) {}
            return;
        }
        if (!window.timelineAutoUpdate) { window._timelineMetaPending = null; return; } // respect Stop button
        if (window._timelineMetaPending) {
            window._timelineMeta = window._timelineMetaPending;
            window._timelineMetaPending = null;
        }
        const blob = new Blob([e.data], {type: 'image/jpeg'});
        const url = URL.createObjectURL(blob);
        const img = document.getElementById('timeline-slide');
        if (img) {
            if (img._blobUrl) URL.revokeObjectURL(img._blobUrl);
            img._blobUrl = url;
            img.src = url;
        }
    };
    timelineWs.onclose = () => {
        timelineWs = null;
        if (window._mveTlReconnectTimer) return;          // 4.0.428 — one reconnect at a time
        window._mveTlReconnectTimer = setTimeout(() => {
            window._mveTlReconnectTimer = null;
            if (!timelineWs) connectTimelineWs();
        }, 2000);
    };
    timelineWs.onerror = () => {}; // onclose will handle reconnect
}
function startTimelineRefresh() { connectTimelineWs(); }
// Send page number to server when user navigates timeline
function timelineWsSendPage(page) {
    timelineWsPage = page;
    if (timelineWs && timelineWs.readyState === WebSocket.OPEN) {
        // 4.0.369/4.0.372 — carry the "mark ejected frames" toggle + box thickness
        // to the server (page|mark|thickness).
        const mark = (window._markEjectsOn && window._markEjectsOn()) ? '1' : '0';
        const thick = (window._markEjectsThickness ? window._markEjectsThickness() : 3);
        timelineWs.send(String(page) + '|' + mark + '|' + thick);
    }
}

// Fetch health data (infrastructure status) - called periodically
function fetchHealth() {
    return fetch('/health')
        .then(response => response.json())
        .then(data => {
            // Update version display
            const versionEl = document.getElementById('app-version');
            if (versionEl && data.version) {
                versionEl.textContent = 'v' + data.version;
                document.title = 'MVE v' + data.version;   // 4.0.428 — product name is MVE
            }
            const restartWarning = document.getElementById('gradio-restart-warning');
            if (restartWarning) {
                restartWarning.style.display = data.gradio_needs_restart ? 'inline' : 'none';
            }
            if (data.cameras) {
                updateCameraTable(data.cameras);
            }

            // Update Redis status
            const redisDot = document.getElementById('redis-dot');
            const redisText = document.getElementById('redis-text');
            if (redisDot && redisText) {
                const redisOk = data.redis === 'connected';
                redisDot.style.background = redisOk ? '#28a745' : '#6c757d';
                redisText.textContent = redisOk ? 'Connected' : 'Not Available';
                redisText.style.color = redisOk ? '#28a745' : '#6c757d';
            }

            // Update DB status
            const dbStatusEl = document.getElementById('db-status');
            if (dbStatusEl) {
                const dbOk = data.db === 'connected';
                dbStatusEl.textContent = dbOk ? 'Connected' : 'Disconnected';
                dbStatusEl.style.background = dbOk ? '#28a745' : '#dc3545';
            }

            // Update Pipeline status (YOLO/Gradio)
            const pipelineDot = document.getElementById('pipeline-dot');
            const pipelineText = document.getElementById('pipeline-text');
            if (pipelineDot && pipelineText) {
                const pipelineOk = data.yolo === 'connected';
                const gradioStatus = data.gradio_status || '';

                if (pipelineOk) {
                    // Show more detailed status for Gradio
                    if (gradioStatus === 'healthy') {
                        pipelineDot.style.background = '#28a745';
                        pipelineText.textContent = 'Healthy';
                        pipelineText.style.color = '#28a745';
                    } else if (gradioStatus === 'warning' || gradioStatus === 'idle') {
                        pipelineDot.style.background = '#ffc107';
                        pipelineText.textContent = gradioStatus === 'idle' ? 'Idle' : 'Warning';
                        pipelineText.style.color = '#856404';
                    } else {
                        pipelineDot.style.background = '#28a745';
                        pipelineText.textContent = 'Connected';
                        pipelineText.style.color = '#28a745';
                    }
                } else {
                    // Not connected
                    if (gradioStatus === 'offline' || gradioStatus === 'stale') {
                        pipelineDot.style.background = '#dc3545';
                        pipelineText.textContent = gradioStatus === 'stale' ? 'Stale' : 'Offline';
                        pipelineText.style.color = '#dc3545';
                    } else {
                        pipelineDot.style.background = '#6c757d';
                        pipelineText.textContent = 'Not Available';
                        pipelineText.style.color = '#6c757d';
                    }
                }
            }
        })
        .catch(error => console.error('Error fetching health:', error));
}


// Separate function to fetch config - only called once on page load
function fetchConfig() {
    fetch('/config')
        .then(response => response.json())
        .then(data => {
            // Update counter service configuration inputs with current values
            // 4.0.7 — wrap every DOM-input setter in a null-safe helper. Some of
            // these inputs only exist on certain tabs; setting `.value` on a
            // null element threw "Cannot set properties of null" which then
            // aborted the rest of the config load.
            const _setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
            if (data.ejector) {
                _setVal('ejector-enabled-input', data.ejector.enabled ? 'true' : 'false');
                _setVal('ejector-offset-input',  data.ejector.offset || 0);
                _setVal('ejector-delay-input',   data.ejector.delay || 0);
                _setVal('ejector-duration-input',data.ejector.duration || 0.4);
                _setVal('ejector-poll-input',    data.ejector.poll_interval || 0.03);
            }
            if (data.capture) {
                _setVal('capture-mode-input', data.capture.mode || 'single');
            }
            // Image processing configuration
            if (data.image_processing) {
                _setVal('parent-object-list-input', (data.image_processing.parent_object_list || []).join(','));
                _setVal('remove-raw-image-input',  data.image_processing.remove_raw_image_when_dm_decoded ? 'true' : 'false');
            }
            // DataMatrix configuration
            if (data.datamatrix) {
                document.getElementById('dm-chars-sizes-input').value = (data.datamatrix.chars_sizes || [13,19,26]).join(',');
                document.getElementById('dm-confidence-input').value = data.datamatrix.confidence_threshold || 0.8;
                document.getElementById('dm-overlap-input').value = data.datamatrix.overlap_threshold || 0.2;
            }
            // Histogram configuration
            if (data.histogram) {
                document.getElementById('histogram-enabled-input').value = data.histogram.enabled ? 'true' : 'false';
                document.getElementById('histogram-save-image-input').value = data.histogram.save_image ? 'true' : 'false';
            }
            // Store annotation configuration
            if (data.store_annotation) {
                const saEl = document.getElementById('store-annotation-enabled-input');
                if (saEl) saEl.value = data.store_annotation.enabled ? 'true' : 'false';
                const pgEl = document.getElementById('postgres-info');
                if (pgEl) pgEl.textContent =
                    `PostgreSQL: ${data.store_annotation.postgres_host}:${data.store_annotation.postgres_port}/${data.store_annotation.postgres_db}`;
            }
            // Serial configuration
            if (data.serial) {
                document.getElementById('watcher-usb-input').value = data.serial.port || '/dev/ttyUSB0';
                // 4.0.430 — the server sends `baudrate` (this read `baud_rate` → always 57600)
                document.getElementById('baud-rate-input').value = String(data.serial.baudrate ?? data.serial.baud_rate ?? 57600);
                document.getElementById('serial-mode-input').value = data.serial.mode || 'legacy';
            }
            // 4.0.430 — the server sends redis.{host,port}; `infrastructure` (below) is never
            // in this response, so the Redis inputs always showed the HTML defaults.
            if (data.redis) {
                const rh = document.getElementById('redis-host-input'), rp = document.getElementById('redis-port-input');
                if (rh) rh.value = data.redis.host || 'redis';
                if (rp) rp.value = data.redis.port || 6379;
            }
            // Infrastructure configuration
            if (data.infrastructure) {
                document.getElementById('redis-host-input').value = data.infrastructure.redis_host || 'redis';
                document.getElementById('redis-port-input').value = data.infrastructure.redis_port || 6379;
                document.getElementById('yolo-url-input').value = data.infrastructure.yolo_url || 'http://yolo_inference:4442/v1/object-detection/yolov5s/detect/';
                document.getElementById('gradio-confidence-input').value = data.infrastructure.gradio_confidence || 0.25;
            }
        })
        .catch(error => console.error('Error fetching config:', error));
}

// Data file functions
async function loadDataFile() {
    try {
        const response = await fetch('/api/data-file');
        const data = await response.json();

        if (response.ok) {
            document.getElementById('data-file-path').textContent = data.file_path;
            document.getElementById('data-file-content').value = data.content;
        } else {
            document.getElementById('data-file-path').textContent = 'Error loading';
            document.getElementById('data-file-content').value = 'Error: ' + (data.detail || 'Unknown error');
        }
    } catch (error) {
        document.getElementById('data-file-path').textContent = 'Error';
        document.getElementById('data-file-content').value = 'Error: ' + error.message;
    }
}


function formatDataFile() {
    const textarea = document.getElementById('data-file-content');
    const responseEl = document.getElementById('data-file-response');

    try {
        const parsed = JSON.parse(textarea.value);
        textarea.value = JSON.stringify(parsed, null, 2);
        responseEl.textContent = 'JSON formatted successfully';
        responseEl.className = 'control-response success';
        setTimeout(() => {
            responseEl.textContent = '';
            responseEl.className = 'control-response';
        }, 2000);
    } catch (error) {
        responseEl.textContent = `Invalid JSON: ${error.message}`;
        responseEl.className = 'control-response error';
        setTimeout(() => {
            responseEl.textContent = '';
            responseEl.className = 'control-response';
        }, 3000);
    }
}

function updateCameraTable(cameras) {
    const tbody = document.getElementById('camera-table-body');
    const container = document.getElementById('legacy-camera-status-container');
    tbody.innerHTML = '';

    // v4.0.99 — generalized: was hard-coded cam_1..cam_4, now handles any cam_N.
    const prettyCamName = (k) => {
        const m = /^cam_(\d+)$/.exec(String(k));
        return m ? `Camera ${m[1]}` : k;
    };

    // Only show the table if there are cameras
    const hasCameras = Object.keys(cameras).length > 0;
    container.style.display = hasCameras ? 'block' : 'none';

    if (!hasCameras) {
        return;
    }

    // v4.0.99 — sort by numeric cam id so cam_10 comes after cam_9, not after cam_1.
    const camKeyOrder = Object.keys(cameras).sort((a, b) => {
        const na = parseInt((a.match(/\d+/) || [0])[0], 10);
        const nb = parseInt((b.match(/\d+/) || [0])[0], 10);
        return na - nb;
    });
    for (const key of camKeyOrder) {
        // 4.0.394 — the SSE emits a per-camera OBJECT {connected, active, name, type};
        // older sources emit a plain boolean. Reading the object as truthy made EVERY
        // camera show "OK" (an object is always truthy) even when disconnected. Read the
        // real `connected` flag from the object; fall back to the boolean shape.
        const v = cameras[key];
        const ok = (v && typeof v === 'object') ? !!v.connected : !!v;
        const row = document.createElement('tr');
        row.innerHTML = `
            <td style="padding: 6px 10px; color: var(--text-primary, #e2e8f0); border: 1px solid var(--border-color, #334155);">${prettyCamName(key)}</td>
            <td class="${ok ? 'camera-ok' : 'camera-fail'}" style="padding: 6px 10px; border: 1px solid var(--border-color, #334155); color: ${ok ? '#22c55e' : '#ef4444'}; font-weight: 600;">${ok ? 'OK' : 'DISCONNECTED'}</td>
        `;
        tbody.appendChild(row);
    }
}



// v4.0.140 — Encoder calibration (encoder_unit + encoder_units_per_unit).
// Fully decoupled from "meter": encoder_unit is any operator-chosen display
// label (Meter, Batch, Cubic Meter, mm, tile, …), encoder_units_per_unit
// is how many encoder pulses accumulate for ONE of those units. Drives the
// Shipment Quality Score normalisation AND every length display in the UI.
async function loadEncoderCalibration() {
    try {
        const r = await fetch('/api/encoder_calibration');
        if (!r.ok) return;
        const d = await r.json();
        const u = document.getElementById('encoder-unit-input');
        // v4.0.140 — input renamed to encoder-units-per-unit-input in
        // status.html. Old id kept as a fallback for a partial deploy
        // where an operator's browser cached the pre-v4.0.140 status.html.
        const m = document.getElementById('encoder-units-per-unit-input')
               || document.getElementById('encoder-units-per-meter-input');
        if (u && d.encoder_unit) u.value = d.encoder_unit;
        // Backend emits both new and legacy names; take whichever is present.
        const upu = (d.encoder_units_per_unit !== null && d.encoder_units_per_unit !== undefined)
            ? d.encoder_units_per_unit
            : d.encoder_units_per_meter;
        if (m && upu !== null && upu !== undefined) m.value = upu;
        // Update every "1 <unit>" label that references the current name
        // so the operator sees "how many encoder pulses per 1 Batch" the
        // moment they type in the label field.
        _refreshEncoderUnitLabels();
        // 4.0.190 — also seed window._lengthCache so consumers that render
        // BEFORE the first /api/status SSE tick (rule editor's shipment
        // Length input, quality strip axis, formatLength) get the operator's
        // real unit + upu instead of falling back to "units" / 0. Symptom
        // before this: operator sets unit=Meters, upu=1000; opens Process
        // tab; shipment-Length input still says "10000 units" because
        // renderProcedures ran before SSE seeded the cache.
        if (d.encoder_unit) window._lengthCache.unit = d.encoder_unit;
        if (upu !== null && upu !== undefined) {
            const _v = Number(upu);
            window._lengthCache.upu = Number.isFinite(_v) && _v > 0 ? _v : 0;
        }
        // Re-render the procedure editor if it's mounted so the operator
        // sees the unit label swap from "units" → "Meters" as soon as the
        // fetch resolves. No-op if the Process tab hasn't been visited yet.
        if (typeof renderProcedures === 'function') {
            try { renderProcedures(); } catch (_) {}
        }
    } catch (e) {}
}

// v4.0.140 — helper to update every UI element that echoes the current
// unit name (e.g. the "pulses per 1 <unit>" input label, the placeholder,
// the save-button confirmation text). Called after load and on every
// keystroke in the label input.
function _refreshEncoderUnitLabels() {
    const unit = (document.getElementById('encoder-unit-input')?.value || '').trim() || 'unit';
    document.querySelectorAll('[data-encoder-unit-echo]').forEach(el => {
        el.textContent = unit;
    });
}
window._refreshEncoderUnitLabels = _refreshEncoderUnitLabels;

async function saveEncoderCalibration() {
    const unit = (document.getElementById('encoder-unit-input')?.value || '').trim() || 'encoder_unit';
    const upuRaw = (document.getElementById('encoder-units-per-unit-input')?.value
                 || document.getElementById('encoder-units-per-meter-input')?.value
                 || '').trim();
    const resp = document.getElementById('encoder-unit-response');
    const body = { encoder_unit: unit };
    if (upuRaw) {
        const upu = parseFloat(upuRaw);
        if (Number.isFinite(upu) && upu >= 0) body.encoder_units_per_unit = upu;
    }
    try {
        const r = await fetch('/api/encoder_calibration', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const d = await r.json();
        if (r.ok) {
            const upuSaved = d.encoder_units_per_unit ?? d.encoder_units_per_meter;
            if (resp) {
                resp.textContent = `Saved. unit=${d.encoder_unit}` + (upuSaved ? `, ${upuSaved} pulses per 1 ${d.encoder_unit}` : '');
                resp.className = 'control-response success';
            }
            _refreshEncoderUnitLabels();
        } else {
            if (resp) { resp.textContent = `Error: ${d.detail || 'failed'}`; resp.className = 'control-response error'; }
        }
    } catch (e) {
        if (resp) { resp.textContent = `Error: ${e.message}`; resp.className = 'control-response error'; }
    }
}
window.saveEncoderCalibration = saveEncoderCalibration;
window.loadEncoderCalibration = loadEncoderCalibration;
document.addEventListener('DOMContentLoaded', () => setTimeout(loadEncoderCalibration, 1100));


// v4.0.154 — Auto-cutoff configuration with metric selector.
// Backend endpoints: GET/POST /api/auto_cutoff_config
// Fields: auto_cutoff_metric ("encoder"|"time_sec"|"length"),
//         auto_cutoff_threshold (float, -1 disables),
//         auto_shipment_id_prefix (string, default "MR"),
//         auto_cutoff_cooldown_sec (float, default 5).




// 4.0.179 — cache the auto_cutoff_config globally so the procedure card
// (in audio.js) can render the prefix / cooldown fields with real values
// when Action = "Close shipment" is picked, without each card doing its
// own fetch. (4.0.430 — the legacy auto-cutoff form handlers, whose inputs were
// removed long ago, are gone; this is the one auto_cutoff_config read.)
async function _cacheAutoCutoffConfig() {
    try {
        const r = await fetch('/api/auto_cutoff_config');
        if (!r.ok) return;
        const d = await r.json();
        window._acfCache = {
            auto_shipment_id_prefix: d.auto_shipment_id_prefix || 'T',
            auto_cutoff_cooldown_sec: d.auto_cutoff_cooldown_sec != null ? d.auto_cutoff_cooldown_sec : 5,
        };
        if (typeof renderProcedures === 'function') {
            try { renderProcedures(); } catch (_) {}
        }
    } catch (e) { /* non-fatal */ }
}
window._cacheAutoCutoffConfig = _cacheAutoCutoffConfig;
document.addEventListener('DOMContentLoaded', () => setTimeout(_cacheAutoCutoffConfig, 1400));


// 4.0.159 — Parent Object Color Check global toggle. Backing endpoint:
// GET/POST /api/color_config { parent_color_check_enabled: bool }. When the
// flag flips, we also broadcast a 'mve:color-check-toggled' event so the
// chart tab can hide/show its heatmap + baseline/phase pickers immediately
// without a page reload.
async function loadColorConfig() {
    try {
        const r = await fetch('/api/color_config');
        if (!r.ok) return;
        const d = await r.json();
        const el = document.getElementById('color-check-enabled-input');
        if (el) el.checked = !!d.parent_color_check_enabled;
        window._mveColorCheckEnabled = !!d.parent_color_check_enabled;
        document.dispatchEvent(new CustomEvent('mve:color-check-toggled', {
            detail: { enabled: !!d.parent_color_check_enabled },
        }));
    } catch (e) {}
}

async function saveColorConfig() {
    const enabled = !!document.getElementById('color-check-enabled-input')?.checked;
    const resp = document.getElementById('color-config-response');
    try {
        const r = await fetch('/api/color_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ parent_color_check_enabled: enabled }),
        });
        const d = await r.json();
        if (r.ok) {
            window._mveColorCheckEnabled = !!d.parent_color_check_enabled;
            document.dispatchEvent(new CustomEvent('mve:color-check-toggled', {
                detail: { enabled: !!d.parent_color_check_enabled },
            }));
            if (resp) {
                resp.textContent = d.parent_color_check_enabled
                    ? 'Saved. Colour check enabled — cells appear in the Charts tab as data arrives.'
                    : 'Saved. Colour check disabled — heatmap and baseline/phase pickers hidden.';
                resp.className = 'control-response success';
            }
        } else if (resp) {
            resp.textContent = `Error: ${d.detail || 'failed'}`;
            resp.className = 'control-response error';
        }
    } catch (e) {
        if (resp) { resp.textContent = `Error: ${e.message}`; resp.className = 'control-response error'; }
    }
}
window.saveColorConfig = saveColorConfig;
window.loadColorConfig = loadColorConfig;
document.addEventListener('DOMContentLoaded', () => setTimeout(loadColorConfig, 1200));


// 3.21.22 — AI Trainer config (Advanced tab). Same pattern as Encoder
// Calibration: load on page open, save on button click. The api_key
// field is write-only — the server never returns it; a saved key is
// only signalled via has_api_key.
async function loadAiTrainerConfig() {
    try {
        const r = await fetch('/api/ai_trainer/config');
        if (!r.ok) return;
        const d = await r.json();
        const u = document.getElementById('ai-trainer-url-input');
        const t = document.getElementById('ai-trainer-task-id-input');
        const k = document.getElementById('ai-trainer-api-key-input');
        const e = document.getElementById('ai-trainer-email-input');      // 3.24.8
        const p = document.getElementById('ai-trainer-password-input');   // 3.24.8
        // 3.26.0 — show base_url (canonical); fall back to legacy `url`.
        if (u && (d.base_url || d.url)) u.value = d.base_url || d.url;
        if (t && d.task_id) t.value = d.task_id;
        if (e && d.email) e.value = d.email;
        if (k) k.placeholder = d.has_api_key
            ? '(a key is saved; leave blank to keep it)'
            : 'leave blank to use email + password auth below';
        if (p) p.placeholder = d.has_password
            ? '(a password is saved; leave blank to keep it)'
            : 'leave blank to keep existing';
    } catch (e) {}
}

async function saveAiTrainerConfig() {
    const u = (document.getElementById('ai-trainer-url-input')?.value || '').trim();
    const t = (document.getElementById('ai-trainer-task-id-input')?.value || '').trim();
    const k = document.getElementById('ai-trainer-api-key-input')?.value || '';
    const e = (document.getElementById('ai-trainer-email-input')?.value || '').trim();   // 3.24.8
    const p = document.getElementById('ai-trainer-password-input')?.value || '';          // 3.24.8
    const resp = document.getElementById('ai-trainer-response');
    // 3.26.0 — send base_url; backend keeps url as derived alias for legacy callers.
    const body = { base_url: u, task_id: t, email: e };
    // Only send api_key/password when the operator actually typed something.
    // Blank means "keep existing" because the GET hides the saved value.
    if (k.length > 0) body.api_key = k;
    if (p.length > 0) body.password = p;
    try {
        const r = await fetch('/api/ai_trainer/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const d = await r.json();
        if (r.ok && d.success) {
            if (resp) {
                resp.textContent = `✓ Saved. task_id=${d.task_id || '(none)'}` + (d.has_api_key ? ' · API key on file' : '')
                    // 4.0.445 — credentials are bound to the trainer address
                    + (d.credentials_cleared && !d.has_password && !d.has_api_key
                        ? ' · new trainer address: enter its password (or API key) again' : '');
                resp.className = 'control-response success';
            }
            const k2 = document.getElementById('ai-trainer-api-key-input');
            if (k2) k2.value = '';
            loadAiTrainerConfig();
        } else {
            if (resp) {
                resp.textContent = `Error: ${d.error || 'failed'}`;
                resp.className = 'control-response error';
            }
        }
    } catch (e) {
        if (resp) {
            resp.textContent = `Error: ${e.message}`;
            resp.className = 'control-response error';
        }
    }
}
window.saveAiTrainerConfig = saveAiTrainerConfig;
window.loadAiTrainerConfig = loadAiTrainerConfig;
document.addEventListener('DOMContentLoaded', () => setTimeout(loadAiTrainerConfig, 1200));

// 4.0.298 — grey the Knowledge tab on sites WITHOUT the knowledge service, so it's
// visibly unavailable (and the KB churn is already gated off in knowledge.html).
async function _greyKnowledgeTabIfDown() {
    try {
        const h = await fetch('/api/knowledge/status').then(r => r.json());
        if (h && h.available) return;
        const btn = Array.from(document.querySelectorAll('.tab-button'))
            .find(b => /knowledge/i.test(b.getAttribute('onclick') || ''));
        if (btn) { btn.style.opacity = '0.45'; btn.title = 'Knowledge service is not installed on this site'; }
    } catch (e) { /* leave the tab as-is */ }
}
document.addEventListener('DOMContentLoaded', () => setTimeout(_greyKnowledgeTabIfDown, 1500));


// =====================================================================
// 3.25.0 — Dashboard inline pickers for capture state + inference pipeline
// =====================================================================

// 3.25.0 — apply explicit option styling (dark bg, white text) so the dropdown
// list is readable. Browser default option styling tends to be light-mode.
const _PICKER_OPT_STYLE = 'background:#0f172a; color:#fff;';

function _renderPickerOptions(sel, names, cur) {
    if (!names.length) {
        sel.innerHTML = `<option value="" style="${_PICKER_OPT_STYLE}">(none defined)</option>`;
        return;
    }
    sel.innerHTML = names.map(n =>
        `<option value="${_mveEsc(n)}" ${n === cur ? 'selected' : ''} style="${_PICKER_OPT_STYLE}">${_mveEsc(n)}</option>`
    ).join('');
}

async function loadDashboardStatePicker() {
    try {
        const r = await fetch('/api/states');
        if (!r.ok) return;
        const d = await r.json();
        const states = d.states || d.items || {};
        // current_state can be an object {name:..} or a plain string
        const curObj = d.current_state;
        const cur = (curObj && (curObj.name || curObj)) || d.current || d.active || '';
        const sel = document.getElementById('dashboard-state-picker');
        if (!sel) return;
        // states can be either array of {name} or object keyed by name
        const names = Array.isArray(states)
            ? states.map(s => s.name || s)
            : Object.keys(states);
        _renderPickerOptions(sel, names, cur);
    } catch (e) { /* not fatal */ }
}

async function loadDashboardPipelinePicker() {
    try {
        const [pr, cr] = await Promise.all([
            fetch('/api/pipelines'),
            fetch('/api/pipelines/current'),
        ]);
        const ps = pr.ok ? await pr.json() : {};
        const cd = cr.ok ? await cr.json() : null;
        const cur = (cd && ((cd.pipeline && cd.pipeline.name) || cd.name)) || '';
        const sel = document.getElementById('dashboard-pipeline-picker');
        if (!sel) return;
        // /api/pipelines returns `pipelines` as an OBJECT keyed by name
        // (not an array). Handle both shapes defensively.
        const pip = ps.pipelines || ps;
        let names = [];
        if (Array.isArray(pip)) {
            names = pip.map(p => p.name || p);
        } else if (pip && typeof pip === 'object') {
            names = Object.keys(pip);
        }
        _renderPickerOptions(sel, names, cur);
    } catch (e) { /* not fatal */ }
}

function _flashPicker(sel, ok) {
    if (!sel) return;
    const orig = sel.style.boxShadow;
    sel.style.transition = 'box-shadow 0.25s';
    sel.style.boxShadow = ok ? '0 0 0 2px rgba(34,197,94,0.7)' : '0 0 0 2px rgba(239,68,68,0.7)';
    setTimeout(() => { sel.style.boxShadow = orig; }, 1100);
}

async function dashboardActivateState(name) {
    if (!name) return;
    const sel = document.getElementById('dashboard-state-picker');
    if (sel) sel.disabled = true;
    let ok = false;
    try {
        const r = await fetch('/api/states/' + encodeURIComponent(name) + '/activate', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        ok = r.ok && (d.success !== false);
        if (!ok) alert('Failed to activate state: ' + (d.error || d.message || r.status));
    } catch (e) {
        alert('Activate state failed: ' + e.message);
    } finally {
        if (sel) sel.disabled = false;
        _flashPicker(sel, ok);
        loadDashboardStatePicker();
    }
}

// 4.0.295 — full-screen loading overlay shown while a pipeline is switching + its weight
// loads onto YOLO (can take a few seconds). Self-contained (injects its own keyframe).
function _showPipelineSwitchLoader(msg) {
    let el = document.getElementById('pipeline-switch-loader');
    if (!el) {
        if (!document.getElementById('pipeline-switch-loader-kf')) {
            const st = document.createElement('style'); st.id = 'pipeline-switch-loader-kf';
            st.textContent = '@keyframes mve-pl-spin{to{transform:rotate(360deg)}}';
            document.head.appendChild(st);
        }
        el = document.createElement('div');
        el.id = 'pipeline-switch-loader';
        el.style.cssText = 'position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;background:rgba(15,23,42,0.55);backdrop-filter:blur(2px);';
        el.innerHTML = '<div style="display:flex;flex-direction:column;align-items:center;gap:14px;padding:22px 30px;background:rgba(15,23,42,0.94);border:1px solid rgba(51,65,85,0.85);border-radius:10px;color:#e2e8f0;font-size:14px;font-weight:500;text-align:center;">'
            + '<span style="width:34px;height:34px;border:3px solid #475569;border-top-color:#3b82f6;border-radius:50%;display:inline-block;animation:mve-pl-spin 0.8s linear infinite;"></span>'
            + '<span id="pipeline-switch-loader-msg"></span></div>';
        document.body.appendChild(el);
    }
    const m = document.getElementById('pipeline-switch-loader-msg');
    if (m) m.textContent = msg || 'Switching pipeline…';
    el.style.display = 'flex';
}
function _hidePipelineSwitchLoader() {
    const el = document.getElementById('pipeline-switch-loader');
    if (el) el.style.display = 'none';
}
window._showPipelineSwitchLoader = _showPipelineSwitchLoader;
window._hidePipelineSwitchLoader = _hidePipelineSwitchLoader;

async function dashboardActivatePipeline(name) {
    if (!name) return;
    const sel = document.getElementById('dashboard-pipeline-picker');
    if (sel) sel.disabled = true;
    _showPipelineSwitchLoader('Switching to “' + name + '” & loading its weight onto YOLO…');
    let ok = false;
    try {
        const r = await fetch('/api/pipelines/activate/' + encodeURIComponent(name), { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        ok = r.ok && (d.success !== false);
        if (!ok) alert('Failed to activate pipeline: ' + (d.error || d.message || r.status));
    } catch (e) {
        alert('Activate pipeline failed: ' + e.message);
    } finally {
        _hidePipelineSwitchLoader();
        if (sel) sel.disabled = false;
        _flashPicker(sel, ok);
        loadDashboardPipelinePicker();
    }
}

window.dashboardActivateState    = dashboardActivateState;
window.dashboardActivatePipeline = dashboardActivatePipeline;
window.loadDashboardStatePicker    = loadDashboardStatePicker;
window.loadDashboardPipelinePicker = loadDashboardPipelinePicker;


// 3.25.3 — AI auto-pick capture state for the operator.
let _aiRecommendedState = null;

// 4.0.313 — GENERAL AI helper. ONE place that calls the active model (resolved server-side by
// /api/ai_query), and normalizes the result + errors — including "AI not configured" and an
// unreachable endpoint (e.g. khoy's blocked gateway). Any feature builds a prompt and calls this
// instead of duplicating fetch + error handling; feature buttons become thin wrappers.
//   const res = await mveAi('your question');  // → { ok:true, text:'…' }  |  { ok:false, error:'…' }
window.mveAi = async function mveAi(prompt, opts) {
    opts = opts || {};
    try {
        const r = await fetch('/api/ai_query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(Object.assign({ query: String(prompt || '') }, opts.extra || {})),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok || d.error) {
            const msg = d.error || ('HTTP ' + r.status);
            if (opts.throwOnError) throw new Error(msg);
            return { ok: false, error: msg };
        }
        return { ok: true, text: d.response || '', raw: d };
    } catch (e) {
        if (opts.throwOnError) throw e;
        return { ok: false, error: (e && e.message) || 'network error' };
    }
};

// 4.0.313 — thin wrapper: ask the AI which inference pipeline to use. Mirrors the Capture "?"
// (askAiRecommendState) but routes through the general mveAi() helper instead of its own endpoint.
async function askAiRecommendPipeline() {
    const panel = document.getElementById('pipeline-ai-panel');
    const content = document.getElementById('pipeline-ai-content');
    const btn = document.getElementById('dashboard-pipeline-ai-btn');
    if (!panel || !content) return;
    panel.style.display = 'block';
    content.innerHTML = '🤔 asking the AI…';
    if (btn) { btn.disabled = true; btn.style.opacity = '0.6'; }
    const sel = document.getElementById('dashboard-pipeline-picker');
    const opts = sel ? Array.from(sel.options).map(o => o.value).filter(Boolean) : [];
    const current = sel ? sel.value : '';
    const prompt =
        'Recommend the best INFERENCE PIPELINE for the current production line and product. '
        + 'Available pipelines: ' + (opts.length ? opts.join(', ') : '(none listed)') + '. '
        + 'Currently active: ' + (current || 'none') + '. '
        + 'Use the line activity, detected defect classes and camera state you can see. '
        + 'Answer in 1-2 short sentences — which pipeline and why. Reply in ' + (window.currentLang || 'en') + '.';
    try {
        const res = await window.mveAi(prompt);
        content.innerHTML = res.ok
            ? String(res.text || '').replace(/[<>&]/g, c => ({'<':'&lt;','>':'&gt;','&':'&amp;'}[c]))
            : ('<span style="color:#fca5a5;">✗ ' + String(res.error || 'AI unavailable').replace(/[<>&]/g,'') + '</span>');
    } finally {
        if (btn) { btn.disabled = false; btn.style.opacity = '1'; }
    }
}
window.askAiRecommendPipeline = askAiRecommendPipeline;

async function askAiRecommendState() {
    const panel    = document.getElementById('state-ai-panel');
    const content  = document.getElementById('state-ai-content');
    const actions  = document.getElementById('state-ai-actions');
    const btn      = document.getElementById('dashboard-state-ai-btn');
    if (!panel || !content) return;
    panel.style.display = 'block';
    actions.style.display = 'none';
    content.innerHTML = '🤔 asking the AI…';
    if (btn) { btn.disabled = true; btn.style.opacity = '0.6'; }

    // Cheap UX nicety — let operator add a 1-liner product description without a separate input.
    const productContext = (window._lastStateAiContext || '').trim();

    try {
        const r = await fetch('/api/states/ai_recommend', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                product_context: productContext,
                language: window.currentLang || 'en',
            }),
        });
        const d = await r.json();
        if (!r.ok) {
            content.innerHTML = '<span style="color:#fca5a5;">✗ ' +
                _mveEsc(d.upstream_error ? d.upstream_error.slice(0, 200) : (d.error || ('HTTP ' + r.status))) +
                '</span>';
            return;
        }
        _aiRecommendedState = d.recommended_state;
        const conf = (d.confidence || 'medium').toUpperCase();
        const altsHtml = (d.alternatives || []).length
            ? '<div style="font-size:10px; color:#94a3b8; margin-top:3px;">Alternatives: '
              + d.alternatives.map(a => `<b>${_mveEsc(a.name)}</b> — ${_mveEsc((a.reason || '').slice(0, 70))}`).join(' · ')
              + '</div>'
            : '';
        content.innerHTML =
            `<div><b style="color:#a7f3d0;">${_mveEsc(d.recommended_state)}</b> ` +
            `<span style="opacity:0.7; font-size:10px;">[${conf}]</span> ` +
            `<span style="opacity:0.6; font-size:10px;">via ${_mveEsc(d.model || 'AI')}</span></div>` +
            `<div style="margin-top:2px;">${_mveEsc(d.reason || '')}</div>` +
            altsHtml;
        actions.style.display = (d.recommended_state && d.recommended_state !== d.current_state) ? 'flex' : 'none';
    } catch (e) {
        content.innerHTML = '<span style="color:#fca5a5;">Network error: ' + e.message + '</span>';
    } finally {
        if (btn) { btn.disabled = false; btn.style.opacity = '1'; }
    }
}
window.askAiRecommendState = askAiRecommendState;

async function applyAiRecommendedState() {
    if (!_aiRecommendedState) return;
    await dashboardActivateState(_aiRecommendedState);
    const panel = document.getElementById('state-ai-panel');
    if (panel) panel.style.display = 'none';
}
window.applyAiRecommendedState = applyAiRecommendedState;
document.addEventListener('DOMContentLoaded', () => {
    setTimeout(loadDashboardStatePicker,    1500);
    setTimeout(loadDashboardPipelinePicker, 1700);
    // Refresh every 30s so changes from other operators show up too.
    _mvePoll(loadDashboardStatePicker,    30000, true);   // 4.0.430 — see _mvePoll
    _mvePoll(loadDashboardPipelinePicker, 30000, true);
});


// 3.24.8 — try a fresh login against the trainer with the saved email+password
async function testAiTrainerLogin() {
    const resp = document.getElementById('ai-trainer-response');
    if (resp) {
        resp.textContent = '🔑 testing login…';
        resp.className = 'control-response';
    }
    try {
        const r = await fetch('/api/ai_trainer/login_test', { method: 'POST' });
        const d = await r.json();
        if (r.ok && d.success) {
            if (resp) {
                resp.textContent = `✓ Login OK · access token good for ${d.access_lifetime_hours}h, refresh for ${d.refresh_lifetime_hours}h`;
                resp.className = 'control-response success';
            }
            loadAiTrainerConfig();
        } else {
            if (resp) {
                resp.textContent = `Login failed: ${d.error || 'unknown'}`;
                resp.className = 'control-response error';
            }
        }
    } catch (e) {
        if (resp) {
            resp.textContent = `Network error: ${e.message}`;
            resp.className = 'control-response error';
        }
    }
}
window.testAiTrainerLogin = testAiTrainerLogin;


// =====================================================================
// 3.24.0 — Notifications (Telegram) + scheduler editor
// =====================================================================

let _notifConfigCache = { channels: {}, schedules: [] };

function _notifResp(text, ok) {
    const el = document.getElementById('notif-response');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'control-response' + (ok === false ? ' error' : (ok === true ? ' success' : ''));
}

async function loadNotifConfig() {
    try {
        const r = await fetch('/api/notifications/config');
        const d = await r.json();
        _notifConfigCache = d;
        const tel = (d.channels && d.channels.telegram) || {};
        const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v || ''; };
        const setCb = (id, v) => { const el = document.getElementById(id); if (el) el.checked = !!v; };
        // Tokens are masked — leave the password field empty so the operator
        // knows they're typing a NEW value, not viewing the existing one.
        set('notif-telegram-token',   '');
        set('notif-telegram-chat',    tel.default_chat_id);
        set('notif-telegram-baseurl', tel.base_url);                    // 3.24.4
        setCb('notif-telegram-enabled', tel.enabled);
        // v4.0.122 — infer platform from the saved base_url so the picker
        // reflects the current config on load.
        try {
            const _burl = (tel.base_url || '').toLowerCase();
            const _isBale = _burl.indexOf('bale.ai') !== -1 || _burl.indexOf('bale.') !== -1;
            const rT = document.getElementById('notif-platform-telegram');
            const rB = document.getElementById('notif-platform-bale');
            if (rT && rB) {
                if (_isBale) { rB.checked = true; } else { rT.checked = true; }
                if (typeof onNotifPlatformChange === 'function') onNotifPlatformChange();
            }
        } catch (_e) { /* platform picker hydration is best-effort */ }
        _renderNotifSchedules(d.schedules || []);
    } catch (e) {
        _notifResp('Load failed: ' + e.message, false);
    }
}

async function saveNotifChannel(channel) {
    // 3.24.4 — only telegram exists; channel arg kept for back-compat.
    channel = 'telegram';
    const tokenEl   = document.getElementById('notif-telegram-token');
    const chatEl    = document.getElementById('notif-telegram-chat');
    const baseUrlEl = document.getElementById('notif-telegram-baseurl');
    const enEl      = document.getElementById('notif-telegram-enabled');
    const payload = {
        channel: channel,
        default_chat_id: chatEl ? chatEl.value : '',
        base_url: baseUrlEl ? baseUrlEl.value : '',
        enabled: enEl ? !!enEl.checked : false,
    };
    // Only send a bot_token if the operator actually typed one — otherwise
    // we'd overwrite the stored token with empty.
    if (tokenEl && tokenEl.value) payload.bot_token = tokenEl.value;
    try {
        const r = await fetch('/api/notifications/config', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        const d = await r.json();
        if (r.ok) {
            // 4.0.445 — the bot token is bound to the bot host (base URL)
            _notifResp(d.token_cleared ? 'Saved. New bot host: paste the bot token again.' : 'Saved.', !d.token_cleared);
            if (tokenEl) tokenEl.value = '';
            loadNotifConfig();
        } else {
            _notifResp('Save failed: ' + (d.error || 'unknown'), false);
        }
    } catch (e) {
        _notifResp('Save failed: ' + e.message, false);
    }
}

async function testNotifChannel(channel) {
    // 3.24.4 — only telegram. Arg kept for back-compat.
    const chatEl = document.getElementById('notif-telegram-chat');
    const chat_id = chatEl ? chatEl.value : '';
    try {
        const r = await fetch('/api/notifications/test_send', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ channel: 'telegram', chat_id: chat_id }),
        });
        const d = await r.json();
        if (r.ok && d.success) {
            _notifResp('Test sent ✓', true);
        } else {
            _notifResp('Test failed: ' + (d.info?.error || d.error || 'unknown'), false);
        }
    } catch (e) {
        _notifResp('Test failed: ' + e.message, false);
    }
}

function _renderNotifSchedules(schedules) {
    const wrap = document.getElementById('notif-schedules');
    if (!wrap) return;
    wrap.innerHTML = '';
    if (!schedules.length) {
        wrap.innerHTML = '<div style="color:var(--text-secondary); font-style:italic; font-size:12px;">No schedules yet. Click "+ Add schedule" to wire a shift.</div>';
        return;
    }
    schedules.forEach((s, idx) => {
        const row = document.createElement('div');
        row.style.cssText = 'display:flex; flex-wrap:wrap; gap:6px; align-items:center; padding:6px; background:rgba(15,23,42,0.4); border:1px solid rgba(51,65,85,0.5); border-radius:4px;';
        const chatIds = (s.chat_ids || []).join(',');
        const triggerType = (s.trigger_type || 'cron').toLowerCase();
        const lastBits = s.last_run ? ` · last: ${s.last_run} (${s.last_status || '?'})` : '';
        const ship = (s.shipment_filter || '').replace(/"/g, '&quot;');
        row.innerHTML = `
            <input type="text" data-k="name" value="${(s.name || '').replace(/"/g,'&quot;')}" placeholder="name" style="flex:1 1 140px; min-width:120px; padding:3px 6px; background:rgba(30,41,59,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.6); border-radius:3px; font-size:12px;">
            <select data-k="trigger_type" onchange="this.closest('div').dataset.tt=this.value" style="flex:0 0 160px; padding:3px 6px; background:rgba(30,41,59,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.6); border-radius:3px; font-size:12px;" title="cron = clock-based · shipment_change = fire when shipment closes">
                <option value="cron"            ${triggerType === 'cron' ? 'selected' : ''}>⏰ cron (clock)</option>
                <option value="shipment_change" ${triggerType === 'shipment_change' ? 'selected' : ''}>📦 on shipment change</option>
            </select>
            <input type="text" data-k="cron" value="${(s.cron || '').replace(/"/g,'&quot;')}" placeholder="cron 0 8 * * *  (only used when trigger=cron)" style="flex:1 1 180px; min-width:140px; padding:3px 6px; background:rgba(30,41,59,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.6); border-radius:3px; font-size:12px; font-family:monospace;">
            <input type="text" data-k="chat_ids" value="${chatIds}" placeholder="chat ids (csv, blank=defaults)" style="flex:2 1 180px; min-width:140px; padding:3px 6px; background:rgba(30,41,59,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.6); border-radius:3px; font-size:12px;">
            <input type="text" data-k="shipment_filter" value="${ship}" placeholder="shipment filter (blank/* = all, e.g. shoga-*)" style="flex:1 1 160px; min-width:140px; padding:3px 6px; background:rgba(30,41,59,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.6); border-radius:3px; font-size:12px;">
            <label style="display:flex; align-items:center; gap:4px; font-size:11px; white-space:nowrap;"><input type="checkbox" data-k="include_why" ${s.include_why ? 'checked' : ''} style="cursor:pointer;"> Why?</label>
            <label style="display:flex; align-items:center; gap:4px; font-size:11px; white-space:nowrap;"><input type="checkbox" data-k="enabled" ${s.enabled !== false ? 'checked' : ''} style="cursor:pointer;"> enabled</label>
            <button onclick="this.parentElement.remove()" style="background:rgba(239,68,68,0.6); color:white; border:none; padding:3px 8px; cursor:pointer; font-size:11px; border-radius:3px;" title="Remove">✕</button>
            <div style="flex-basis:100%; font-size:10px; color:var(--text-secondary); opacity:0.7;">${lastBits}</div>
        `;
        wrap.appendChild(row);
    });
}

function addNotifSchedule() {
    const wrap = document.getElementById('notif-schedules');
    if (!wrap) return;
    const current = _collectNotifSchedules();
    current.push({
        name: 'New shift', trigger_type: 'cron', cron: '0 8 * * *',
        channels: ['telegram'], chat_ids: [],
        include_why: true, shipment_filter: '', enabled: true,
    });
    _renderNotifSchedules(current);
}

// 3.24.4 — schedules don't pick channels anymore (only telegram exists), so
// the schedule editor row no longer has a "channels" input. Strip it from the
// renderer to free up the column.

function _collectNotifSchedules() {
    const wrap = document.getElementById('notif-schedules');
    if (!wrap) return [];
    const rows = wrap.querySelectorAll('[data-k]');
    const groups = wrap.querySelectorAll(':scope > div');
    const out = [];
    groups.forEach(row => {
        const get = k => {
            const el = row.querySelector('[data-k="' + k + '"]');
            return el ? (el.type === 'checkbox' ? el.checked : el.value) : null;
        };
        if (!get('name') && !get('cron') && !get('shipment_filter')) return;  // skip empty placeholder
        out.push({
            name: String(get('name') || '').trim(),
            trigger_type: String(get('trigger_type') || 'cron').trim(),  // 3.24.6
            cron: String(get('cron') || '').trim(),
            channels: ['telegram'],
            chat_ids: String(get('chat_ids') || '').split(',').map(s => s.trim()).filter(Boolean),
            shipment_filter: String(get('shipment_filter') || '').trim(),
            include_why: !!get('include_why'),
            enabled: !!get('enabled'),
        });
    });
    return out;
}

async function saveNotifSchedules() {
    const schedules = _collectNotifSchedules();
    try {
        const r = await fetch('/api/notifications/config', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ schedules: schedules }),
        });
        const d = await r.json();
        if (r.ok) { _notifResp('Schedules saved (' + schedules.length + ').', true); loadNotifConfig(); }
        else { _notifResp('Save failed: ' + (d.error || 'unknown'), false); }
    } catch (e) {
        _notifResp('Save failed: ' + e.message, false);
    }
}

async function sendShiftReportNow() {
    const schedules = _collectNotifSchedules();
    if (!schedules.length) {
        _notifResp('Add a schedule first.', false);
        return;
    }
    try {
        const r = await fetch('/api/notifications/send_now', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ schedule: schedules[0] }),
        });
        const d = await r.json();
        if (r.ok && d.success) _notifResp('Sent ✓ (' + (d.info?.sends?.length || 0) + ' delivery attempts).', true);
        else _notifResp('Send failed: ' + (d.info?.error || JSON.stringify(d.info || d) || 'unknown'), false);
        loadNotifLog();
    } catch (e) {
        _notifResp('Send failed: ' + e.message, false);
    }
}

async function loadNotifLog() {
    const el = document.getElementById('notif-log');
    if (!el) return;
    el.textContent = 'Loading…';
    try {
        const r = await fetch('/api/notifications/log?limit=30');
        const d = await r.json();
        const items = d.items || [];
        if (!items.length) { el.innerHTML = '<i>No sends yet.</i>'; return; }
        const fmtTime = t => { try { return new Date(t).toLocaleString(); } catch { return t; } };
        el.innerHTML = '<table style="width:100%; border-collapse:collapse; font-size:11px;"><tr style="color:#94a3b8;"><th style="text-align:left; padding:3px;">When</th><th>Channel</th><th>Chat</th><th>Kind</th><th>Status</th><th style="text-align:left;">Caption</th></tr>' +
            items.map(it => {
                const colour = it.status === 'ok' ? '#86efac' : '#fca5a5';
                return '<tr style="border-top:1px solid rgba(51,65,85,0.4);">' +
                    // 4.0.455 — every field escaped (the error text comes from the bot host)
                    '<td style="padding:3px;">' + _mveEsc(fmtTime(it.time)) + '</td>' +
                    '<td style="text-align:center;">' + _mveEsc(it.channel || '') + '</td>' +
                    '<td style="text-align:center;">' + _mveEsc(it.chat_id || '') + '</td>' +
                    '<td style="text-align:center;">' + _mveEsc(it.kind || '') + '</td>' +
                    '<td style="text-align:center; color:' + colour + ';">' + _mveEsc(it.status) + (it.error ? ' (' + _mveEsc(it.error) + ')' : '') + '</td>' +
                    '<td style="padding:3px; opacity:0.8;">' + _mveEsc(it.caption || '') + '</td>' +
                    '</tr>';
            }).join('') + '</table>';
    } catch (e) {
        el.textContent = 'Load failed: ' + e.message;
    }
}

window.saveNotifChannel    = saveNotifChannel;
window.testNotifChannel    = testNotifChannel;

// v4.0.122 — Notifications: platform picker + inline setup-steps modal.
// Telegram and Bale share the same bot-API wire format; only base_url
// differs, so the picker just auto-fills that field. The `i` icon opens
// a per-platform step-by-step guide.
function onNotifPlatformChange() {
    try {
        const bale = document.getElementById('notif-platform-bale');
        const isBale = !!(bale && bale.checked);
        const burlEl = document.getElementById('notif-telegram-baseurl');
        const hint   = document.getElementById('notif-platform-hint');
        const burlHint = document.getElementById('notif-baseurl-hint');
        if (isBale) {
            if (burlEl && !burlEl.value.toLowerCase().includes('bale')) {
                burlEl.value = 'https://tapi.bale.ai/bot{token}/';
            }
            if (burlHint) burlHint.textContent = '(auto-filled for Bale — leave as-is)';
            if (hint) hint.textContent = 'Bale selected — click the i for the 5-step guide.';
        } else {
            // Telegram: clear the URL back to blank (uses api.telegram.org by default).
            if (burlEl && burlEl.value.toLowerCase().includes('bale')) {
                burlEl.value = '';
            }
            if (burlHint) burlHint.textContent = '(auto — leave blank for Telegram)';
            if (hint) hint.textContent = 'Telegram selected — click the i for the 5-step guide.';
        }
    } catch (_e) { /* picker is best-effort */ }
}
window.onNotifPlatformChange = onNotifPlatformChange;

const _NOTIF_SETUP_TELEGRAM = `
<div style="margin-bottom:12px; padding:10px 14px; background:rgba(59,130,246,0.12); border-left:3px solid #3b82f6; border-radius:4px;">
  <b>✈️ Telegram setup — 5 steps</b><br>
  <span style="font-size:12px; color:#94a3b8;">Get the bot talking to your channel, then paste 2 values into MVE.</span>
</div>
<ol style="padding-left:22px; margin:0;">
  <li style="margin-bottom:14px;">
    <b>Create a bot.</b> In Telegram, search <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">@BotFather</code> → tap <b>Start</b> → send <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">/newbot</code> → follow prompts (name + username ending in <code>bot</code>).<br>
    BotFather sends back a token like <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#fbbf24;">7534827:AAG9x…</code> — <b>copy this</b>.
  </li>
  <li style="margin-bottom:14px;">
    <b>Create a private channel</b> for the reports (or use an existing one). Groups also work.
  </li>
  <li style="margin-bottom:14px;">
    <b>Add your bot as admin.</b> Open the channel → tap the title → <b>Administrators</b> → <b>Add Administrator</b> → search for your bot's username → tap ✓. It only needs "Post Messages" permission.
  </li>
  <li style="margin-bottom:14px;">
    <b>Get the channel's chat ID.</b>
    <ol style="padding-left:20px; margin-top:6px;">
      <li>Post any message in your channel.</li>
      <li>In Telegram, search <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">@userinfobot</code> → tap Start.</li>
      <li>Forward that message from your channel to <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">@userinfobot</code>.</li>
      <li>It replies with the ID (looks like <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#fbbf24;">-1001234567890</code>) — <b>copy this</b>.</li>
    </ol>
  </li>
  <li>
    <b>Save in MVE (this page).</b> Paste the bot token in <b>Bot Token</b>, paste the chat ID in <b>Default Chat ID</b>, tick <b>Enable channel</b>, click <b>Save</b>, then <b>Test send</b> to confirm.
  </li>
</ol>
`;

const _NOTIF_SETUP_BALE = `
<div style="margin-bottom:12px; padding:10px 14px; background:rgba(16,185,129,0.12); border-left:3px solid #10b981; border-radius:4px;">
  <b>🇮🇷 Bale (بله) setup — 5 steps</b><br>
  <span style="font-size:12px; color:#94a3b8;">Same shape as Telegram; the only difference is one URL field is auto-filled.</span>
</div>
<ol style="padding-left:22px; margin:0;">
  <li style="margin-bottom:14px;">
    <b>Create a bot.</b> In Bale (بله), search <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">@botfather</code> → send <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">/newbot</code> → follow the prompts. Copy the token that BotFather sends back.
  </li>
  <li style="margin-bottom:14px;">
    <b>Create a channel</b> (کانال) in Bale where the reports should arrive.
  </li>
  <li style="margin-bottom:14px;">
    <b>Add your bot as admin</b> of that channel with "Post Messages" permission.
  </li>
  <li style="margin-bottom:14px;">
    <b>Get the channel's chat ID.</b> Post a message in the channel → search a Bale user-info bot (e.g. <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#86efac;">@bale_id_bot</code>) → forward the message to it → it replies with the chat ID.
  </li>
  <li>
    <b>Save in MVE (this page).</b> Paste the bot token in <b>Bot Token</b>, paste the chat ID in <b>Default Chat ID</b>. The <b>Base URL</b> field is already filled for you with <code style="background:rgba(15,23,42,0.6); padding:1px 6px; border-radius:3px; color:#fbbf24;">https://tapi.bale.ai/bot{token}/</code> — leave it as-is. Tick <b>Enable channel</b>, click <b>Save</b>, then <b>Test send</b>.
  </li>
</ol>
<div style="margin-top:14px; padding:8px 12px; background:rgba(148,163,184,0.08); border-radius:4px; font-size:12px; color:#94a3b8;">
  💡 If Test send fails, check that the bot is <b>admin</b> in the channel and that the chat ID starts with <code>-</code> (channels are negative numbers).
</div>
`;

function showNotifSetupSteps() {
    const modal = document.getElementById('notif-setup-modal');
    const title = document.getElementById('notif-setup-title');
    const body  = document.getElementById('notif-setup-body');
    if (!modal || !title || !body) return;
    const bale = document.getElementById('notif-platform-bale');
    const isBale = !!(bale && bale.checked);
    title.textContent = isBale
        ? '🇮🇷 Bale (بله) — 5-step setup guide'
        : '✈️ Telegram — 5-step setup guide';
    body.innerHTML = isBale ? _NOTIF_SETUP_BALE : _NOTIF_SETUP_TELEGRAM;
    modal.style.display = 'flex';
}
function hideNotifSetupSteps() {
    const modal = document.getElementById('notif-setup-modal');
    if (modal) modal.style.display = 'none';
}
window.showNotifSetupSteps = showNotifSetupSteps;
window.hideNotifSetupSteps = hideNotifSetupSteps;
window.addNotifSchedule    = addNotifSchedule;
window.saveNotifSchedules  = saveNotifSchedules;
window.sendShiftReportNow  = sendShiftReportNow;
window.loadNotifLog        = loadNotifLog;
window.loadNotifConfig     = loadNotifConfig;
// 4.0.504 — the old Messaging channel box is gone from the page; nothing to load.


// 3.21.11: Storage Path (DATA_ROOT) — load current value from compose .env
// and let the user change it. Change requires container restart to apply.
async function loadDataRoot() {
    try {
        const r = await fetch('/api/data_root');
        if (!r.ok) return;
        const d = await r.json();
        const input = document.getElementById('data-root-input');
        const current = document.getElementById('data-root-current');
        if (input && d.data_root) input.value = d.data_root;
        if (current) current.textContent = `Current: ${d.data_root || '(unset)'} ${d.env_file ? '· ' + d.env_file : ''}`;
    } catch (e) { /* silent */ }
}

async function saveDataRoot() {
    const input = document.getElementById('data-root-input');
    const responseEl = document.getElementById('data-root-response');
    const path = (input?.value || '').trim();
    if (!path) {
        if (responseEl) { responseEl.textContent = 'Enter a path first.'; responseEl.className = 'control-response error'; }
        return;
    }
    try {
        const r = await fetch('/api/data_root', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path }),
        });
        const d = await r.json();
        if (r.ok) {
            if (responseEl) {
                let msg = `Saved DATA_ROOT=${d.data_root}. ${d.next || ''}`;
                if (d.warning) msg = `⚠️ ${d.warning} — ` + msg;
                responseEl.textContent = msg;
                responseEl.className = 'control-response success';
            }
            // refresh current
            loadDataRoot();
        } else {
            if (responseEl) {
                responseEl.textContent = `Error: ${d.detail || 'failed'}`;
                responseEl.className = 'control-response error';
            }
        }
    } catch (e) {
        if (responseEl) { responseEl.textContent = `Error: ${e.message}`; responseEl.className = 'control-response error'; }
    }
}
window.saveDataRoot = saveDataRoot;
window.loadDataRoot = loadDataRoot;
// Load on tab switch to advanced
document.addEventListener('DOMContentLoaded', () => {
    const adv = document.querySelector('button.tab-button[onclick*="advanced"]');
    if (adv) adv.addEventListener('click', () => setTimeout(loadDataRoot, 100));
    // also load on initial page load (in case advanced is the default tab)
    setTimeout(loadDataRoot, 1000);
});


async function updateConfig(key, value) {
    const responseId = `config-${key}-response`;
    const responseEl = document.getElementById(responseId);
    var _b = _btnLoading();

    try {
        const response = await fetch('/api/config', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ [key]: value })
        });

        const data = await response.json();

        if (responseEl) {
            if (response.ok) {
                responseEl.textContent = `OK: ${key} = ${value}`;
                responseEl.className = 'control-response success';

                // Check if serial was reinitialized
                if (data.serial_reinitialized) {
                    responseEl.textContent = `OK: ${key} = ${value} - Serial connection reinitialized`;
                }
                if (data.note) {                       // 4.0.455 — e.g. a setting that has no effect here
                    responseEl.textContent = `Saved — ${data.note}`;
                    responseEl.className = 'control-response error';
                }

                setTimeout(() => {
                    responseEl.textContent = '';
                    responseEl.className = 'control-response';
                }, 3000);
            } else {
                responseEl.textContent = `Error: ${_errDetail(data)}`;
                responseEl.className = 'control-response error';
                setTimeout(() => {
                    responseEl.textContent = '';
                    responseEl.className = 'control-response';
                }, 3000);
            }
        }
    } catch (error) {
        if (responseEl) {
            responseEl.textContent = `Error: ${error.message}`;
            responseEl.className = 'control-response error';
            setTimeout(() => {
                responseEl.textContent = '';
                responseEl.className = 'control-response';
            }, 3000);
        }
    } finally { _btnDone(_b); }
}

// 4.0.453 — a Hardware input the operator types into is "dirty" until its Set succeeds
document.addEventListener('input', (e) => {
    const t = e.target;
    if (t && t.id && /^(ok|ng)-/.test(t.id)) t.dataset.dirty = '1';
}, true);

function _errDetail(data) {
    // FastAPI 422 → detail is a list of {loc,msg}: it showed "[object Object]"
    const d = data && data.detail;
    if (typeof d === 'string') return d;
    if (Array.isArray(d)) return d.map(x => (x && x.msg) ? x.msg : JSON.stringify(x)).join('; ');
    return (data && data.error) || (d ? JSON.stringify(d) : 'Unknown error');
}

async function sendCommand(command, value = null) {
    const responseId = `cmd-${command}-response`;
    const responseEl = document.getElementById(responseId);
    var _b = _btnLoading();
    try {
        let url = `/${command}`;
        if (value !== null) {
            url += `?value=${encodeURIComponent(value)}`;
        }

        const response = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });

        const data = await response.json();

        if (response.ok) {
            const _in = document.getElementById(String(command).toLowerCase().replace(/_/g, '-'));
            if (_in) delete _in.dataset.dirty;      // sent — status updates may refresh it again
        }
        if (responseEl) {
            if (response.ok) {
                responseEl.textContent = `OK: ${data.command}`;
                responseEl.className = 'control-response success';
            } else {
                responseEl.textContent = `Error: ${_errDetail(data)}`;
                responseEl.className = 'control-response error';
            }

            setTimeout(() => {
                responseEl.textContent = '';
                responseEl.className = 'control-response';
            }, 3000);
        }
    } catch (error) {
        if (responseEl) {
            responseEl.textContent = `Error: ${error.message}`;
            responseEl.className = 'control-response error';
            setTimeout(() => {
                responseEl.textContent = '';
                responseEl.className = 'control-response';
            }, 3000);
        }
    } finally { _btnDone(_b); }
}

// ===== CAMERA MONITORING FUNCTIONS =====
// Direct camera control through counter service API
let cameraData = {};
let isCameraUpdating = false;
// 4.0.456 — cameras whose card has edits not yet applied. Every card refresh (the 1.2 s
// re-read after an Apply on ANOTHER camera, Restart, Refresh) rebuilt all cards from the
// server values: those edits — and Auto ticks — were silently lost.
const _camDirty = {};
['input', 'change'].forEach(ev => document.addEventListener(ev, (e) => {
    const m = /^cam-cfg-.+-(\d+)$/.exec((e.target && e.target.id) || '');
    if (m) _camDirty[m[1]] = true;
}, true));
function _snapDirtyCamInputs() {
    const keep = [];
    Object.keys(_camDirty).forEach(id => {
        document.querySelectorAll(`[id^="cam-cfg-"][id$="-${id}"]`).forEach(el => {
            keep.push([el.id, el.type === 'checkbox' ? el.checked : el.value, el.type === 'checkbox']);
        });
    });
    return keep;
}
function _restoreDirtyCamInputs(keep) {
    keep.forEach(([id, v, isCb]) => {
        const el = document.getElementById(id);
        if (!el) return;
        if (isCb) el.checked = v; else el.value = v;
    });
}

async function fetchCameraStatus() {
    if (isCameraUpdating) return;

    const statusEl = document.getElementById('camera-refresh-status');
    try {
        statusEl.textContent = 'Updating...';
        statusEl.className = 'camera-refresh-status';

        const response = await fetch('/api/cameras');
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || 'Failed to get camera status');
        }

        const cameras = await response.json();

        if (cameras.error) {
            throw new Error(cameras.error);
        }

        cameraData = {};
        cameras.forEach(c => cameraData[c.id] = c);

        const _keep = _snapDirtyCamInputs();      // 4.0.456 — unsaved edits survive the redraw
        renderCameraCards();
        _restoreDirtyCamInputs(_keep);

        statusEl.textContent = 'Active';
        statusEl.className = 'camera-refresh-status';
    } catch (error) {
        console.error('Error fetching camera status:', error);
        statusEl.textContent = 'Error';
        statusEl.className = 'camera-refresh-status error';

        const grid = document.getElementById('camera-grid');
        grid.innerHTML = `
            <div class="camera-loading" style="color: #dc3545;">
                ⚠️ Could not load camera status<br>
                <small style="color: var(--text-secondary);">${error.message}</small>
            </div>
        `;
    }
}

function renderCameraCards() {
    const grid = document.getElementById('camera-grid');
    const cameraIds = Object.keys(cameraData).sort((a, b) => parseInt(a) - parseInt(b));

    if (cameraIds.length === 0) {
        grid.innerHTML = '<div class="camera-loading">No cameras detected</div>';
        return;
    }

    grid.innerHTML = '';
    cameraIds.forEach(cameraId => {
        const camera = cameraData[cameraId];
        const card = createCameraCard(cameraId, camera);
        grid.appendChild(card);
    });
    // 4.0.428 — feeds for cameras that appeared / reconnected since the last render
    // (no-op unless the Cameras tab is open; existing sockets are kept).
    try { openCameraWebSockets(); } catch (e) {}
}

function tip(text) {
    return `<span class="info-tooltip">i<span class="info-tooltip-text">${text}</span></span>`;
}

// 4.0.466 — give a detected USB port to a saved camera that did not open (its port was
// empty, or it was saved on another camera's port). Opens it on that port at once.
async function setCameraPort(byPath, btn) {
    const sel = btn && btn.parentElement ? btn.parentElement.querySelector('select') : null;
    const camId = sel ? sel.value : '';
    if (!byPath || !camId) return;
    if (btn) { btn.disabled = true; btn.textContent = 'Saving…'; }
    try {
        const r = await fetch(`/api/camera/${encodeURIComponent(camId)}/port`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ by_path: byPath })
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
        alert('Camera ' + d.id + ' is now on USB port ' + d.port + '. ' + (d.note || ''));
        fetchCameraStatus();
    } catch (e) {
        alert('Failed: ' + e.message);
        if (btn) { btn.disabled = false; btn.textContent = 'Use this port'; }
    }
}

// 4.0.466 — several saved cameras on ONE port (none opens): the operator says which one
// really is on it; it keeps the port and opens, the others need their own port.
async function keepCameraPort(camId, btn) {
    if (!confirm('Camera ' + camId + ' is the camera on this USB port? The other cameras saved on it lose the port and need their own.')) return;
    if (btn) { btn.disabled = true; btn.textContent = 'Saving…'; }
    try {
        const r = await fetch(`/api/camera/${encodeURIComponent(camId)}/keep-port`, { method: 'POST' });
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
        alert(d.note || 'Saved.');
        fetchCameraStatus();
    } catch (e) {
        alert('Failed: ' + e.message);
        if (btn) { btn.disabled = false; btn.textContent = '✓ This is the camera on this port'; }
    }
}

// 4.0.370 — add a detected-but-unconfigured camera (by its by-path) to the config.
async function addDetectedCamera(byPath, btn) {
    if (!byPath) return;
    if (btn) { btn.disabled = true; btn.textContent = 'Adding…'; }
    try {
        const r = await fetch('/api/cameras/add-detected', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ by_path: byPath })
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
        fetchCameraStatus();   // 4.0.473 — no popup; the camera simply appears with its number
    } catch (e) {
        alert('Add failed: ' + e.message);
        if (btn) { btn.disabled = false; btn.textContent = '＋ Add this camera'; }
    }
}

function createCameraCard(cameraId, camera) {
    const div = document.createElement('div');
    div.className = 'camera-card';
    div.id = `camera-card-${cameraId}`;

    const config = camera.config || {};
    const isConnected = camera.connected;
    const isIPCamera = camera.type === 'ip';
    const cameraName = camera.name || `Camera ${cameraId}`;
    // 4.0.416 — "Auto" (USB): the camera runs exposure / white balance / gain itself,
    // so the manual fields are greyed out while it is on.
    const canAuto = !isIPCamera && camera.type !== 'pro';
    const autoOn = canAuto && !!config.auto;
    const manualDisabled = (!isConnected || autoOn) ? 'disabled' : '';

    // 4.0.370 — a DETECTED-but-unconfigured camera: show it so the operator sees a
    // newly-plugged camera (not silently ignored), with a one-click Add.
    if (camera.detected || camera.configured === false) {
        div.className = 'camera-card camera-detected';
        const bp = (camera.by_path || '').replace('/dev/v4l/by-path/', '');
        // 4.0.466 — saved cameras without a picture and with a port problem (not opened, or
        // waiting on an empty port — e.g. its cable moved here): this port can be given to one
        const waiting = Object.values(cameraData || {}).filter(c => c && c.configured !== false && !c.detected
                                                               && c.type === 'usb' && !c.connected && c.error);
        const giveTo = waiting.length ? `
                <div style="margin:0 0 10px 0; display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                    <select class="control-input" style="max-width:220px;">
                        ${waiting.map(c => `<option value="${_mveEsc(String(c.id))}">Camera ${_mveEsc(String(c.id))}: ${_mveEsc(c.name || '')}</option>`).join('')}
                    </select>
                    <button class="control-button" style="background:#3b82f6; color:#fff; font-weight:600;"
                            onclick="setCameraPort('${(camera.by_path || '').replace(/'/g, '')}', this)">Use this port</button>
                </div>` : '';
        div.innerHTML = `
            <div class="camera-card-header">
                <span class="camera-card-title">🔌 ${_mveEsc(cameraName)}</span>
                <span class="camera-status-badge" style="background:rgba(245,158,11,0.2); color:#fbbf24; border:1px solid rgba(245,158,11,0.5);">DETECTED — NOT IN USE</span>
            </div>
            <div class="camera-card-content" style="padding:14px;">
                <div style="font-size:12px; color:var(--text-secondary); margin-bottom:10px;">
                    A camera is on this USB port while a saved camera has lost its port. If it is that camera, pick it and press 'Use this port'; otherwise add it as a new camera.
                </div>
                <div style="font-size:11px; color:var(--text-secondary); word-break:break-all; margin-bottom:12px;">
                    <b>By-path:</b> ${_mveEsc(bp)}<br><b>Node:</b> ${_mveEsc(camera.path || '')}
                </div>
                ${giveTo}
                <button class="control-button" style="background:#10b981; color:#fff; font-weight:600;"
                        onclick="addDetectedCamera('${(camera.by_path || '').replace(/'/g, '')}', this)">＋ Add this camera</button>
                <div class="camera-message" id="camera-msg-${cameraId}" style="margin-top:8px;"></div>
            </div>`;
        return div;
    }

    div.innerHTML = `
        <div class="camera-card-header">
            <span class="camera-card-title">Camera ${cameraId}: ${_mveEsc(cameraName)}</span>
            <span class="camera-status-badge ${isConnected ? 'running' : 'stopped'}">
                ${isConnected ? 'CONNECTED' : 'DISCONNECTED'}
            </span>
        </div>

        <div class="camera-message" id="camera-msg-${cameraId}"></div>
        ${camera.error ? `<div style="margin:6px 12px; padding:8px 10px; border-radius:6px; font-size:12px;
                               background:rgba(239,68,68,0.12); color:#f87171; border:1px solid rgba(239,68,68,0.4);">
                               ⚠️ ${_mveEsc(camera.error)}
                               ${camera.shared_port ? `<div style="margin-top:8px;">
                                   <button class="control-button" style="background:#3b82f6; color:#fff; font-weight:600;"
                                           onclick="keepCameraPort(${parseInt(cameraId)}, this)">✓ This is the camera on ${_mveEsc(camera.port || 'this port')}</button>
                               </div>` : ''}</div>` : ''}

        <div class="camera-card-content">
            <div class="camera-image-container">
                ${isConnected ?
                    `<img id="camera-img-${cameraId}"
                          src="/api/camera/${cameraId}/snapshot?t=${Date.now()}"
                          class="camera-image camera-live-feed"
                          data-camera-id="${cameraId}"
                          alt="${_mveEsc(cameraName)}"
                          onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                     <div class="camera-no-image" style="display:none;">📷 Camera feed unavailable</div>` :
                    `<div class="camera-no-image">Camera not connected</div>`
                }
            </div>
            <div class="camera-info">
                ${isIPCamera ? `
                <div class="camera-info-item">
                    <span class="camera-info-label">Type</span>
                    <span class="camera-info-value">IP Camera (${_mveEsc(camera.ip || 'N/A')})</span>
                </div>
                ` : ''}
                <!-- v4.0.142 — Path row stacked so the by-path symlink can
                     wrap on its own line without overlapping the label.
                     Value is monospace for readability (bus:port digits). -->
                <div class="camera-info-item camera-info-item--stack">
                    <span class="camera-info-label">Path</span>
                    <span class="camera-info-value" style="font-size: 10px; font-family: ui-monospace, 'SFMono-Regular', Consolas, monospace; line-height: 1.35;">
                        ${(() => {
                            // 4.0.455 — escaped (server / camera-supplied text into innerHTML)
                            if (isIPCamera && camera.camera_path) return _mveEsc(camera.camera_path);
                            if (camera.by_path) {
                                const bp = String(camera.by_path).replace(/^\/dev\/v4l\/by-path\//, '');
                                const raw = camera.path || '';
                                return `<span title="by-path: ${_mveEsc(camera.by_path)}\ncurrently → ${_mveEsc(raw)}">${_mveEsc(bp)}</span>` +
                                       (raw ? ` <span style="font-size: 9px; color: var(--text-secondary); font-weight: normal;">→ ${_mveEsc(raw)}</span>` : '');
                            }
                            return _mveEsc(camera.path || '-');
                        })()}
                    </span>
                </div>
                <div class="camera-info-item">
                    <span class="camera-info-label">Resolution</span>
                    <span class="camera-info-value">${config.width || '-'}x${config.height || '-'}</span>
                </div>
                <div class="camera-info-item">
                    <span class="camera-info-label">FPS</span>
                    <span class="camera-info-value">${config.fps || '-'}</span>
                </div>
                ${!isIPCamera ? `
                <div class="camera-info-item">
                    <span class="camera-info-label">Exposure</span>
                    <span class="camera-info-value">${autoOn ? 'auto' : (config.exposure || '-')}</span>
                </div>
                <div class="camera-info-item">
                    <span class="camera-info-label">Gain</span>
                    <span class="camera-info-value">${autoOn ? 'auto' : (config.gain || '-')}</span>
                </div>
                <div class="camera-info-item">
                    <span class="camera-info-label">Brightness</span>
                    <span class="camera-info-value">${autoOn ? 'auto' : (config.brightness || '-')}</span>
                </div>
                ` : ''}
            </div>
        </div>

        ${isIPCamera ? `
        <div class="camera-config-section">
            <div class="camera-roi-section" style="margin-top: 10px; padding-top: 10px; border-top: 1px solid #333;">
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <label style="margin-right: 10px; font-weight: bold;">IP Camera Settings ${tip('Exposure, gain, and brightness must be configured through the camera\'s web interface.')}</label>
                </div>
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <label style="margin-right: 10px; font-weight: bold;">ROI ${tip('Region of Interest — crop the frame to only process a specific area.')}</label>
                    <input type="checkbox" id="cam-cfg-roi-enabled-${cameraId}" ${config.roi_enabled ? 'checked' : ''} ${!isConnected ? 'disabled' : ''}>
                    <span style="margin-left: 5px; font-size: 11px;">Enable</span>
                </div>
                <div class="camera-config-grid">
                    <div class="camera-config-item">
                        <label>X Min</label>
                        <input type="number" id="cam-cfg-roi-xmin-${cameraId}" value="${config.roi_xmin || 0}" min="0" max="1280"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>Y Min</label>
                        <input type="number" id="cam-cfg-roi-ymin-${cameraId}" value="${config.roi_ymin || 0}" min="0" max="720"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>X Max</label>
                        <input type="number" id="cam-cfg-roi-xmax-${cameraId}" value="${config.roi_xmax || 1280}" min="0" max="1280"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>Y Max</label>
                        <input type="number" id="cam-cfg-roi-ymax-${cameraId}" value="${config.roi_ymax || 720}" min="0" max="720"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                </div>
            </div>
            <div class="camera-actions" style="margin-top: 15px;">
                <button class="camera-btn camera-btn-secondary" onclick="restartCamera(${cameraId})" ${!isConnected ? 'disabled' : ''}>Restart</button>
                <button class="camera-btn camera-btn-success" onclick="saveCameraConfig(${cameraId})">💾 Save</button>
            </div>
        </div>
        ` : `
        <div class="camera-config-section">
            <div class="camera-config-grid">
                ${canAuto ? `
                <div class="camera-config-item">
                    <label>Auto ${tip('When ON, the camera sets its own exposure, white balance and gain, like a webcam app (e.g. Cheese); every other image setting goes back to the camera\'s default. Use it for cameras that look dark, grey or colourless with manual settings. The manual values below are kept for when you switch Auto off. Click Apply or Save to use it.')}</label>
                    <label style="display:flex;align-items:center;gap:6px;font-weight:normal;">
                        <input type="checkbox" id="cam-cfg-auto-${cameraId}" ${autoOn ? 'checked' : ''} ${!isConnected ? 'disabled' : ''}
                               onchange="toggleCameraAuto(${cameraId})">
                        <span style="font-size:11px;color:var(--text-secondary);">Camera sets everything</span>
                    </label>
                </div>` : ''}
                <div class="camera-config-item">
                    <label>Exposure ${tip('Sensor exposure time. Higher = brighter but more motion blur.')}</label>
                    <input type="number" id="cam-cfg-exposure-${cameraId}" value="${config.exposure || 100}" min="1" max="100000"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${manualDisabled}>
                </div>
                <div class="camera-config-item">
                    <label>Gain ${tip('Sensor amplification. Higher = brighter but more noise.')}</label>
                    <input type="number" id="cam-cfg-gain-${cameraId}" value="${config.gain ?? 100}" min="0" max="255"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${manualDisabled}>
                </div>
                <div class="camera-config-item">
                    <label>Brightness ${tip('Overall image brightness offset (0-255).')}</label>
                    <input type="number" id="cam-cfg-brightness-${cameraId}" value="${config.brightness ?? 100}" min="0" max="255"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${manualDisabled}>
                </div>
                <div class="camera-config-item">
                    <label>Contrast ${tip('Difference between light and dark areas (0-255).')}</label>
                    <input type="number" id="cam-cfg-contrast-${cameraId}" value="${config.contrast || 0}" min="0" max="255"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${manualDisabled}>
                </div>
                <div class="camera-config-item">
                    <label>Saturation ${tip('Color intensity. 0 = grayscale, 255 = vivid colors.')}</label>
                    <input type="number" id="cam-cfg-saturation-${cameraId}" value="${config.saturation ?? 50}" min="0" max="255"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${manualDisabled}>
                </div>
                <div class="camera-config-item">
                    <label>FPS ${tip('Frames per second. Higher = smoother but more CPU/bandwidth.')}</label>
                    <input type="number" id="cam-cfg-fps-${cameraId}" value="${config.fps || 30}" min="1" max="120"
                           onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                </div>
                <div class="camera-config-item">
                    <label>Auto-Exposure ${tip('When ON, the camera firmware runs its own auto-exposure. The Exposure value above is ignored and any per-state exposure override is also skipped for this camera. Gain still applies.')}</label>
                    <label style="display:flex;align-items:center;gap:6px;font-weight:normal;">
                        <input type="checkbox" id="cam-cfg-auto-exposure-${cameraId}" ${config.auto_exposure ? 'checked' : ''} ${manualDisabled}>
                        <span style="font-size:11px;color:var(--text-secondary);">Use camera firmware AE</span>
                    </label>
                </div>
                <div class="camera-config-item">
                    <label><span data-i18n="unit_to_pixel_ratio">Unit to pixel ratio</span> ${tip((window.t && window.t('tip_unit_to_pixel')) || 'Camera calibration: how many image pixels one unit (mm, cm, m or inch) covers on the product. Measure something of known size on the frame. Eject rules can then use areas in mm² instead of pixels. Blank = 1 mm is counted as 1 px.')}</label>
                    ${(() => {   // 4.0.486 — "1 <unit> = N px"; stored as px_per_mm, unit remembered per camera
                        const _u = ['mm', 'cm', 'm', 'in'].includes(config.px_scale_unit) ? config.px_scale_unit : 'mm';
                        const _f = { mm: 1, cm: 10, m: 1000, in: 25.4 }[_u];
                        const _px = config.px_per_mm ? +(config.px_per_mm * _f).toFixed(4) : '';
                        return `<div style="display:flex;align-items:center;gap:4px;">
                        <span style="font-size:12px;color:var(--text-primary);">1</span>
                        <select id="cam-cfg-px-unit-${cameraId}" onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" onchange="_pxUnitChanged(${cameraId})" style="width:auto;padding:5px 6px;border:1px solid rgba(51,65,85,0.6);background:rgba(15,23,42,0.5);color:var(--text-primary);border-radius:4px;font-size:12px;">
                            ${['mm', 'cm', 'm', 'in'].map(u => `<option value="${u}" ${u === _u ? 'selected' : ''}>${u === 'in' ? 'inch' : u}</option>`).join('')}
                        </select>
                        <span style="font-size:12px;color:var(--text-primary);">=</span>
                        <input type="number" id="cam-cfg-px-per-mm-${cameraId}" data-unit="${_u}" value="${_px}" min="0" step="0.01" placeholder="1" style="width:80px;"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()">
                        <span style="font-size:12px;color:var(--text-primary);">px</span></div>`;
                    })()}
                    <span id="cam-cfg-px-per-mm-hint-${cameraId}" style="font-size:10px;color:var(--text-secondary);display:block;margin-top:2px;">
                        ${config.px_per_mm ? `1 px ≈ ${(1 / config.px_per_mm).toFixed(3)} mm` : ((window.t && window.t('calib_default')) || 'not calibrated: 1 mm = 1 px is used')}
                    </span>
                </div>
            </div>
            <div class="camera-roi-section" style="margin-top: 10px; padding-top: 10px; border-top: 1px solid #333;">
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <label style="margin-right: 10px; font-weight: bold;">ROI ${tip('Region of Interest — crop the frame to only process a specific area.')}</label>
                    <input type="checkbox" id="cam-cfg-roi-enabled-${cameraId}" ${config.roi_enabled ? 'checked' : ''} ${!isConnected ? 'disabled' : ''}>
                    <span style="margin-left: 5px; font-size: 11px;">Enable</span>
                </div>
                <div class="camera-config-grid">
                    <div class="camera-config-item">
                        <label>X Min</label>
                        <input type="number" id="cam-cfg-roi-xmin-${cameraId}" value="${config.roi_xmin || 0}" min="0" max="1280"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>Y Min</label>
                        <input type="number" id="cam-cfg-roi-ymin-${cameraId}" value="${config.roi_ymin || 0}" min="0" max="720"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>X Max</label>
                        <input type="number" id="cam-cfg-roi-xmax-${cameraId}" value="${config.roi_xmax || 1280}" min="0" max="1280"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                    <div class="camera-config-item">
                        <label>Y Max</label>
                        <input type="number" id="cam-cfg-roi-ymax-${cameraId}" value="${config.roi_ymax || 720}" min="0" max="720"
                               onfocus="pauseCameraRefresh()" onblur="resumeCameraRefresh()" ${!isConnected ? 'disabled' : ''}>
                    </div>
                </div>
            </div>
            <div class="camera-actions">
                <button class="camera-btn camera-btn-secondary" onclick="restartCamera(${cameraId})" ${!isConnected ? 'disabled' : ''}>Restart</button>
                <button class="camera-btn camera-btn-primary" onclick="applyCameraConfig(${cameraId})" ${!isConnected ? 'disabled' : ''}>Apply</button>
                <button class="camera-btn camera-btn-success" onclick="saveCameraConfig(${cameraId})">💾 Save</button>
            </div>
        </div>
        `}
    `;

    return div;
}

// 4.0.416 — grey out the manual image fields while "Auto" is ticked (applied on Apply/Save).
function toggleCameraAuto(cameraId) {
    pauseCameraRefresh();   // keep the periodic refresh from re-rendering the unsaved tick
    const on = !!document.getElementById(`cam-cfg-auto-${cameraId}`)?.checked;
    ['exposure', 'gain', 'brightness', 'contrast', 'saturation', 'auto-exposure'].forEach(f => {
        const el = document.getElementById(`cam-cfg-${f}-${cameraId}`);
        if (el) el.disabled = on;
    });
}

// 4.0.486 — calibration unit switch: keep the same calibration, show the pixel count for 1 new unit
function _pxUnitChanged(cameraId) {
    const el = document.getElementById(`cam-cfg-px-per-mm-${cameraId}`);
    const sel = document.getElementById(`cam-cfg-px-unit-${cameraId}`);
    if (!el || !sel) return;
    const F = { mm: 1, cm: 10, m: 1000, in: 25.4 };
    const from = el.dataset.unit || 'mm', to = sel.value;
    const v = parseFloat(el.value);
    if (Number.isFinite(v) && v > 0) el.value = +(v / (F[from] || 1) * (F[to] || 1)).toFixed(4);
    el.dataset.unit = to;
}

function pauseCameraRefresh() {
    isCameraUpdating = true;
    const statusEl = document.getElementById('camera-refresh-status');
    if (statusEl) {
        statusEl.textContent = 'Paused';
        statusEl.className = 'camera-refresh-status paused';
    }
}

function resumeCameraRefresh() {
    setTimeout(() => {
        isCameraUpdating = false;
        const statusEl = document.getElementById('camera-refresh-status');
        if (statusEl) {
            statusEl.textContent = 'Active';
            statusEl.className = 'camera-refresh-status';
        }
    }, 200);
}

function showCameraMessage(cameraId, message, type) {
    const msgEl = document.getElementById(`camera-msg-${cameraId}`);
    if (!msgEl) return;

    msgEl.textContent = message;
    msgEl.className = `camera-message ${type}`;

    setTimeout(() => {
        msgEl.className = 'camera-message';
        msgEl.textContent = '';
    }, 3000);
}

async function restartCamera(cameraId) {
    try {
        showCameraMessage(cameraId, 'Restarting camera...', 'info');

        const response = await fetch(`/api/camera/${cameraId}/restart`, {
            method: 'POST'
        });
        const result = await response.json();

        if (response.ok && result.success) {
            showCameraMessage(cameraId, 'Camera restarted successfully!', 'success');
            setTimeout(() => fetchCameraStatus(), 2000);
        } else {
            showCameraMessage(cameraId, result.error || 'Failed to restart camera', 'error');
        }
    } catch (error) {
        showCameraMessage(cameraId, `Error: ${error.message}`, 'error');
    }
}

// 4.0.428 — 0 is a valid gain / brightness / saturation; `parseInt(v) || 100` turned it into
// the default (a camera saved with brightness 0 was re-saved as 100 from this form).
function _intOr(v, d) { const n = parseInt(v, 10); return Number.isFinite(n) ? n : d; }

async function applyCameraConfig(cameraId) {
    pauseCameraRefresh();
    showCameraMessage(cameraId, 'Applying configuration...', 'info');
    delete _camDirty[String(cameraId)];     // 4.0.456 — this card's edits are being sent now
    let _ok = false;

    try {
        // Build config object with only available fields
        const config = {
            roi_enabled: document.getElementById(`cam-cfg-roi-enabled-${cameraId}`).checked,
            roi_xmin: parseInt(document.getElementById(`cam-cfg-roi-xmin-${cameraId}`).value) || 0,
            roi_ymin: parseInt(document.getElementById(`cam-cfg-roi-ymin-${cameraId}`).value) || 0,
            roi_xmax: parseInt(document.getElementById(`cam-cfg-roi-xmax-${cameraId}`).value) || 1280,
            roi_ymax: parseInt(document.getElementById(`cam-cfg-roi-ymax-${cameraId}`).value) || 720
        };

        // Add USB camera settings if they exist (will be null for IP cameras)
        const fpsEl = document.getElementById(`cam-cfg-fps-${cameraId}`);
        const exposureEl = document.getElementById(`cam-cfg-exposure-${cameraId}`);
        const gainEl = document.getElementById(`cam-cfg-gain-${cameraId}`);
        const brightnessEl = document.getElementById(`cam-cfg-brightness-${cameraId}`);
        const contrastEl = document.getElementById(`cam-cfg-contrast-${cameraId}`);
        const saturationEl = document.getElementById(`cam-cfg-saturation-${cameraId}`);

        if (fpsEl) config.fps = parseInt(fpsEl.value) || 30;
        if (exposureEl) config.exposure = parseInt(exposureEl.value) || 100;
        if (gainEl) config.gain = _intOr(gainEl.value, 100);
        if (brightnessEl) config.brightness = _intOr(brightnessEl.value, 100);
        if (contrastEl) config.contrast = parseInt(contrastEl.value) || 0;
        if (saturationEl) config.saturation = _intOr(saturationEl.value, 50);

        // Per-camera Auto-Exposure opt-in (USB only). When true, the camera firmware
        // runs its own AE algorithm; MVE skips both the manual exposure write at
        // connect time AND any per-state exposure override from State.exposure.
        const autoExpEl = document.getElementById(`cam-cfg-auto-exposure-${cameraId}`);
        if (autoExpEl) config.auto_exposure = !!autoExpEl.checked;

        // 4.0.416 — "Auto" (USB): the camera runs exposure / white balance / gain itself.
        const autoEl = document.getElementById(`cam-cfg-auto-${cameraId}`);
        if (autoEl) config.auto = !!autoEl.checked;

        // 4.0.15 — per-camera pixel-to-mm calibration. Blank → null (clears it).
        const pxMmEl = document.getElementById(`cam-cfg-px-per-mm-${cameraId}`);
        if (pxMmEl) {
            // 4.0.486 — the field is "1 <unit> = N px"; store pixels per mm
            const v = pxMmEl.value.trim();
            const unitEl = document.getElementById(`cam-cfg-px-unit-${cameraId}`);
            const u = unitEl ? unitEl.value : 'mm';
            const f = { mm: 1, cm: 10, m: 1000, in: 25.4 }[u] || 1;
            config.px_per_mm = v === '' ? null : parseFloat(v) / f;
            config.px_scale_unit = u;
        }

        const response = await fetch(`/api/camera/${cameraId}/config`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config)
        });

        const result = await response.json();

        if (response.ok && result.success) {
            _ok = true;
            showCameraMessage(cameraId, 'Configuration applied!', 'success');
        } else {
            showCameraMessage(cameraId, result.error || 'Failed to apply config', 'error');
        }
    } catch (error) {
        showCameraMessage(cameraId, `Error: ${error.message}`, 'error');
    }

    // 4.0.430 — un-pause THEN re-read: the 1 s re-read used to fire while this function's
    // own pause (lifted at 2 s) was still on, so it returned early and the card kept
    // showing the pre-Apply values.
    setTimeout(() => { isCameraUpdating = false; resumeCameraRefresh(); fetchCameraStatus(); }, 1200);
    return _ok;
}

async function saveCameraConfig(cameraId) {
    var _b = _btnLoading();
    try {
        showCameraMessage(cameraId, 'Saving camera configuration...', 'info');

        // First apply the current settings
        // 4.0.456 — stop if that failed: the save then reported "Camera settings saved!"
        if (!(await applyCameraConfig(cameraId))) return;

        // Then save all config to file
        const response = await fetch('/api/cameras/config/save', { method: 'POST' });
        const result = await response.json();

        if (response.ok && result.success) {
            showCameraMessage(cameraId, 'Camera settings saved!', 'success');
        } else {
            showCameraMessage(cameraId, result.error || 'Failed to save config', 'error');
        }
    } catch (error) {
        showCameraMessage(cameraId, `Error: ${error.message}`, 'error');
    } finally { _btnDone(_b); }
}

async function refreshCameras() {
    const statusEl = document.getElementById('camera-refresh-status');
    try {
        statusEl.textContent = 'Scanning...';
        statusEl.className = 'camera-refresh-status';
        // Rescan /dev/video* for hot-plugged cameras, then fetch updated status
        const res = await fetch('/api/cameras/rescan', { method: 'POST' });
        const result = await res.json();
        if (result.added?.length || result.removed?.length) {
            console.log('Camera rescan:', result);
        }
    } catch (e) {
        console.warn('Camera rescan failed, falling back to status fetch:', e);
    }
    // 4.0.430 — the operator pressed Refresh: always re-read. After ticking "Auto" the
    // pause was never lifted, so this returned early and the button did nothing.
    isCameraUpdating = false;
    resumeCameraRefresh();
    fetchCameraStatus();
}


// Camera WebSocket live feeds — only active when Cameras tab is visible
let cameraWsConnections = {}; // { cameraId: WebSocket }
function startLiveFeedUpdates() {
    openCameraWebSockets();
}

function openCameraWebSockets() {
    const camerasTab = document.getElementById('tab-cameras');
    if (!camerasTab || !camerasTab.classList.contains('active')) return;

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    document.querySelectorAll('.camera-live-feed').forEach(img => {
        const cameraId = img.getAttribute('data-camera-id');
        if (!cameraId || cameraWsConnections[cameraId]) return;
        if (cameraData[cameraId] && !cameraData[cameraId].connected) return;

        const ws = new WebSocket(`${proto}//${location.host}/ws/camera/${cameraId}`);
        ws.binaryType = 'arraybuffer';
        ws.onmessage = (e) => {
            if (typeof e.data === 'string') return;
            // 4.0.428 — the image CURRENTLY on the page for this camera: Refresh / Apply
            // re-render the cards, and writing into the old (detached) <img> froze the feed.
            const el = document.querySelector(`.camera-live-feed[data-camera-id="${cameraId}"]`);
            if (!el) return;
            const blob = new Blob([e.data], {type: 'image/jpeg'});
            const url = URL.createObjectURL(blob);
            if (el._blobUrl) URL.revokeObjectURL(el._blobUrl);
            el._blobUrl = url;
            el.src = url;
        };
        ws.onclose = () => {
            // 4.0.428 — only forget THIS socket: after a quick leave/return the entry is
            // already the new one, and deleting it opened a second stream per camera.
            if (cameraWsConnections[cameraId] === ws) delete cameraWsConnections[cameraId];
            // Auto-reconnect if tab is still active (one timer for all cameras)
            const tab = document.getElementById('tab-cameras');
            if (tab && tab.classList.contains('active') && !window._mveCamWsReconnect) {
                window._mveCamWsReconnect = setTimeout(() => {
                    window._mveCamWsReconnect = null;
                    openCameraWebSockets();
                }, 2000);
            }
        };
        ws.onerror = () => {};
        cameraWsConnections[cameraId] = ws;
    });
}

function stopLiveFeedUpdates() {
    if (window._mveCamWsReconnect) { clearTimeout(window._mveCamWsReconnect); window._mveCamWsReconnect = null; }
    Object.keys(cameraWsConnections).forEach(id => {
        const ws = cameraWsConnections[id];
        if (ws && ws.readyState <= WebSocket.OPEN) ws.close();
    });
    cameraWsConnections = {};
}

// Start live feed updates when cameras are loaded
window.addEventListener('load', () => {
    setTimeout(startLiveFeedUpdates, 1000);
    // Global tooltip — rendered at <body> level, outside all stacking contexts
    const _gTip = document.getElementById('global-tooltip');
    document.addEventListener('mouseenter', (e) => {
        if (!e.target || typeof e.target.closest !== 'function') return;
        const trigger = e.target.closest('.info-tooltip, .info-tooltip-sm');
        if (!trigger || !_gTip) return;
        const src = trigger.querySelector('.info-tooltip-text');
        if (!src) return;
        // Use innerHTML so multi-line / formatted descriptions render.
        // Source content is internally generated (i18n strings + math
        // channel descriptions), not user input — safe.
        _gTip.innerHTML = src.innerHTML;
        _gTip.style.display = 'block';
        const rect = trigger.getBoundingClientRect();
        const tw = _gTip.offsetWidth;
        const th = _gTip.offsetHeight;
        let top = rect.top - th - 8;
        if (top < 4) top = rect.bottom + 8;
        let left = rect.left + rect.width / 2 - tw / 2;
        left = Math.max(4, Math.min(left, window.innerWidth - tw - 4));
        _gTip.style.top = top + 'px';
        _gTip.style.left = left + 'px';
    }, true);
    document.addEventListener('mouseleave', (e) => {
        if (!e.target || typeof e.target.closest !== 'function') return;
        const trigger = e.target.closest('.info-tooltip, .info-tooltip-sm');
        if (trigger && _gTip) _gTip.style.display = 'none';
    }, true);
});

// ===== STATE MANAGEMENT FUNCTIONS =====
let statesData = {};

function showStateMessage(message, type) {
    const msgEl = document.getElementById('state-message');
    msgEl.textContent = message;
    msgEl.style.display = 'block';
    msgEl.style.backgroundColor = type === 'success' ? '#d4edda' : type === 'error' ? '#f8d7da' : '#d1ecf1';
    msgEl.style.color = type === 'success' ? '#155724' : type === 'error' ? '#721c24' : '#0c5460';
    setTimeout(() => { msgEl.style.display = 'none'; }, 5000);
}

async function refreshStates() {
    try {
        const response = await fetch('/api/states');
        const data = await response.json();
        statesData = data;

        // Update current state display
        const currentState = data.current_state;
        document.getElementById('current-state-name').textContent = currentState ? currentState.name : 'None';

        // Update capture state badge
        const captureState = data.capture_state || 'idle';
        const badge = document.getElementById('capture-state-badge');
        badge.textContent = captureState.toUpperCase();
        const badgeColors = {
            'idle': '#6c757d',
            'ready': '#17a2b8',
            'capturing': '#28a745',
            'processing': '#ffc107',
            'error': '#dc3545'
        };
        badge.style.backgroundColor = badgeColors[captureState] || '#6c757d';

        // Render states list
        renderStatesList(data.states || {});
        // 4.0.474 — the editor's first phase row is built here (same row as + Add Phase)
        if (!document.querySelector('.phase-row')) addPhaseRow(0, 'U_OFF_B_ON', 0.1, [], 1, -1, true);

    } catch (error) {
        console.error('Error fetching states:', error);
        showStateMessage('Error loading states: ' + error.message, 'error');
    }
}

function renderStatesList(states) {
    const container = document.getElementById('states-list');
    const stateNames = Object.keys(states);

    if (stateNames.length === 0) {
        container.innerHTML = '<span style="color: var(--text-secondary); font-style: italic;">No states configured</span>';
        return;
    }

    container.innerHTML = '';
    stateNames.forEach(name => {
        const state = states[name];
        const isActive = statesData.current_state && statesData.current_state.name === name;

        // Get phases info for display
        const phases = state.phases || [];
        const phaseCount = phases.length;
        const allCameras = [...new Set(phases.flatMap(p => p.cameras || []))].sort((a, b) => a - b);
        const camsLabel = phases.some(p => p.all_cameras) ? 'all' : allCameras.join(',');

        // Get trigger thresholds from first phase (or state-level fallback)
        const firstPhase = phases.length > 0 ? phases[0] : {};
        let steps = firstPhase.steps !== undefined ? firstPhase.steps : (state.steps !== undefined ? state.steps : 1);
        let analog = firstPhase.analog !== undefined ? firstPhase.analog : (state.analog !== undefined ? state.analog : -1);
        const stepsDisplay = steps < 0 ? 'loop' : steps;
        const analogDisplay = analog < 0 ? 'off' : analog;

        // Get light mode and delay info from phases
        const phasesInfo = phases.map((p, idx) => {
            const lightMode = p.light_mode || 'U_ON_B_OFF';
            const delay = p.delay !== undefined ? p.delay : 0;
            return `${lightMode}:${delay}s`;
        }).join(', ');

        // 4.0.474 — each state is a card: click = activate, ✎ = edit, 🗑 = delete
        const card = document.createElement('div');
        card.style.cssText = 'display: flex; flex-direction: column; align-items: stretch; gap: 4px;';
        const btn = document.createElement('button');
        btn.className = 'camera-btn ' + (isActive ? 'camera-btn-success' : 'camera-btn-secondary');
        btn.style.cssText = 'display: flex; flex-direction: column; align-items: center; padding: 8px 12px; min-width: 140px; cursor: pointer;';
        btn.innerHTML = `
            <span style="font-weight: bold;">${_mveEsc(name)}${isActive ? ' ✓' : ''}</span>
            <span style="font-size: 10px; opacity: 0.8;">${phaseCount} phase${phaseCount !== 1 ? 's' : ''} | Cams: ${camsLabel}</span>
            <span style="font-size: 10px; opacity: 0.8;">Steps: ${stepsDisplay} | Analog: ${analogDisplay}${state.light_status_check ? ' | Light Check' : ''}</span>
            <span style="font-size: 9px; opacity: 0.7;">${phasesInfo || 'No phases'}</span>
        `;
        btn.onclick = () => activateState(name);
        btn.ondblclick = () => loadStateToEditor(name, state);  // Double-click to edit
        btn.title = 'Click to activate\nLight modes: ' + phasesInfo;
        const row = document.createElement('div');
        row.style.cssText = 'display: flex; gap: 4px;';
        const eb = document.createElement('button');
        eb.className = 'camera-btn camera-btn-secondary';
        eb.style.cssText = 'flex: 1; padding: 3px 6px; font-size: 11px;';
        eb.textContent = '✎ Edit';
        eb.onclick = () => loadStateToEditor(name, state);
        const db = document.createElement('button');
        db.className = 'camera-btn camera-btn-danger';
        db.style.cssText = 'flex: 1; padding: 3px 6px; font-size: 11px;';
        db.textContent = '🗑 Delete';
        db.disabled = isActive;
        db.title = isActive ? 'Active state — activate another state first' : 'Delete this state';
        db.onclick = () => deleteState(name);
        row.appendChild(eb); row.appendChild(db);
        card.appendChild(btn); card.appendChild(row);
        container.appendChild(card);
    });
}

function loadStateToEditor(name, state) {
    // Load state into editor form
    document.getElementById('state-name-input').value = name;
    document.getElementById('state-light-check-input').value = state.light_status_check ? 'true' : 'false';
    // Per-state camera-prop override. null/undefined → blank input (= "don't touch").
    const _g = document.getElementById('state-gain-input');
    const _e = document.getElementById('state-exposure-input');
    if (_g) _g.value = (state.gain === null || state.gain === undefined) ? '' : state.gain;
    if (_e) _e.value = (state.exposure === null || state.exposure === undefined) ? '' : state.exposure;

    // Clear existing phases and rebuild
    const container = document.getElementById('phases-container');
    container.innerHTML = '';

    const phases = state.phases || [];
    phases.forEach((phase, idx) => {
        const steps = phase.steps !== undefined ? phase.steps : (state.steps !== undefined ? state.steps : -1);
        const analog = phase.analog !== undefined ? phase.analog : (state.analog !== undefined ? state.analog : -1);
        addPhaseRow(idx, phase.light_mode, phase.delay, phase.cameras, steps, analog, !!phase.all_cameras);
    });
    phaseCounter = phases.length;

    showStateMessage(`Editing state '${name}' — change it and press Create/Update State`, 'info');
    const ed = document.getElementById('state-name-input');
    if (ed) { ed.scrollIntoView({ behavior: 'smooth', block: 'center' }); ed.focus(); }
}

async function activateState(stateName) {
    try {
        showStateMessage('Activating state...', 'info');
        // v4.0.146 — encodeURIComponent so state names containing `/`
        // (e.g. "Knit-Up-/4") don't split the URL path and 404 the route.
        const response = await fetch(`/api/states/${encodeURIComponent(stateName)}/activate`, { method: 'POST' });
        const result = await response.json();

        if (response.ok && result.success) {
            showStateMessage(`State '${stateName}' activated!`, 'success');
            refreshStates();
        } else {
            showStateMessage(result.error || 'Failed to activate state', 'error');
        }
    } catch (error) {
        showStateMessage('Error: ' + error.message, 'error');
    }
}

async function triggerCapture() {
    try {
        showStateMessage('Triggering capture...', 'info');
        const response = await fetch('/api/states/trigger-capture', { method: 'POST' });
        const result = await response.json();

        if (response.ok && result.success) {
            showStateMessage(`Capture triggered! Count: ${result.capture_count}`, 'success');
            refreshStates();
        } else {
            showStateMessage(result.error || 'Failed to trigger capture', 'error');
        }
    } catch (error) {
        showStateMessage('Error: ' + error.message, 'error');
    }
}

// Phase management functions
let phaseCounter = 1;  // Start at 1 since we have 1 default phase

// 4.0.455 — the next free row index. A state loaded into the editor numbers its rows from 0
// without touching phaseCounter, so "+ Add Phase" could create a SECOND phase-row-1: ✕ on the
// new row then removed the original phase 2 and Save stored the wrong phases.
function _nextPhaseIdx() {
    let m = -1;
    document.querySelectorAll('.phase-row').forEach(r => {
        const n = parseInt(String(r.id || '').replace('phase-row-', ''), 10);
        if (Number.isFinite(n) && n > m) m = n;
    });
    return Math.max(m + 1, phaseCounter);
}

function addPhase() {
    const i = _nextPhaseIdx();
    addPhaseRow(i, 'U_OFF_B_ON', 0.1, [], 1, -1, true);
    phaseCounter = i + 1;
}

function addPhaseRow(idx, lightMode, delay, cameras, steps = 1, analog = -1, allCams = false) {
    // 4.0.474 — 'All' cameras / 'Independent of step' / 'Independent of analog' checkboxes
    // (each disables its field); light order: U Off B On first, then U On B Off.
    const container = document.getElementById('phases-container');
    const div = document.createElement('div');
    div.className = 'phase-row';
    div.id = `phase-row-${idx}`;
    div.style.cssText = 'display: grid; grid-template-columns: 1.2fr 0.8fr 1.3fr 1fr 1fr auto; gap: 6px; align-items: end; margin-bottom: 8px; padding: 8px; background: rgba(30, 41, 59, 0.3); border: 1px solid rgba(51, 65, 85, 0.4); border-radius: 4px;';

    const camerasStr = Array.isArray(cameras) ? cameras.join(',') : (cameras || '');
    const stepsInd = Number(steps) < 0;
    const analogInd = Number(analog) < 0;
    const lbl = 'font-size: 10px; color: var(--text-secondary);';
    const chk = 'display: inline-flex; align-items: center; gap: 3px; font-size: 10px; color: var(--text-secondary); cursor: pointer; white-space: nowrap;';
    const inp = 'margin: 0; padding: 4px; font-size: 12px; flex: 1; min-width: 0;';

    div.innerHTML = `
        <div>
            <label style="${lbl}">Light Mode ${tip('Which lights to turn on/off during this capture phase.')}</label>
            <select class="control-input phase-light" style="margin: 0; padding: 4px; font-size: 12px;">
                <option value="U_OFF_B_ON" ${lightMode === 'U_OFF_B_ON' ? 'selected' : ''}>U Off, B On</option>
                <option value="U_ON_B_OFF" ${lightMode === 'U_ON_B_OFF' ? 'selected' : ''}>U On, B Off</option>
                <option value="U_ON_B_ON" ${lightMode === 'U_ON_B_ON' ? 'selected' : ''}>U On, B On</option>
                <option value="U_OFF_B_OFF" ${lightMode === 'U_OFF_B_OFF' ? 'selected' : ''}>U Off, B Off</option>
            </select>
        </div>
        <div>
            <label style="${lbl}">Delay (s) ${tip('Wait time in seconds after setting lights, before capturing.')}</label>
            <input type="number" class="control-input phase-delay" value="${delay}" min="0" step="0.01" style="margin: 0; padding: 4px; font-size: 12px;">
        </div>
        <div>
            <label style="${lbl}">Cameras ${tip('Comma-separated camera IDs, or tick All: every camera, also ones plugged in later.')}</label>
            <div style="display: flex; gap: 6px; align-items: center;">
                <input type="text" class="control-input phase-cameras" value="${_mveEsc(camerasStr)}" placeholder="1,2,3,4" style="${inp}" ${allCams ? 'disabled' : ''}>
                <label style="${chk}"><input type="checkbox" class="phase-all-cams" ${allCams ? 'checked' : ''} onchange="_phaseToggle(this, '.phase-cameras')"> All</label>
            </div>
        </div>
        <div>
            <label style="${lbl}">Steps ${tip('Capture every N encoder steps. Independent of step = continuous capture (-1).')}</label>
            <div style="display: flex; gap: 6px; align-items: center;">
                <input type="number" class="control-input phase-steps" value="${stepsInd ? -1 : steps}" min="1" step="1" style="${inp}" ${stepsInd ? 'disabled' : ''}>
                <label style="${chk}"><input type="checkbox" class="phase-steps-ind" ${stepsInd ? 'checked' : ''} onchange="_phaseToggle(this, '.phase-steps')"> Independent of step</label>
            </div>
        </div>
        <div>
            <label style="${lbl}">Analog ${tip('Trigger when the analog value >= N. Independent of analog = not used (-1).')}</label>
            <div style="display: flex; gap: 6px; align-items: center;">
                <input type="number" class="control-input phase-analog" value="${analogInd ? -1 : analog}" min="0" step="1" style="${inp}" ${analogInd ? 'disabled' : ''}>
                <label style="${chk}"><input type="checkbox" class="phase-analog-ind" ${analogInd ? 'checked' : ''} onchange="_phaseToggle(this, '.phase-analog')"> Independent of analog</label>
            </div>
        </div>
        <button class="camera-btn camera-btn-danger" onclick="removePhase('${idx}')" style="padding: 4px 8px; font-size: 11px;">✕</button>
    `;
    container.appendChild(div);
}

// 4.0.474 — a phase checkbox disables its field; steps/analog go to -1 (and back to 1 / 0)
function _phaseToggle(cb, sel) {
    const row = cb.closest('.phase-row');
    const f = row ? row.querySelector(sel) : null;
    if (!f) return;
    f.disabled = cb.checked;
    if (sel === '.phase-steps') f.value = cb.checked ? -1 : (Number(f.value) > 0 ? f.value : 1);
    if (sel === '.phase-analog') f.value = cb.checked ? -1 : (Number(f.value) >= 0 ? f.value : 0);
}

function removePhase(idx) {
    const row = document.getElementById(`phase-row-${idx}`);
    if (row) {
        row.remove();
    }
    // Check if we have at least one phase
    const remaining = document.querySelectorAll('.phase-row').length;
    if (remaining === 0) {
        addPhase();
    }
}

function collectPhases() {
    const phases = [];
    const rows = document.querySelectorAll('.phase-row');
    rows.forEach(row => {
        const lightMode = row.querySelector('.phase-light').value;
        const delay = parseFloat(row.querySelector('.phase-delay').value) || 0;
        const camerasStr = row.querySelector('.phase-cameras').value.trim();
        const allCams = !!(row.querySelector('.phase-all-cams') || {}).checked;
        const cameras = allCams
            ? Object.keys(cameraData || {}).map(Number).filter(n => !isNaN(n)).sort((a, b) => a - b)
            : (camerasStr ? camerasStr.split(',').map(c => parseInt(c.trim())).filter(c => !isNaN(c)) : []);
        const _si = !!(row.querySelector('.phase-steps-ind') || {}).checked;
        const _ai = !!(row.querySelector('.phase-analog-ind') || {}).checked;
        const _sv = parseInt(row.querySelector('.phase-steps').value, 10);
        const _av = parseInt(row.querySelector('.phase-analog').value, 10);
        const steps = _si ? -1 : (Number.isFinite(_sv) && _sv > 0 ? _sv : 1);
        const analog = _ai ? -1 : (Number.isFinite(_av) && _av >= 0 ? _av : 0);

        // Allow phases without cameras (e.g., light-off phase)
        phases.push({
            light_mode: lightMode,
            delay: delay,
            cameras: cameras,
            all_cameras: allCams,
            steps: steps,
            analog: analog
        });
    });
    return phases;
}

async function createOrUpdateState() {
    var _b = _btnLoading();
    const responseEl = document.getElementById('state-config-response');
    const name = document.getElementById('state-name-input').value.trim();

    if (!name) {
        responseEl.textContent = 'State name is required';
        responseEl.className = 'control-response error';
        setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
        return;
    }

    const phases = collectPhases();

    if (phases.length === 0) {
        responseEl.textContent = 'At least one phase is required';
        responseEl.className = 'control-response error';
        setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
        return;
    }

    // Warn if no phase has cameras (but still allow it)
    const hasCapture = phases.some(p => p.all_cameras || p.cameras.length > 0);
    if (!hasCapture) {
        console.warn('Warning: No phase has cameras configured - no images will be captured');
    }

    // Per-state camera-prop override: empty string = "don't touch", any integer = apply
    // to every camera in this state's phases on activation. State.from_dict() on the
    // server treats null/empty as None.
    const _gainStr = (document.getElementById('state-gain-input')?.value ?? '').trim();
    const _expStr = (document.getElementById('state-exposure-input')?.value ?? '').trim();
    const stateData = {
        name: name,
        phases: phases,
        light_status_check: document.getElementById('state-light-check-input').value === 'true',
        gain: _gainStr === '' ? null : parseInt(_gainStr, 10),
        exposure: _expStr === '' ? null : parseInt(_expStr, 10)
    };

    try {
        const response = await fetch('/api/states', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(stateData)
        });
        const result = await response.json();

        if (response.ok && result.success) {
            responseEl.textContent = `State '${name}' created/updated with ${phases.length} phase(s)!`;
            responseEl.className = 'control-response success';
            refreshStates();
        } else {
            responseEl.textContent = result.error || 'Failed to create state';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    } finally { _btnDone(_b); }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

// 4.0.474 — the 🗑 button on a state card
async function deleteState(name) {
    if (!name) return;
    if (!confirm(`Delete state '${name}'?`)) return;
    try {
        const response = await fetch(`/api/states/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const result = await response.json();
        if (response.ok && result.success) {
            showStateMessage(`State '${name}' deleted`, 'success');
            const ed = document.getElementById('state-name-input');
            if (ed && ed.value.trim() === name) ed.value = '';
        } else {
            showStateMessage(result.error || 'Failed to delete state', 'error');
        }
    } catch (error) {
        showStateMessage('Error: ' + error.message, 'error');
    }
    refreshStates();
}

async function deleteCurrentState() {
    const responseEl = document.getElementById('state-config-response');
    const name = document.getElementById('state-name-input').value.trim();

    if (!name) {
        responseEl.textContent = 'Enter state name to delete';
        responseEl.className = 'control-response error';
        setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
        return;
    }

    if (!confirm(`Delete state '${name}'?`)) return;

    try {
        // v4.0.146 — encodeURIComponent for state names with `/`, etc.
        const response = await fetch(`/api/states/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const result = await response.json();

        if (response.ok && result.success) {
            responseEl.textContent = `State '${name}' deleted!`;
            responseEl.className = 'control-response success';
            document.getElementById('state-name-input').value = '';
            refreshStates();
        } else {
            responseEl.textContent = result.error || 'Failed to delete state';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

// ===== INFERENCE PIPELINE MANAGEMENT =====
let pipelineData = {};

async function refreshPipelineConfig() {
    try {
        const response = await fetch('/api/pipelines');
        const data = await response.json();
        pipelineData = data;

        // Update current pipeline/model display
        const currentPipeline = pipelineData.current_pipeline || 'default';
        const currentModel = pipelineData.current_model;

        document.getElementById('current-pipeline-name').textContent = currentPipeline;
        document.getElementById('current-model-name').textContent = currentModel ? currentModel.name : 'None';

        // Render lists
        renderPipelinesList(pipelineData.pipelines || {}, currentPipeline);
        renderModelsList(pipelineData.models || {});
        renderModelsChecklist(pipelineData.models || {});
        // 4.0.289 — fill the per-pipeline weight dropdown from /weights/*.pt
        try { populatePipelineWeightOptions(); } catch (_e) {}

    } catch (error) {
        console.error('Error loading pipeline config:', error);
    }
}

async function fetchModelsFromGradio() {
    const url = document.getElementById('model-url-input').value.trim();
    const select = document.getElementById('model-gradio-name-input');
    const btn = event.target;

    if (!url) {
        alert('Please enter a Gradio URL first');
        return;
    }

    // Show loading state
    const originalText = btn.textContent;
    btn.textContent = 'Loading...';
    btn.disabled = true;

    try {
        const response = await fetch(`/api/gradio/models?url=${encodeURIComponent(url)}`);
        const data = await response.json();

        if (data.models && data.models.length > 0) {
            // Update select with fetched models
            select.innerHTML = '';
            data.models.forEach(model => {
                const option = document.createElement('option');
                option.value = model;
                option.textContent = model;
                select.appendChild(option);
            });

            if (data.note) {
                console.log('Note:', data.note);
            }
            if (data.source) {
                console.log('Models fetched from:', data.source);
            }
        } else {
            alert('No models found from API. Using default list.');
        }
    } catch (error) {
        console.error('Error fetching models:', error);
        alert('Failed to fetch models. Using default list.');
    } finally {
        btn.textContent = originalText;
        btn.disabled = false;
    }
}

function handleModelTypeChange() {
    const type = document.getElementById('model-type-input').value;
    const select = document.getElementById('model-gradio-name-input');
    const gradioSection = document.getElementById('gradio-name-section');
    const yoloSection = document.getElementById('yolo-weights-section');

    if (type === 'yolo') {
        select.innerHTML = '<option value="N/A">N/A</option>';
        gradioSection.style.display = 'none';
        yoloSection.style.display = '';
        loadExistingWeights();
    } else if (type === 'gradio') {
        select.innerHTML = `
            <option value="Data Matrix">Data Matrix</option>
            <option value="Dental Implant">Dental Implant</option>
            <option value="Ball Pen">Ball Pen</option>
            <option value="Knit Up">Knit Up</option>
            <option value="Knit Back">Knit Back</option>
            <option value="Jean Back">Jean Back</option>
            <option value="Jean Up">Jean Up</option>
            <option value="Tire Cord">Tire Cord</option>
            <option value="predict">predict</option>
            <option value="N/A">N/A</option>
        `;
        gradioSection.style.display = '';
        yoloSection.style.display = 'none';
    }
}

async function loadExistingWeights() {
    const sel = document.getElementById('yolo-weights-select');
    try {
        const resp = await fetch('/api/models/weights');
        const data = await resp.json();
        const weights = data.weights || [];
        if (weights.length === 0) {
            sel.innerHTML = '<option value="">No weights uploaded yet — use Upload below</option>';
        } else {
            sel.innerHTML = '<option value="">-- Select weight to activate --</option>';
            weights.forEach(w => {
                const opt = document.createElement('option');
                opt.value = w.name;
                opt.textContent = `${w.name} (${w.size_mb} MB)`;
                sel.appendChild(opt);
            });
        }
        // Show current active model classes
        if (data.current_classes && data.current_classes.length > 0) {
            _showYoloClasses(data.current_classes);
        }
    } catch (e) {
        sel.innerHTML = '<option value="">Error loading weights</option>';
    }
}

function _showYoloClasses(classes) {
    const container = document.getElementById('yolo-classes-display');
    if (!classes || classes.length === 0) {
        container.innerHTML = '';
        return;
    }
    container.innerHTML = classes.map(c =>
        `<span style="background: rgba(59,130,246,0.2); border: 1px solid rgba(59,130,246,0.5); border-radius: 4px; padding: 2px 6px; font-size: 10px; color: var(--text-primary);">${_mveEsc(c)}</span>`
    ).join('');
}

async function uploadWeightsFile() {
    const fileInput = document.getElementById('yolo-weights-file');
    const responseEl = document.getElementById('model-response');
    if (!fileInput.files || !fileInput.files[0]) {
        responseEl.textContent = 'Please select a .pt file first';
        responseEl.className = 'control-response error';
        return;
    }

    const file = fileInput.files[0];
    if (!file.name.endsWith('.pt')) {
        responseEl.textContent = 'Only .pt files are allowed';
        responseEl.className = 'control-response error';
        return;
    }

    responseEl.textContent = `Uploading ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)...`;
    responseEl.className = 'control-response';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const resp = await fetch('/api/models/upload-weights', { method: 'POST', body: formData });
        const data = await resp.json();
        if (resp.ok) {
            responseEl.textContent = `Uploaded & activated: ${data.filename} (${data.replicas_updated} replicas)`;
            responseEl.className = 'control-response success';
            _showYoloClasses(data.classes);
            loadExistingWeights();
        } else {
            responseEl.textContent = data.error || 'Upload failed';
            responseEl.className = 'control-response error';
        }
    } catch (e) {
        responseEl.textContent = 'Error: ' + e.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 5000);
}

async function activateExistingWeights() {
    const sel = document.getElementById('yolo-weights-select');
    const responseEl = document.getElementById('model-response');
    const filename = sel.value;

    if (!filename) {
        responseEl.textContent = 'Please select a weight file';
        responseEl.className = 'control-response error';
        return;
    }

    responseEl.textContent = `Activating ${filename}...`;
    responseEl.className = 'control-response';

    try {
        const resp = await fetch('/api/models/activate-weights', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename })
        });
        const data = await resp.json();
        if (resp.ok) {
            responseEl.textContent = `Activated: ${data.filename} (${data.replicas_updated} replicas)`;
            responseEl.className = 'control-response success';
            _showYoloClasses(data.classes);
        } else {
            responseEl.textContent = data.error || 'Activation failed';
            responseEl.className = 'control-response error';
        }
    } catch (e) {
        responseEl.textContent = 'Error: ' + e.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 5000);
}

function renderPipelinesList(pipelines, currentPipeline) {
    const container = document.getElementById('pipelines-list');
    const pipelineNames = Object.keys(pipelines);

    if (pipelineNames.length === 0) {
        container.innerHTML = '<span style="color: var(--text-secondary); font-style: italic;">No pipelines configured</span>';
        return;
    }

    container.innerHTML = '';
    pipelineNames.forEach(name => {
        const pipeline = pipelines[name];
        const isActive = name === currentPipeline;
        const pipelineDiv = document.createElement('div');
        pipelineDiv.style.cssText = `padding: 10px; background: ${isActive ? 'rgba(59, 130, 246, 0.15)' : 'rgba(30, 41, 59, 0.6)'}; border: 2px solid ${isActive ? 'var(--primary-color)' : 'var(--border-color)'}; border-radius: 6px; min-width: 200px;`;

        const phaseModels = pipeline.phases.map(p => p.model_id).join(' -> ') || 'No models';
        pipelineDiv.innerHTML = `
            <div>
                <strong style="font-size: 14px; color: var(--text-primary);">${_mveEsc(pipeline.name)}</strong>
                ${isActive ? '<span style="margin-left: 8px; padding: 2px 6px; background: var(--primary-color); color: white; border-radius: 3px; font-size: 10px;">ACTIVE</span>' : ''}
                <div style="margin-top: 4px; font-size: 11px; color: var(--text-secondary);">${_mveEsc(pipeline.description || 'No description')}</div>
                <div style="margin-top: 4px; font-size: 10px; color: var(--text-secondary);">Phases: ${phaseModels}</div>
                ${pipeline.weight_file ? `<div style="margin-top: 4px; font-size: 10px; color: var(--text-secondary);">⚖ ${pipeline.weight_file}${pipeline.task_id ? ' · task ' + pipeline.task_id : ''}${pipeline.weight_serial_number ? ' · ' + pipeline.weight_serial_number : ''}</div>` : ''}
                ${pipeline.confusion_matrix ? `<img src="${_mveEsc(pipeline.confusion_matrix)}" alt="confusion matrix" title="confusion matrix" style="margin-top: 6px; max-width: 100%; max-height: 130px; border: 1px solid var(--border-color); border-radius: 4px; background:#fff; display:block;">` : ''}
                <div style="margin-top: 8px; display: flex; gap: 4px;">
                    ${!isActive ? `<button onclick="activatePipeline(${_mveEsc(JSON.stringify(name))})" style="padding: 4px 8px; background: #007bff; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 11px;">Activate</button>` : ''}
                    <button onclick="loadPipelineForEdit(${_mveEsc(JSON.stringify(name))})" style="padding: 4px 8px; background: #6c757d; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 11px;">Edit</button>
                </div>
            </div>
        `;
        container.appendChild(pipelineDiv);
    });
}

function renderModelsList(models) {
    const container = document.getElementById('models-list');
    const modelIds = Object.keys(models);

    if (modelIds.length === 0) {
        container.innerHTML = '<span style="color: var(--text-secondary); font-style: italic;">No models configured</span>';
        return;
    }

    container.innerHTML = '';
    modelIds.forEach(id => {
        const model = models[id];
        const modelDiv = document.createElement('div');
        modelDiv.style.cssText = 'padding: 10px; background: rgba(30, 41, 59, 0.6); border: 1px solid var(--border-color); border-radius: 4px;';
        modelDiv.innerHTML = `
            <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div style="flex: 1;">
                    <strong style="font-size: 14px; color: var(--text-primary);">${_mveEsc(model.name)}</strong>
                    <span style="margin-left: 8px; padding: 2px 6px; background: ${model.model_type === 'gradio' ? '#17a2b8' : '#28a745'}; color: white; border-radius: 3px; font-size: 10px;">${_mveEsc(String(model.model_type || '').toUpperCase())}</span>
                    <div style="margin-top: 4px; font-size: 11px; color: var(--text-secondary);">
                        Model: ${_mveEsc(model.model_name)} | Confidence: ${_mveEsc(model.confidence_threshold)}
                    </div>
                    <div style="margin-top: 2px; font-size: 10px; color: var(--text-secondary); word-break: break-all;">${_mveEsc(model.inference_url)}</div>
                </div>
                <div style="display: flex; gap: 4px; margin-left: 10px;">
                    <button onclick="loadModelForEdit(${_mveEsc(JSON.stringify(id))})" style="padding: 4px 8px; background: #6c757d; color: white; border: none; border-radius: 3px; cursor: pointer; font-size: 11px;">Edit</button>
                </div>
            </div>
        `;
        container.appendChild(modelDiv);
    });
}

function renderModelsChecklist(models) {
    const container = document.getElementById('pipeline-models-checklist');
    const modelIds = Object.keys(models);

    if (modelIds.length === 0) {
        container.innerHTML = '<span style="color: var(--text-secondary); font-style: italic;">No models available</span>';
        return;
    }

    container.innerHTML = '';
    modelIds.forEach(id => {
        const model = models[id];
        const label = document.createElement('label');
        label.style.cssText = 'display: flex; align-items: center; gap: 6px; padding: 4px 8px; background: rgba(30, 41, 59, 0.6); border: 1px solid var(--border-color); border-radius: 4px; cursor: pointer; color: var(--text-primary);';
        // 3.21.10: stride input next to each checkbox. Default 1 = run on every
        // frame; set to N to run this phase every Nth frame (e.g. 10 = math runs
        // every 10th frame to save GPU/CPU). Min 1, max 100.
        label.innerHTML = `
            <input type="checkbox" name="pipeline-model" value="${_mveEsc(id)}">
            <span>${_mveEsc(model.name)}</span>
            <span style="font-size:11px; color:var(--text-secondary); margin-left:6px;" title="Run this model every Nth frame (1 = every frame)">stride</span>
            <input type="number" name="pipeline-stride" data-model-id="${_mveEsc(id)}" value="1" min="1" max="100" step="1"
                   style="width:54px; padding:2px 4px; background:rgba(15,23,42,0.6); color:var(--text-primary); border:1px solid var(--border-color); border-radius:3px; font-size:12px;"
                   onclick="event.preventDefault(); event.stopPropagation();">
        `;
        container.appendChild(label);
    });
}

function loadPipelineForEdit(pipelineName) {
    const pipeline = pipelineData.pipelines[pipelineName];
    if (!pipeline) return;

    document.getElementById('pipeline-name-input').value = pipeline.name;
    document.getElementById('pipeline-desc-input').value = pipeline.description || '';

    // 4.0.289 — per-pipeline weight + ai-trainer metadata into the form.
    const _wsel = document.getElementById('pipeline-weight-input');
    if (_wsel) {
        // ensure the pipeline's own weight is a selectable option even if the list is stale
        if (pipeline.weight_file && !Array.from(_wsel.options).some(o => o.value === pipeline.weight_file)) {
            const o = document.createElement('option'); o.value = pipeline.weight_file; o.textContent = pipeline.weight_file; _wsel.appendChild(o);
        }
        _wsel.value = pipeline.weight_file || '';
    }
    const _tid = document.getElementById('pipeline-taskid-input'); if (_tid) _tid.value = pipeline.task_id || '';
    const _ser = document.getElementById('pipeline-serial-input'); if (_ser) _ser.value = pipeline.weight_serial_number || '';
    const _cm = document.getElementById('pipeline-confmat-preview');
    if (_cm) {
        if (pipeline.confusion_matrix) { _cm.src = pipeline.confusion_matrix; _cm.style.display = 'block'; }
        else { _cm.removeAttribute('src'); _cm.style.display = 'none'; }
    }
    const _cmi = document.getElementById('pipeline-confmat-input'); if (_cmi) _cmi.value = '';

    // Check the models in this pipeline + restore each phase's stride (3.21.10).
    const checkboxes = document.querySelectorAll('input[name="pipeline-model"]');
    const phaseByModel = {};
    pipeline.phases.forEach(p => { phaseByModel[p.model_id] = p; });
    checkboxes.forEach(cb => {
        const ph = phaseByModel[cb.value];
        cb.checked = !!ph;
        const strideInput = document.querySelector(`input[name="pipeline-stride"][data-model-id="${cb.value}"]`);
        if (strideInput) {
            strideInput.value = (ph && ph.stride) ? ph.stride : 1;
        }
    });
}

// 4.0.289 — confusion-matrix picker: read the chosen image as a data-URI (offline
// snapshot) and preview it. The data-URI is saved into the pipeline record on save.
function onPipelineConfMatPick(event) {
    const f = event && event.target && event.target.files && event.target.files[0];
    const prev = document.getElementById('pipeline-confmat-preview');
    if (!f || !prev) return;
    const reader = new FileReader();
    reader.onload = function () { prev.src = reader.result; prev.style.display = 'block'; };
    reader.readAsDataURL(f);
}

// 4.0.289 — fill the pipeline weight dropdown from the EXISTING /weights/*.pt list
// (weights are uploaded in the Inference Models section; here we just associate one).
async function populatePipelineWeightOptions() {
    const sel = document.getElementById('pipeline-weight-input');
    if (!sel) return;
    try {
        const r = await fetch('/api/models/weights');
        const d = await r.json();
        const files = (d.weights || d.files || [])
            .map(w => (typeof w === 'string' ? w : (w && (w.filename || w.name))))
            .filter(Boolean);
        const keep = sel.value;
        sel.innerHTML = '<option value="">— none / keep current —</option>' +
            files.map(f => `<option value="${_mveEsc(f)}">${_mveEsc(f)}</option>`).join('');
        if (keep && files.includes(keep)) sel.value = keep;
    } catch (e) { /* leave the default option in place */ }
}

// 4.0.289 — upload + name a .pt weight straight from the pipeline card. activate=0 so it
// ONLY saves to /weights (does not touch the live YOLO). Then auto-select it in the dropdown.
async function uploadPipelineWeight() {
    const fileEl = document.getElementById('pipeline-weight-file');
    const nameEl = document.getElementById('pipeline-weight-name');
    const statusEl = document.getElementById('pipeline-weight-upload-status');
    const setStatus = (msg, ok) => { if (statusEl) { statusEl.textContent = msg; statusEl.style.color = ok === true ? '#86efac' : ok === false ? '#f87171' : 'var(--text-secondary)'; } };
    const f = fileEl && fileEl.files && fileEl.files[0];
    if (!f) { setStatus('Choose a .pt file first', false); return; }
    // Target filename from the name field (fallback to the file's own name), sanitized.
    let base = ((nameEl && nameEl.value) || '').trim() || f.name.replace(/\.pt$/i, '');
    base = base.replace(/[^A-Za-z0-9._-]/g, '_');
    const fname = /\.pt$/i.test(base) ? base : base + '.pt';
    const fd = new FormData();
    fd.append('file', f, fname);   // the name the server saves under
    // 4.0.292 — XMLHttpRequest so we can show live UPLOAD progress (.pt files are tens of MB).
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/models/upload-weights?activate=0');
    xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
            const pct = Math.round(e.loaded / e.total * 100);
            const mb = (e.loaded / 1048576).toFixed(1), tot = (e.total / 1048576).toFixed(1);
            setStatus(`Uploading ${fname}… ${pct}%  (${mb}/${tot} MB)`);
        }
    };
    xhr.onload = () => {
        let d = {}; try { d = JSON.parse(xhr.responseText); } catch (_) {}
        if (xhr.status >= 200 && xhr.status < 300 && d.filename) {
            setStatus('Uploaded ' + d.filename + ' (' + (d.size_mb != null ? d.size_mb + ' MB' : '') + ') — selected. Save the pipeline to keep it.', true);
            populatePipelineWeightOptions().then(() => {
                const sel = document.getElementById('pipeline-weight-input');
                if (sel) {
                    if (!Array.from(sel.options).some(o => o.value === d.filename)) {
                        const o = document.createElement('option'); o.value = d.filename; o.textContent = d.filename; sel.appendChild(o);
                    }
                    sel.value = d.filename;
                }
            });
            if (fileEl) fileEl.value = '';
        } else {
            setStatus((d && d.error) || ('Upload failed (HTTP ' + xhr.status + ')'), false);
        }
    };
    xhr.onerror = () => setStatus('Upload error (network)', false);
    setStatus('Uploading ' + fname + '… 0%');
    xhr.send(fd);
}

// 4.0.455 — the model loaded into the editor: its REAL id is reused while the name is unchanged
// (the id was re-derived from the display name: editing "Local YOLO" (id default_yolo)
// created a new local_yolo the pipelines don't use, and Delete aimed at the wrong id).
window._editingModel = null;
function _modelIdFor(name) {
    const em = window._editingModel;
    if (em && em.name === name) return em.id;
    return name.toLowerCase().replace(/\s+/g, '_').replace(/[^a-z0-9_]/g, '');
}

function loadModelForEdit(modelId) {
    const model = pipelineData.models[modelId];
    if (!model) return;
    window._editingModel = { id: modelId, name: model.name };

    document.getElementById('model-name-input').value = model.name;
    document.getElementById('model-type-input').value = model.model_type || 'gradio';
    document.getElementById('model-url-input').value = model.inference_url;
    document.getElementById('model-confidence-input').value = model.confidence_threshold;
    // 4.0.455 — rebuild the type-specific model-name list FIRST, then select the model's own
    // value: it ran last and reset the selection to "Data Matrix" / "N/A", which Save stored
    handleModelTypeChange();

    const modelSelect = document.getElementById('model-gradio-name-input');
    const modelValue = model.model_name;
    let found = false;
    for (let option of modelSelect.options) {
        if (option.value === modelValue) {
            modelSelect.value = modelValue;
            found = true;
            break;
        }
    }
    if (!found && modelValue) {
        const option = document.createElement('option');
        option.value = modelValue;
        option.textContent = modelValue;
        modelSelect.appendChild(option);
        modelSelect.value = modelValue;
    }
}

async function activatePipeline(pipelineName) {
    const responseEl = document.getElementById('pipeline-response');
    _showPipelineSwitchLoader('Switching to “' + pipelineName + '” & loading its weight onto YOLO…');
    try {
        // v4.0.146 — encodeURIComponent for pipeline names with `/`, etc.
        const response = await fetch(`/api/pipelines/activate/${encodeURIComponent(pipelineName)}`, { method: 'POST' });
        const result = await response.json();

        if (response.ok) {
            responseEl.textContent = `Pipeline '${pipelineName}' activated!` + (result.warning ? ` — ${result.warning}` : '');
            responseEl.className = result.warning ? 'control-response error' : 'control-response success';   // 4.0.456
            refreshPipelineConfig();
        } else {
            responseEl.textContent = result.error || 'Failed to activate pipeline';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    } finally {
        _hidePipelineSwitchLoader();
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

async function createOrUpdatePipeline() {
    const pipelineName = document.getElementById('pipeline-name-input').value.trim();
    const description = document.getElementById('pipeline-desc-input').value.trim();
    const responseEl = document.getElementById('pipeline-response');

    if (!pipelineName) {
        responseEl.textContent = 'Please enter a pipeline name';
        responseEl.className = 'control-response error';
        return;
    }

    // Get selected models + their stride values (3.21.10).
    const checkboxes = document.querySelectorAll('input[name="pipeline-model"]:checked');
    const phases = Array.from(checkboxes).map((cb, idx) => {
        const strideInput = document.querySelector(`input[name="pipeline-stride"][data-model-id="${cb.value}"]`);
        const stride = Math.max(1, parseInt(strideInput?.value || '1', 10) || 1);
        return {
            model_id: cb.value,
            enabled: true,
            order: idx,
            stride: stride,
        };
    });

    if (phases.length === 0) {
        responseEl.textContent = 'Please select at least one model for the pipeline';
        responseEl.className = 'control-response error';
        return;
    }

    // 4.0.289 — per-pipeline weight association + AI-trainer metadata. The confusion
    // matrix is carried as an OFFLINE data-URI on the preview img (no upload endpoint).
    const weightFile = (document.getElementById('pipeline-weight-input')?.value || '').trim();
    const taskId = (document.getElementById('pipeline-taskid-input')?.value || '').trim();
    const weightSerial = (document.getElementById('pipeline-serial-input')?.value || '').trim();
    const _cmEl = document.getElementById('pipeline-confmat-preview');
    const confusionMatrix = (_cmEl && String(_cmEl.src || '').startsWith('data:')) ? _cmEl.src : '';

    try {
        const response = await fetch('/api/pipelines', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name: pipelineName,
                description: description,
                phases: phases,
                enabled: true,
                weight_file: weightFile,
                task_id: taskId,
                weight_serial_number: weightSerial,
                confusion_matrix: confusionMatrix
            })
        });

        const result = await response.json();
        if (response.ok) {
            responseEl.textContent = result.message || `Pipeline '${pipelineName}' saved!`;   // 4.0.456 — incl. "new weight loaded"
            responseEl.className = 'control-response success';
            refreshPipelineConfig();
        } else {
            responseEl.textContent = result.error || 'Failed to save pipeline';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

async function deletePipeline() {
    const pipelineName = document.getElementById('pipeline-name-input').value.trim();
    const responseEl = document.getElementById('pipeline-response');

    if (!pipelineName || !confirm(`Delete pipeline '${pipelineName}'?`)) return;

    try {
        // 4.0.413 — encodeURIComponent like activatePipeline (v4.0.146); names with `/`, `#`, `?` broke delete
        const response = await fetch(`/api/pipelines/${encodeURIComponent(pipelineName)}`, { method: 'DELETE' });
        const result = await response.json();

        if (response.ok) {
            responseEl.textContent = `Pipeline '${pipelineName}' deleted!`;
            responseEl.className = 'control-response success';
            document.getElementById('pipeline-name-input').value = '';
            refreshPipelineConfig();
        } else {
            responseEl.textContent = result.error || 'Failed to delete pipeline';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

async function createOrUpdateModel() {
    const modelName = document.getElementById('model-name-input').value.trim();
    const modelType = document.getElementById('model-type-input').value;
    const modelGradioName = document.getElementById('model-gradio-name-input').value;
    const modelConfidence = parseFloat(document.getElementById('model-confidence-input').value);
    const modelUrl = document.getElementById('model-url-input').value.trim();
    const responseEl = document.getElementById('model-response');

    if (!modelName || !modelUrl) {
        responseEl.textContent = 'Please fill in Model Name and URL';
        responseEl.className = 'control-response error';
        return;
    }

    // Generate model_id from name (lowercase, underscores) — or the edited model's own id
    const modelId = _modelIdFor(modelName);

    try {
        const response = await fetch('/api/models', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_id: modelId,
                name: modelName,
                model_type: modelType,
                model_name: modelGradioName,
                confidence_threshold: modelConfidence,
                inference_url: modelUrl
            })
        });

        const result = await response.json();
        if (response.ok) {
            responseEl.textContent = `Model '${modelName}' saved!`;
            responseEl.className = 'control-response success';
            refreshPipelineConfig();
        } else {
            responseEl.textContent = result.error || 'Failed to save model';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

async function deleteModel() {
    const modelName = document.getElementById('model-name-input').value.trim();
    const responseEl = document.getElementById('model-response');

    if (!modelName) {
        responseEl.textContent = 'Please enter a model name to delete';
        responseEl.className = 'control-response error';
        return;
    }

    const modelId = _modelIdFor(modelName);

    if (!confirm(`Delete model '${modelName}'?`)) return;

    try {
        const response = await fetch(`/api/models/${modelId}`, { method: 'DELETE' });
        const result = await response.json();

        if (response.ok) {
            responseEl.textContent = `Model '${modelName}' deleted!`;
            responseEl.className = 'control-response success';
            document.getElementById('model-name-input').value = '';
            refreshPipelineConfig();
        } else {
            responseEl.textContent = result.error || 'Failed to delete model';
            responseEl.className = 'control-response error';
        }
    } catch (error) {
        responseEl.textContent = 'Error: ' + error.message;
        responseEl.className = 'control-response error';
    }
    setTimeout(() => { responseEl.textContent = ''; responseEl.className = 'control-response'; }, 3000);
}

// Legacy compatibility - keep old function name
function refreshInferenceConfig() {
    refreshPipelineConfig();
}

// ===== Camera Discovery Functions =====
async function scanForCameras() {
    const subnet = document.getElementById('subnet-input').value.trim();
    const scanButton = document.getElementById('scan-button');
    const statusContainer = document.getElementById('discovery-status-container');
    const camerasContainer = document.getElementById('discovered-cameras-container');

    // Validate subnet
    if (!subnet || !/^\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(subnet)) {
        statusContainer.innerHTML = '<div class="discovery-status error">Invalid subnet format. Use format like: 192.168.0</div>';
        return;
    }

    // Disable button and show scanning status
    scanButton.disabled = true;
    scanButton.textContent = '🔄 Scanning...';
    statusContainer.innerHTML = '<div class="discovery-status scanning">⏳ Scanning network ' + subnet + '.0/24 for camera devices... (Quick port scan, ~30 seconds)</div>';
    camerasContainer.innerHTML = '';

    try {
        const response = await fetch('/api/cameras/discover', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ subnet })
        });

        const result = await response.json();

        if (response.ok && result.success) {
            statusContainer.innerHTML = `<div class="discovery-status success">✓ Scan complete! Found ${result.count} potential camera device(s) on subnet ${result.subnet}.0/24</div>`;

            if (result.cameras && result.cameras.length > 0) {
                displayDiscoveredCameras(result.cameras);
            } else {
                camerasContainer.innerHTML = '<p style="color: var(--text-secondary); text-align: center; padding: 20px;">No cameras found on this network. Check if cameras are powered on and connected to the network.</p>';
            }
        } else {
            statusContainer.innerHTML = `<div class="discovery-status error">❌ Error: ${result.error || 'Scan failed'}</div>`;
            camerasContainer.innerHTML = '';
        }
    } catch (error) {
        console.error('Discovery error:', error);
        statusContainer.innerHTML = `<div class="discovery-status error">❌ Error: ${error.message}</div>`;
        camerasContainer.innerHTML = '';
    } finally {
        scanButton.disabled = false;
        scanButton.textContent = '🔎 Scan Network';
    }
}

function displayDiscoveredCameras(cameras) {
    const container = document.getElementById('discovered-cameras-container');
    container.innerHTML = '<div class="discovered-cameras-list">' + cameras.map((cam, idx) => {
        const pathsHtml = cam.paths.map((p, pidx) => `
            <div style="margin-top: 10px; padding: 10px; background: #fff; border: 1px solid #e0e0e0; border-radius: 4px;">
                <div style="font-size: 11px; color: var(--text-secondary); font-family: monospace; margin-bottom: 5px;">Path ${pidx + 1}: ${_mveEsc(p.path)}</div>
                <div style="display: flex; gap: 10px; align-items: center;">
                    <input type="text" id="camera-${idx}-path-${pidx}-username" placeholder="Username" value="admin" style="padding: 6px; border: 1px solid #ddd; border-radius: 4px; font-size: 13px; width: 120px;">
                    <input type="password" id="camera-${idx}-path-${pidx}-password" placeholder="Password" style="padding: 6px; border: 1px solid #ddd; border-radius: 4px; font-size: 13px; width: 120px;">
                    <button class="test-camera-button" onclick="testCameraPath(${idx}, ${pidx}, ${_mveEsc(JSON.stringify(String(p.url || '')))}, ${_mveEsc(JSON.stringify(String(cam.ip || '')))}, ${_mveEsc(JSON.stringify(String(p.path || '')))})">
                        🎥 Test & Preview
                    </button>
                </div>
            </div>
        `).join('');

        return `
            <div class="discovered-camera-item" id="discovered-camera-${idx}" style="display: block; grid-template-columns: none;">
                <div style="margin-bottom: 10px;">
                    <div class="discovered-camera-ip">📹 ${_mveEsc(cam.ip)} (${_mveEsc(cam.protocol)}:${_mveEsc(cam.port)})</div>
                    <div style="font-size: 12px; color: var(--text-secondary); margin-top: 5px;">Found ${cam.paths.length} possible camera path(s) - test each with credentials:</div>
                </div>
                ${pathsHtml}
            </div>
        `;
    }).join('') + '</div>';
}

async function testCameraPath(camIdx, pathIdx, url, ip, path) {
    const username = document.getElementById(`camera-${camIdx}-path-${pathIdx}-username`).value.trim();
    const password = document.getElementById(`camera-${camIdx}-path-${pathIdx}-password`).value;
    const button = event.target;

    button.disabled = true;
    button.textContent = '⏳ Testing...';

    try {
        const response = await fetch('/api/cameras/test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url, username, password })
        });

        const result = await response.json();

        if (response.ok && result.success) {
            // Show camera preview (pass both display URL and full URL)
            showCameraPreview(ip, path, result.image, result.resolution, result.authenticated_url, result.full_url);
            button.textContent = '✓ Success!';
            button.style.background = '#218838';
            setTimeout(() => {
                button.textContent = '🎥 Test & Preview';
                button.style.background = '#28a745';
            }, 2000);
        } else {
            alert(`Camera test failed: ${result.error || 'Unable to connect'}\n\nTry checking:\n- Username and password are correct\n- This specific path works for your camera model\n- Camera is powered on and connected\n- Network connectivity`);
            button.textContent = '❌ Failed';
            button.style.background = '#dc3545';
            setTimeout(() => {
                button.textContent = '🎥 Test & Preview';
                button.style.background = '#28a745';
            }, 2000);
        }
    } catch (error) {
        console.error('Test error:', error);
        alert(`Error testing camera: ${error.message}`);
        button.textContent = '❌ Error';
        button.style.background = '#dc3545';
        setTimeout(() => {
            button.textContent = '🎥 Test & Preview';
            button.style.background = '#28a745';
        }, 2000);
    } finally {
        button.disabled = false;
    }
}

// Store current camera details for saving
let currentCameraDetails = null;

function showCameraPreview(ip, path, imageData, resolution, authenticatedUrl, fullUrl) {
    const modal = document.getElementById('camera-preview-modal');
    const title = document.getElementById('preview-camera-title');
    const info = document.getElementById('preview-camera-info');
    const image = document.getElementById('preview-camera-image');
    const nameInput = document.getElementById('save-camera-name');

    // Store camera details for saving (use fullUrl which has credentials)
    currentCameraDetails = {
        ip: ip,
        path: path,
        url: fullUrl || authenticatedUrl,  // Use full URL with credentials for saving
        resolution: resolution
    };

    // Auto-suggest camera name
    nameInput.value = `Camera ${ip}`;

    title.textContent = `Camera Preview - ${ip}`;
    info.innerHTML = `
        <div style="margin-bottom: 10px;">
            <strong>IP:</strong> ${ip}<br>
            <strong>Path:</strong> <span style="font-family: monospace; font-size: 12px;">${path}</span><br>
            <strong>URL:</strong> <span style="font-family: monospace; font-size: 12px;">${authenticatedUrl || 'N/A'}</span><br>
            <strong>Resolution:</strong> ${resolution.width} x ${resolution.height}
        </div>
    `;
    image.src = imageData;

    modal.style.display = 'flex';
}

function closeCameraPreview(event) {
    if (!event || event.target.id === 'camera-preview-modal') {
        document.getElementById('camera-preview-modal').style.display = 'none';
        currentCameraDetails = null;
    }
}

async function saveDiscoveredCamera() {
    if (!currentCameraDetails) {
        alert('No camera details available to save');
        return;
    }

    const nameInput = document.getElementById('save-camera-name');
    const cameraName = nameInput.value.trim() || `Camera ${currentCameraDetails.ip}`;
    const saveButton = document.getElementById('save-camera-button');

    saveButton.disabled = true;
    saveButton.textContent = '💾 Saving...';

    try {
        const response = await fetch('/api/cameras/save', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name: cameraName,
                ip: currentCameraDetails.ip,
                url: currentCameraDetails.url,
                path: currentCameraDetails.path,
                resolution: currentCameraDetails.resolution
            })
        });

        const result = await response.json();

        if (response.ok && result.success) {
            saveButton.textContent = '✓ Saved!';
            saveButton.style.background = '#28a745';

            // Show success message
            alert(`Camera "${cameraName}" saved successfully!\n\nYou can now use this camera in the Camera Monitoring section.`);

            // Refresh camera status to show the new camera
            setTimeout(() => {
                fetchCameraStatus();
                closeCameraPreview();
            }, 1000);
        } else {
            alert(`Failed to save camera: ${result.error || 'Unknown error'}`);
            saveButton.textContent = '💾 Save Camera';
            saveButton.style.background = '#007bff';
        }
    } catch (error) {
        console.error('Save error:', error);
        alert(`Error saving camera: ${error.message}`);
        saveButton.textContent = '💾 Save Camera';
        saveButton.style.background = '#007bff';
    } finally {
        saveButton.disabled = false;
    }
}

// Initial camera status fetch (SSE will handle updates)
fetchCameraStatus();

// Fetch and update inference stats
async function fetchInferenceStats() {
    try {
        const response = await fetch('/api/inference/stats');
        const data = await response.json();

        // Update state name
        const stateNameEl = document.getElementById('inference-state-name');
        if (stateNameEl) {
            const stateName = data.state_name || 'unknown';
            stateNameEl.textContent = stateName;
        }

        // Update service name
        const serviceNameEl = document.getElementById('inference-service-name');
        if (serviceNameEl) {
            serviceNameEl.textContent = data.service_type || '...';
        }

        // Update inference latency (per-frame processing time)
        const timeValueEl = document.getElementById('inference-time-value');
        if (timeValueEl) {
            if (data.avg_inference_time_ms > 0) {
                timeValueEl.textContent = data.avg_inference_time_ms + ' ms';
            } else {
                timeValueEl.textContent = 'N/A';
            }
        }

        // Update inference FPS (data.inference_fps is already in FPS from backend)
        // v4.0.87 — 0.0 is a valid measurement (processing is happening, just at low rate).
        // Only show N/A when the field is genuinely missing / null / non-numeric.
        const inferenceFpsValueEl = document.getElementById('inference-fps-value');
        if (inferenceFpsValueEl) {
            const rawInf = data.inference_fps;
            if (rawInf !== undefined && rawInf !== null && !isNaN(parseFloat(rawInf))) {
                const infFps = parseFloat(rawInf);
                inferenceFpsValueEl.textContent = infFps.toFixed(2) + ' FPS';

                // Color-code based on FPS performance
                if (infFps >= 10) {
                    inferenceFpsValueEl.style.color = 'var(--success-color)';
                } else if (infFps >= 3) {
                    inferenceFpsValueEl.style.color = '#FFA500';
                } else if (infFps >= 1) {
                    inferenceFpsValueEl.style.color = 'var(--warning-color)';
                } else {
                    inferenceFpsValueEl.style.color = 'var(--danger-color)';
                }

                // Trigger inference heartbeat animation (only when non-zero)
                if (infFps > 0) pulseHeartbeat('inference-heartbeat');
            } else {
                inferenceFpsValueEl.textContent = 'N/A';
            }
        }

        // Update capture FPS (based on camera capture rate)
        // v4.0.87 — same treatment: 0.0 is a valid reading, only show N/A when missing.
        const captureFpsValueEl = document.getElementById('capture-fps-value');
        if (captureFpsValueEl) {
            const rawCap = data.capture_fps;
            if (rawCap !== undefined && rawCap !== null && !isNaN(parseFloat(rawCap))) {
                const capFps = parseFloat(rawCap);
                captureFpsValueEl.textContent = capFps.toFixed(2) + ' FPS';
                if (capFps > 0) { pulseHeartbeat('capture-heartbeat'); pulseHeartbeat('capture-heartbeat-fps'); }
            } else {
                captureFpsValueEl.textContent = 'N/A';
            }
        }

        // Queue Status Monitoring - Compare Capture vs Inference FPS
        updateQueueStatus(data);
    } catch (error) {
        console.error('Error fetching inference stats:', error);
    }
}

// Queue Status Monitor - Shows autoscaler level + worker counts + system capacity
function updateQueueStatus(data) {
    const queueBar = document.getElementById('queue-status-bar');
    const queueIcon = document.getElementById('queue-icon');
    const queueMessage = document.getElementById('queue-message');
    const queueRatio = document.getElementById('queue-ratio');

    if (!queueBar) return;

    const as = data.autoscaler || {};
    const sc = data.system_capacity || {};
    const diskLvl = as.disk_level || '—';
    const infLvl = as.inf_level || '—';
    const diskW = as.disk_writers || 0;
    const infW = as.inference_workers || 0;
    const diskPct = as.disk_queue_pct || 0;
    const diskQLen = as.disk_queue_len || 0;
    const diskQMax = as.disk_queue_max || 2000;
    const infQ = as.inf_queue_len || 0;
    const infQMax = as.inf_queue_max || 1000;
    const infHot = as.inf_hot || 0;
    const infCold = as.inf_cold || 0;
    const maxDiskW = sc.max_disk_writers || 32;
    const maxInfW = sc.max_inference_workers || 24;
    const cpuCores = sc.cpu_physical || '?';
    const cpuLogical = sc.cpu_logical || '?';
    const ramGB = sc.ram_total_gb || '?';

    // Determine worst level between disk and inference
    const levels = { 'OK': 0, 'WARNING': 1, 'CRITICAL': 2 };
    let worstScore = Math.max(levels[diskLvl] || 0, levels[infLvl] || 0);

    // Also check FPS ratio: if inference is significantly slower than capture, flag it
    const infFps = data.inference_fps || 0;
    const capFps = data.capture_fps || 0;
    let fpsWarning = '';
    if (infFps > 0 && capFps > 0) {
        const ratio = capFps / infFps;
        if (ratio > 10) {
            worstScore = Math.max(worstScore, 2);
            fpsWarning = ` — Cap/Inf ratio: ${ratio.toFixed(0)}x`;
        } else if (ratio > 3) {
            worstScore = Math.max(worstScore, 1);
            fpsWarning = ` — Cap/Inf ratio: ${ratio.toFixed(1)}x`;
        }
    }

    queueBar.style.display = 'flex';

    if (worstScore >= 2) {
        // CRITICAL
        queueBar.style.background = 'rgba(239, 68, 68, 0.2)';
        queueBar.style.border = '1px solid var(--danger-color)';
        queueBar.style.color = 'var(--danger-color)';
        queueIcon.textContent = '🚨';
        const critReason = fpsWarning ? 'inference too slow' + fpsWarning : (diskPct > 25 ? `disk queue ${diskPct}%` : `${infHot} urgent frames waiting`);
        queueMessage.textContent = 'CRITICAL — ' + critReason;
    } else if (worstScore >= 1) {
        // WARNING
        queueBar.style.background = 'rgba(251, 191, 36, 0.2)';
        queueBar.style.border = '1px solid var(--warning-color)';
        queueBar.style.color = 'var(--warning-color)';
        queueIcon.textContent = '⚠️';
        const warnReason = fpsWarning ? 'inference falling behind' + fpsWarning : (diskPct > 5 ? `disk queue ${diskPct}%` : `${infHot} urgent frames waiting`);
        queueMessage.textContent = 'WARNING — ' + warnReason;
    } else {
        // OK
        queueBar.style.background = 'rgba(34, 197, 94, 0.2)';
        queueBar.style.border = '1px solid var(--success-color)';
        queueBar.style.color = 'var(--success-color)';
        queueIcon.textContent = '✓';
        queueMessage.textContent = 'OK — inference keeping up';
    }

    // (Chart counts are drawn directly on the canvas by updateQueueChart / updateInfQueueChart)

    // Update queue usage charts
    updateQueueChart('disk-queue-chart', _diskQueueHistory, diskQLen, diskQMax, '#3b82f6');
    updateInfQueueChart('inf-queue-chart', _infHotHistory, _infColdHistory, infHot, infCold, infQMax);
}

// Queue history buffers for charts (60 data points = ~60 seconds of history)
const _diskQueueHistory = [];
const _infHotHistory = [];
const _infColdHistory = [];
const _QUEUE_HISTORY_MAX = 60;

function updateQueueChart(canvasId, history, currentValue, maxValue, color) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    // Push new value as percentage
    const pct = maxValue > 0 ? (currentValue / maxValue) * 100 : 0;
    history.push(pct);
    if (history.length > _QUEUE_HISTORY_MAX) history.shift();

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(canvas.offsetWidth * dpr);
    const targetH = Math.round(50 * dpr);
    // Only resize if dimensions changed — avoids expensive layout recalc
    if (canvas.width !== targetW) canvas.width = targetW;
    if (canvas.height !== targetH) canvas.height = targetH;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (history.length < 2) return;

    const stepX = w / (_QUEUE_HISTORY_MAX - 1);

    // Fill area
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < history.length; i++) {
        const x = (i + _QUEUE_HISTORY_MAX - history.length) * stepX;
        const y = h - (history[i] / 100) * h;
        ctx.lineTo(x, y);
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fillStyle = color + '33';
    ctx.fill();

    // Line
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
        const x = (i + _QUEUE_HISTORY_MAX - history.length) * stepX;
        const y = h - (history[i] / 100) * h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();

    // Current value text (bottom-right)
    ctx.fillStyle = color;
    ctx.font = `${9 * dpr}px Inter, sans-serif`;
    ctx.textAlign = 'right';
    ctx.fillText(`${currentValue}/${maxValue}`, w - 4, h - 4);
}

function updateInfQueueChart(canvasId, hotHistory, coldHistory, hotVal, coldVal, maxVal) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const hotPct = maxVal > 0 ? (hotVal / maxVal) * 100 : 0;
    const coldPct = maxVal > 0 ? (coldVal / maxVal) * 100 : 0;
    hotHistory.push(hotPct);
    coldHistory.push(coldPct);
    if (hotHistory.length > _QUEUE_HISTORY_MAX) hotHistory.shift();
    if (coldHistory.length > _QUEUE_HISTORY_MAX) coldHistory.shift();

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(canvas.offsetWidth * dpr);
    const targetH = Math.round(50 * dpr);
    // Only resize if dimensions changed — avoids expensive layout recalc
    if (canvas.width !== targetW) canvas.width = targetW;
    if (canvas.height !== targetH) canvas.height = targetH;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (hotHistory.length < 2) return;
    const stepX = w / (_QUEUE_HISTORY_MAX - 1);
    const len = hotHistory.length;

    // Cold area (blue, bottom layer — stacked under hot)
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < len; i++) {
        const x = (i + _QUEUE_HISTORY_MAX - len) * stepX;
        const y = h - ((coldHistory[i] + hotHistory[i]) / 100) * h;
        ctx.lineTo(x, y);
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fillStyle = '#3b82f633';
    ctx.fill();

    // Hot area (red/orange, top layer)
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < len; i++) {
        const x = (i + _QUEUE_HISTORY_MAX - len) * stepX;
        const y = h - (hotHistory[i] / 100) * h;
        ctx.lineTo(x, y);
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fillStyle = '#ef444466';
    ctx.fill();

    // Hot line
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
        const x = (i + _QUEUE_HISTORY_MAX - len) * stepX;
        const y = h - (hotHistory[i] / 100) * h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();

    // Labels (bottom-right)
    ctx.font = `${9 * dpr}px Inter, sans-serif`;
    ctx.textAlign = 'right';
    ctx.fillStyle = '#ef4444';
    ctx.fillText(`🔥${hotVal}`, w - 4, h - 14 * dpr);
    ctx.fillStyle = '#3b82f6';
    ctx.fillText(`❄${coldVal}`, w - 4, h - 4);
}

// Heartbeat pulse animation
function pulseHeartbeat(elementId) {
    const heartbeat = document.getElementById(elementId);
    if (!heartbeat) return;

    // Fade in quickly, fade out slowly
    heartbeat.style.transition = 'opacity 0.15s ease-in';
    heartbeat.style.opacity = '1';

    setTimeout(() => {
        heartbeat.style.transition = 'opacity 0.5s ease-out';
        heartbeat.style.opacity = '0';
    }, 150);
}


// Color based on usage percentage: green → yellow → red
function usageColor(pct) {
    if (pct < 50) return '#4ade80';   // green
    if (pct < 75) return '#facc15';   // yellow
    if (pct < 90) return '#fb923c';   // orange
    return '#f87171';                  // red
}

// 4.0.477 — CPU / RAM / Disk are bars inside the queue box now.
function _setSysBar(id, pct) {
    const el = document.getElementById(id);
    if (!el) return;
    const v = Math.max(0, Math.min(100, Number(pct) || 0));
    el.style.width = v + '%';
    el.style.background = usageColor(v);
}

// Fetch and update system metrics
async function fetchSystemMetrics() {
    try {
        const response = await fetch('/api/system/metrics');
        const data = await response.json();

        // Update CPU
        const cpuValueEl = document.getElementById('system-cpu-value');
        const cpuCoresEl = document.getElementById('system-cpu-cores');
        if (cpuValueEl && data.cpu) {
            cpuValueEl.textContent = `${data.cpu.percent}%`;
            cpuValueEl.style.color = usageColor(data.cpu.percent);
            _setSysBar('system-cpu-bar', data.cpu.percent);  // 4.0.477
            if (cpuCoresEl) {
                cpuCoresEl.textContent = `${data.cpu.cores_logical} ${t('cores')}`;
            }
        }

        // Update RAM
        const ramValueEl = document.getElementById('system-ram-value');
        const ramDetailsEl = document.getElementById('system-ram-details');
        if (ramValueEl && data.memory) {
            ramValueEl.textContent = `${data.memory.percent}%`;
            ramValueEl.style.color = usageColor(data.memory.percent);
            _setSysBar('system-ram-bar', data.memory.percent);  // 4.0.477
            if (ramDetailsEl) {
                ramDetailsEl.textContent = `${data.memory.used_gb}GB / ${data.memory.total_gb}GB`;
            }
        }

        // Update Disk
        const diskValueEl = document.getElementById('system-disk-value');
        const diskDetailsEl = document.getElementById('system-disk-details');
        if (diskValueEl && data.disk) {
            diskValueEl.textContent = `${data.disk.percent}%`;
            diskValueEl.style.color = usageColor(data.disk.percent);
            _setSysBar('system-disk-bar', data.disk.percent);  // 4.0.477
            if (diskDetailsEl) {
                diskDetailsEl.textContent = `${data.disk.free_gb}GB free`;
            }
        }
    } catch (error) {
        console.error('Error fetching system metrics:', error);
    }
}

// ---------------------------------------------------------------------------
// 4.0.477 — AI notifications box (replaces the System box). Backend: /api/ai_watch/**.
// The AI watch posts notes about the line; the operator's 👍 / 👎 (+ optional "why")
// is stored and used to tune what it reports next (rule thresholds, muted kinds, and
// the memory the AI review reads).
// ---------------------------------------------------------------------------
const _aiNotif = { items: [], noteOpen: null };
function _anEsc(x) { return String(x == null ? '' : x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function _anTr(key, fallback) { try { const v = t(key); return (v && v !== key) ? v : fallback; } catch (e) { return fallback; } }
function _anAgo(iso) {
    const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (s < 60) return _anTr('ai_notif_now', 'now');
    if (s < 3600) return Math.floor(s / 60) + 'm';
    if (s < 86400) return Math.floor(s / 3600) + 'h';
    return Math.floor(s / 86400) + 'd';
}
const _AN_SEV = {
    critical: { icon: '🚨', color: 'var(--danger-color)', bg: 'rgba(239,68,68,0.12)' },
    warning:  { icon: '⚠️', color: 'var(--warning-color)', bg: 'rgba(251,191,36,0.10)' },
    learn:    { icon: '🎓', color: '#a78bfa', bg: 'rgba(139,92,246,0.12)' },
    info:     { icon: '💡', color: 'var(--primary-color)', bg: 'rgba(59,130,246,0.10)' },
};

// 4.0.478 — Review box rendering. The box lists the newest open items (each with its own
// Review button); hovering / focusing the box rolls the rest down in place (4.0.485).
// "Open" = a review frame without a decision, or any other note not rated yet.
function _anIsOpen(n) {
    if (_aiNeedsFix(n)) return true;
    return n.kind === 'review_detection' ? (!n.verdict && !n.vote) : !n.vote;
}
// 4.0.482 — the decision says the model got this frame wrong → ask the operator to fix the
// boxes in the annotation editor (the same one the Charts tab opens). "Box is wrong / missed a
// defect" always asks; "Not a real defect" asks only when the frame still has other boxes
// (otherwise nothing is left to send to the AI Trainer). Same rule as NEEDS_FIX_SQL in
// routers/ai_watch.py. Cleared once the fix is sent (boxes_fixed_at).
function _aiNeedsFix(n) {
    if (!n || n.kind !== 'review_detection' || !n.verdict || n.boxes_fixed_at) return false;
    if (!n.meta || !n.meta.image_path) return false;
    // same 7-day window as the server's to_fix count (older frames get pruned from disk)
    if (n.time && Date.now() - new Date(n.time).getTime() > 7 * 86400000) return false;
    const r = Array.isArray(n.reasons) ? n.reasons : [];
    if (r.includes('wrong_box')) return true;
    const others = Array.isArray(n.meta.frame_detections) ? n.meta.frame_detections.length : 0;
    return r.includes('not_defect') && others > 1;
}
const _AN_VERDICT = {
    ok:      { lbl: 'OK',      key: 'ai_review_ok',     color: 'var(--success-color)' },
    grade_b: { lbl: 'Grade B', key: 'ai_review_grade_b', color: 'var(--warning-color)' },
    reject:  { lbl: 'Reject',  key: 'ai_review_reject',  color: 'var(--danger-color)' },
};
function _anThumb(n, size) {
    if (!n.image_path) {
        const sev = _AN_SEV[n.severity] || _AN_SEV.info;
        return `<div style="flex:0 0 auto; width:${size}px; height:${size}px; border-radius:3px; background:${sev.bg}; border:1px solid ${sev.color}; display:flex; align-items:center; justify-content:center; font-size:${Math.round(size / 2.2)}px;">${sev.icon}</div>`;
    }
    // old frames can be pruned from disk: show an empty frame instead of a broken image
    return `<img src="/api/raw_image/${encodeURI(n.image_path)}" loading="lazy" alt="" data-gone="${_anEsc(_anTr('ai_review_img_gone', 'Image no longer on disk'))}" onerror="this.onerror=null; this.src='data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'; this.style.background='rgba(148,163,184,0.15)'; this.title=this.dataset.gone;" style="flex:0 0 auto; width:${size}px; height:${size}px; object-fit:cover; border-radius:3px; border:1px solid rgba(148,163,184,0.35); display:block;">`;
}
function _anStatusTag(n, big) {
    if (n.verdict && _AN_VERDICT[n.verdict]) {
        const v = _AN_VERDICT[n.verdict];
        // the narrow box already shows the "Fix boxes" button: the tag only in the wide panel
        const fix = (big && _aiNeedsFix(n)) ? ` <span style="color:var(--warning-color); white-space:nowrap;">· ✏️ ${_anEsc(_anTr('ai_review_fix_needed', 'fix boxes'))}</span>`
                  : (n.boxes_fixed_at ? ` <span style="color:var(--success-color); white-space:nowrap;">· ✓ ${_anEsc(_anTr('ai_review_fixed', 'boxes fixed'))}</span>` : '');
        return `<span style="color:${v.color}; font-weight:700; white-space:nowrap;">${_anEsc(_anTr(v.key, v.lbl))}</span>${fix}`;
    }
    if (n.vote > 0) return '<span style="white-space:nowrap;">👍</span>';
    if (n.vote < 0) return '<span style="white-space:nowrap;">👎</span>';
    return '';
}
function _anItemHtml(n, big) {
    const size = big ? 56 : 30;
    const open = _anIsOpen(n);
    const needsFix = _aiNeedsFix(n);
    const btnLbl = needsFix ? '✏️ ' + _anTr('ai_review_fix_btn', 'Fix boxes') : (open ? _anTr('ai_review_btn', 'Review') : _anTr('ai_review_open', 'Open'));
    const sub = big ? `<div style="color:var(--text-secondary); font-size:10px; margin-top:1px; line-height:1.35; overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;">${_anEsc(n.body)}</div>` : '';
    const tag = _anStatusTag(n, big);
    return `<div class="ai-rq-item" title="${_anEsc(n.title + (n.body ? ' — ' + n.body : ''))}" style="${open ? '' : 'opacity:0.7;'}">
        ${_anThumb(n, size)}
        <div style="flex:1; min-width:0;">
            <div style="font-weight:700; ${big ? 'font-size:11px;' : 'white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'}" title="${_anEsc(n.title)}">${_anEsc(n.title)}</div>
            <div style="color:var(--text-secondary); font-size:${big ? 10 : 8}px; display:flex; gap:5px;">${_anAgo(n.time)}${n.source === 'ai' ? ' · 🤖' : ''}${tag ? ' · ' + tag : ''}</div>
            ${sub}
        </div>
        <button type="button" class="ai-rq-btn" onclick="event.stopPropagation(); ${needsFix ? 'aiReviewFixBoxes' : 'aiReviewOpen'}(${Number(n.id)})" style="${big ? 'font-size:11px; padding:5px 10px;' : ''}${needsFix ? 'background:var(--warning-color); color:#1e293b;' : (open ? '' : 'background:rgba(148,163,184,0.35);')}">${_anEsc(btnLbl)}</button>
    </div>`;
}
function _anRender() {
    // 4.0.485 — the two newest items stay in the box; the rest roll DOWN in place on hover
    // (#ai-notif-more-list inside .rq-extra), like the Encoder box. The badge = items waiting.
    const list = document.getElementById('ai-notif-list');
    const moreList = document.getElementById('ai-notif-more-list');
    const hint = document.getElementById('ai-notif-more-hint');
    const pend = document.getElementById('ai-review-pending');
    if (!list) return;
    const items = _aiNotif.items;
    const waiting = items.filter(_anIsOpen).length;
    if (pend) { pend.textContent = String(waiting); pend.style.display = waiting ? 'inline-block' : 'none'; }
    if (!items.length) {
        list.innerHTML = '<div style="color:var(--text-secondary); font-size:9px; padding:4px 2px;">'
            + _anEsc(_anTr('ai_notif_empty', 'Nothing to review yet. MVE checks the line every few minutes.')) + '</div>';
        if (moreList) moreList.innerHTML = '';
        if (hint) hint.textContent = '';
        return;
    }
    // items waiting for you first (newest first inside each group), then the answered ones
    const sorted = items.slice().sort((x, y) => (_anIsOpen(y) - _anIsOpen(x)) || (new Date(y.time) - new Date(x.time)));
    const shortList = sorted.slice(0, 2), rest = sorted.slice(2);
    list.innerHTML = shortList.map(n => _anItemHtml(n, false)).join('');
    if (moreList) moreList.innerHTML = rest.map(n => _anItemHtml(n, false)).join('');
    if (hint) hint.textContent = rest.length ? `⋯ ${rest.length} ${_anTr('ai_review_more', 'more')}` : '';
}

async function fetchAiNotifications() {
    try {
        const r = await fetch('/api/ai_watch/notifications?limit=30');
        if (!r.ok) return;
        const d = await r.json();
        _aiNotif.items = d.items || [];
        const st = document.getElementById('ai-review-stats');
        if (st) st.textContent = _anTr('ai_review_today', 'Reviewed today') + ': ' + (d.reviewed_today || 0)
            + (d.to_fix ? ' · ✏️ ' + _anTr('ai_review_to_fix', 'to fix') + ': ' + d.to_fix : '');
        // keep an open "why?" input from being wiped by the refresh
        if (_aiNotif.noteOpen && document.activeElement && document.activeElement.id === 'ai-notif-note-' + _aiNotif.noteOpen) return;
        _anRender();
    } catch (e) { /* box stays as it was */ }
}

async function fetchAiLearning() {
    try {
        const d = await (await fetch('/api/ai_watch/learning')).json();
        const k = d.kinds || {};
        let up = 0, down = 0; const muted = [];
        Object.keys(k).forEach(x => { up += k[x].up || 0; down += k[x].down || 0; if (k[x].muted) muted.push(k[x].label); });
        const el = document.getElementById('ai-notif-learn');
        if (el) {
            // 4.0.485 — shown in the rolled-down part of the Review box, as a sentence
            el.textContent = (up + down) ? `🎓 ${_anTr('ai_notif_learned', 'MVE learned from your answers')}: ${up} 👍 · ${down} 👎` : '';
            el.title = _anTr('ai_notif_learn_tip', 'Ratings the AI has learned from (last 60 days).')
                + (muted.length ? '\n' + _anTr('ai_notif_muted', 'Muted after your feedback') + ': ' + muted.join(', ') : '');
        }
    } catch (e) { }
}

async function aiNotifVote(id, vote) {
    const n = _aiNotif.items.find(x => x.id === id);
    if (n && n.vote === vote) vote = 0;                         // click again = undo
    try {
        await fetch(`/api/ai_watch/notifications/${id}/feedback`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vote }) });
    } catch (e) { }
    if (n) { n.vote = vote; n.read = true; }
    _aiNotif.noteOpen = vote ? id : null;
    _anRender();
    const inp = document.getElementById('ai-notif-note-' + id);
    if (inp) inp.focus();
    fetchAiLearning();
}

async function aiNotifSaveNote(id) {
    const inp = document.getElementById('ai-notif-note-' + id);
    const n = _aiNotif.items.find(x => x.id === id);
    const note = inp ? inp.value.trim() : '';
    if (note && n) {
        try {
            await fetch(`/api/ai_watch/notifications/${id}/feedback`, {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vote: n.vote, note }) });
            n.note = note;
        } catch (e) { }
    }
    _aiNotif.noteOpen = null;
    _anRender();
}

async function aiNotifToTrainer(id) {
    const n = _aiNotif.items.find(x => x.id === id);
    const b = document.getElementById('ai-notif-tr-' + id);
    if (!n || !n.meta) return;
    if (b) { b.disabled = true; b.textContent = '…'; }
    let ok = false, err = '';
    try {
        const r = await fetch('/api/ai_trainer/upload', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_path: n.meta.image_path, class_name: n.meta['class'] || '',
                                   shipment: n.meta.shipment || '', camera: n.meta.camera || '' }) });
        const d = await r.json().catch(() => ({}));
        ok = r.ok && d.success !== false; err = d.error || ('HTTP ' + r.status);
    } catch (e) { err = e.message; }
    if (b) { b.textContent = ok ? '✓ ' + _anTr('ai_notif_sent', 'sent') : '✗ ' + err; b.title = err; }
}

async function aiNotifRun(aiReview) {
    const b = document.getElementById(aiReview ? 'ai-notif-review' : 'ai-notif-run');
    const orig = b ? b.textContent : '';
    if (b) { b.disabled = true; b.textContent = '…'; }
    try {
        await fetch('/api/ai_watch/run', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                           body: JSON.stringify({ ai_review: !!aiReview }) });
    } catch (e) { }
    if (b) { b.disabled = false; b.textContent = orig; }
    fetchAiNotifications();
}

async function aiNotifReadAll() {
    try { await fetch('/api/ai_watch/notifications/read_all', { method: 'POST' }); } catch (e) { }
    fetchAiNotifications();
}

// ---------------------------------------------------------------------------
// 4.0.478 — Review window. Opens from the Review button of a queue item. Shows the
// SAVED frame (raw / annotated), what the model measured and its confidence, and takes
// the operator's decision (OK / Grade B / Reject + one-tap reasons + note). Other notes
// get 👍 / 👎 + note. Keys: 1 OK · 2 Grade B · 3 Reject · Esc close. The live view and
// the line keep running; nothing here touches cameras, capture or the ejector.
// ---------------------------------------------------------------------------
const _AN_REASONS = [
    ['near_edge', 'ai_reason_near_edge', 'Too close to the edge'],
    ['too_big', 'ai_reason_too_big', 'Too big'],
    ['too_many', 'ai_reason_too_many', 'Too many in one place'],
    ['strict_customer', 'ai_reason_strict', 'Strict customer'],
    ['not_defect', 'ai_reason_not_defect', 'Not a real defect'],
    ['wrong_box', 'ai_reason_wrong_box', 'Box is wrong / missed a defect'],   // 4.0.482
];
const _aiRev = { id: null, reasons: new Set(), annotated: true, busy: false, askFix: false };

function _aiRevEl() {
    let el = document.getElementById('ai-review-modal');
    if (!el) {
        el = document.createElement('div');
        el.id = 'ai-review-modal';
        el.style.cssText = 'display:none; position:fixed; inset:0; background:rgba(2,6,23,0.72); z-index:10000; align-items:center; justify-content:center; padding:20px;';
        el.addEventListener('click', e => { if (e.target === el) aiReviewClose(); });
        document.body.appendChild(el);
    }
    return el;
}
function _aiRevKey(e) {
    const el = document.getElementById('ai-review-modal');
    if (!el || el.style.display === 'none') return;
    const ann = document.getElementById('annotate-modal');      // 4.0.482 — editor on top owns the keys
    if (ann && ann.style.display !== 'none') return;
    const tag = (e.target && e.target.tagName) || '';
    // capture phase: while the window is open, dashboard shortcuts (e.g. F = fullscreen)
    // must not fire underneath it. Typing in the note box is left alone.
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); aiReviewClose(); return; }
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;          // typing a note
    if (e.key !== 'Tab') e.stopPropagation();
    const n = _aiNotif.items.find(x => x.id === _aiRev.id);
    if (!n || n.kind !== 'review_detection') return;
    const map = { '1': 'ok', '2': 'grade_b', '3': 'reject' };
    if (map[e.key]) { e.preventDefault(); aiReviewDecide(map[e.key]); }
}
function _aiRevFact(k, v) {
    return `<div style="display:flex; justify-content:space-between; gap:10px; padding:4px 0; border-bottom:1px solid rgba(51,65,85,0.5);"><span style="color:var(--text-secondary);">${_anEsc(k)}</span><strong style="text-align:right; word-break:break-word;">${_anEsc(v)}</strong></div>`;
}
function _aiRevRender() {
    const el = _aiRevEl();
    const n = _aiNotif.items.find(x => x.id === _aiRev.id);
    if (!n) { aiReviewClose(); return; }
    const m = n.meta || {};
    const isReview = n.kind === 'review_detection';
    const sev = _AN_SEV[n.severity] || _AN_SEV.info;
    const path = n.image_path ? encodeURI(n.image_path) : '';
    const imgSrc = path ? (isReview && _aiRev.annotated ? `/api/render_detected/${path}` : `/api/raw_image/${path}`) : '';
    const imgPane = path ? `
        <div style="flex:999 1 480px; min-width:0; background:#111; position:relative; min-height:360px; display:flex; align-items:center; justify-content:center;">
            <img src="${imgSrc}" alt="${_anEsc(n.title)}" onerror="this.style.display='none'; this.nextElementSibling.style.display='block'; var f=document.getElementById('ai-review-fix-wrap'); if(f) f.style.display='none';" style="display:block; max-width:100%; max-height:calc(100vh - 80px); object-fit:contain;">
            <div style="display:none; color:#cbd5e1; font-size:13px; text-align:center; padding:20px; max-width:320px;">🖼️ ${_anEsc(_anTr('ai_review_img_gone_long', 'This frame is no longer on disk (old images are removed to free space). You can still decide from the details.'))}</div>
            <div style="position:absolute; left:10px; top:10px; background:rgba(0,0,0,0.75); color:#fff; font-size:12px; padding:4px 8px; border-radius:4px;">${_anEsc(_anTr('ai_review_saved_frame', 'Saved frame · the live view keeps running'))}</div>
            ${isReview ? `<div style="position:absolute; left:10px; bottom:10px; display:flex; gap:6px;">
                <button type="button" onclick="aiReviewToggleImg()" style="background:rgba(0,0,0,0.75); color:#fff; border:1px solid #444; border-radius:4px; padding:4px 9px; font-size:12px; cursor:pointer;">${_anEsc(_aiRev.annotated ? _anTr('ai_review_show_raw', 'Show raw') : _anTr('ai_review_show_annotated', 'Show annotated'))}</button>
                <a href="/api/raw_image/${path}" target="_blank" rel="noopener" style="background:rgba(0,0,0,0.75); color:#fff; border:1px solid #444; border-radius:4px; padding:4px 9px; font-size:12px; text-decoration:none;">↗</a>
            </div>` : ''}
        </div>` : '';
    let facts = '';
    if (isReview) {
        const conf = Number(m.confidence);
        const b = m.box;
        const others = Array.isArray(m.frame_detections) ? m.frame_detections : [];
        const counts = {};
        others.forEach(d => { if (d && d.name && String(d.name)[0] !== '_') counts[d.name] = (counts[d.name] || 0) + 1; });
        const inFrame = Object.keys(counts).sort((a, c) => counts[c] - counts[a]).slice(0, 6).map(k => `${k} ×${counts[k]}`).join(', ');
        const when = m.frame_time || n.time;
        facts = [
            _aiRevFact(_anTr('ai_review_f_detection', 'Detection'), `${m['class'] || '?'}` + (Number.isFinite(conf) ? ` · ${Math.round(conf * 100)}%` : '')),
            b ? _aiRevFact(_anTr('ai_review_f_box', 'Box size'), `${Math.round(b.xmax - b.xmin)} × ${Math.round(b.ymax - b.ymin)} px`) : '',
            _aiRevFact(_anTr('ai_review_f_camera', 'Camera'), m.camera != null && m.camera !== '' ? String(m.camera) : '?'),
            _aiRevFact(_anTr('ai_review_f_time', 'Time'), when ? new Date(when).toLocaleString() : '-'),
            m.shipment ? _aiRevFact(_anTr('shipment', 'Shipment'), m.shipment) : '',
            m.encoder != null ? _aiRevFact(_anTr('encoder', 'Encoder'), String(m.encoder)) : '',
            inFrame ? _aiRevFact(_anTr('ai_review_f_frame', 'In this frame'), inFrame) : '',
        ].join('');
    }
    const confPct = Number.isFinite(Number(m.confidence)) ? Math.round(Number(m.confidence) * 100) : null;
    const suggestion = isReview
        ? `<div style="border-inline-start:4px solid var(--primary-color); background:rgba(59,130,246,0.12); border-radius:6px; padding:8px 10px; font-size:12px; line-height:1.5;">
               🤖 ${_anEsc(_anTr('ai_review_unsure', 'The model was unsure'))}${confPct != null ? ` (${confPct}%)` : ''}. ${_anEsc(_anTr('ai_review_teach', 'Your decision is saved with this frame and teaches MVE how your factory decides.'))}
           </div>`
        : `<div style="color:var(--text-secondary); font-size:12px; line-height:1.5; white-space:pre-wrap;">${_anEsc(n.body)}</div>`;
    const vBtn = (v, bg, fg, label, num) => {
        const on = n.verdict === v;
        return `<button type="button" onclick="aiReviewDecide('${v}')" ${_aiRev.busy ? 'disabled' : ''} style="height:46px; border:${on ? '3px solid #fff' : '0'}; border-radius:6px; background:${bg}; color:${fg}; font-weight:800; font-size:14px; cursor:pointer;">${label} <span style="opacity:0.6; font-size:10px;">${num}</span></button>`;
    };
    const decide = isReview ? `
        <div>
            <div style="font-size:11px; color:var(--text-secondary); margin-bottom:5px;">${_anEsc(_anTr('ai_review_your_decision', 'Your decision'))}</div>
            <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:6px;">
                ${vBtn('ok', 'var(--success-color)', '#fff', '✓ ' + _anEsc(_anTr('ai_review_ok', 'OK')), '1')}
                ${vBtn('grade_b', 'var(--warning-color)', '#1e293b', _anEsc(_anTr('ai_review_grade_b', 'Grade B')), '2')}
                ${vBtn('reject', 'var(--danger-color)', '#fff', '✕ ' + _anEsc(_anTr('ai_review_reject', 'Reject')), '3')}
            </div>
        </div>
        <div>
            <div style="font-size:11px; color:var(--text-secondary); margin-bottom:5px;">${_anEsc(_anTr('ai_review_why', 'Why? (optional)'))}</div>
            <div style="display:flex; flex-wrap:wrap; gap:5px;">
                ${_AN_REASONS.map(([k, key, def]) => {
                    const on = _aiRev.reasons.has(k);
                    return `<button type="button" aria-pressed="${on}" onclick="aiReviewToggleReason('${k}')" style="min-height:28px; padding:0 9px; border-radius:999px; font-size:11px; cursor:pointer; ${on ? 'background:var(--primary-color); color:#fff; border:1px solid var(--primary-color);' : 'background:transparent; color:var(--text-primary); border:1px solid rgba(148,163,184,0.5);'}">${_anEsc(_anTr(key, def))}</button>`;
                }).join('')}
            </div>
        </div>` : `
        <div style="display:flex; gap:6px;">
            <button type="button" onclick="aiReviewVote(1)" style="flex:1; height:40px; border-radius:6px; cursor:pointer; font-weight:700; ${n.vote > 0 ? 'background:var(--success-color); color:#fff; border:0;' : 'background:transparent; color:var(--text-primary); border:1px solid rgba(148,163,184,0.5);'}">👍 ${_anEsc(_anTr('ai_notif_useful', 'Useful / correct'))}</button>
            <button type="button" onclick="aiReviewVote(-1)" style="flex:1; height:40px; border-radius:6px; cursor:pointer; font-weight:700; ${n.vote < 0 ? 'background:var(--danger-color); color:#fff; border:0;' : 'background:transparent; color:var(--text-primary); border:1px solid rgba(148,163,184,0.5);'}">👎 ${_anEsc(_anTr('ai_notif_not_useful', 'Not useful / wrong'))}</button>
        </div>`;
    const trainer = (isReview && m.image_path)
        ? `<button type="button" onclick="aiNotifToTrainer(${Number(n.id)})" id="ai-notif-tr-${Number(n.id)}" style="border:none; background:linear-gradient(135deg,#8b5cf6,#6d28d9); color:#fff; border-radius:4px; font-size:11px; padding:5px 10px; cursor:pointer;">📤 ${_anEsc(_anTr('ai_notif_to_trainer', 'AI Trainer'))}</button>` : '';
    // 4.0.482 — fix the boxes in the annotation editor (same editor as the Charts tab).
    const canFix = isReview && !!m.image_path;
    let fixBlock = '';
    if (canFix) {
        const fixBtn = `<button type="button" onclick="aiReviewFixBoxes(${Number(n.id)})" style="height:34px; padding:0 12px; border-radius:6px; font-weight:700; font-size:12px; cursor:pointer; border:0; background:var(--warning-color); color:#1e293b;">✏️ ${_anEsc(_anTr('ai_review_fix_btn_long', 'Fix the boxes'))}</button>`;
        if (n.boxes_fixed_at) {
            fixBlock = `<div id="ai-review-fix-wrap" style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:var(--success-color);">✓ ${_anEsc(_anTr('ai_review_fixed_long', 'Boxes fixed and sent to the AI Trainer'))}
                <button type="button" onclick="aiReviewFixBoxes(${Number(n.id)})" style="background:transparent; color:var(--text-primary); border:1px solid rgba(148,163,184,0.5); border-radius:4px; font-size:11px; padding:3px 8px; cursor:pointer;">✏️ ${_anEsc(_anTr('ai_review_fix_again', 'Edit again'))}</button></div>`;
        } else if (_aiRev.askFix || _aiNeedsFix(n)) {
            fixBlock = `<div id="ai-review-fix-wrap" role="alert" style="border:2px solid var(--warning-color); background:rgba(245,158,11,0.12); border-radius:6px; padding:10px; display:flex; flex-direction:column; gap:8px;">
                <div style="font-size:12px; line-height:1.5;"><b>🛠 ${_anEsc(_anTr('ai_review_ask_fix_title', 'The model got this frame wrong.'))}</b> ${_anEsc(_anTr('ai_review_ask_fix', 'Fix the boxes now (delete the wrong one, draw what it missed) so the next model learns it.'))}</div>
                <div style="display:flex; gap:6px; flex-wrap:wrap;">${fixBtn}
                    <button type="button" onclick="aiReviewClose()" style="height:34px; padding:0 12px; border-radius:6px; font-size:12px; cursor:pointer; background:transparent; color:var(--text-primary); border:1px solid rgba(148,163,184,0.5);">${_anEsc(_anTr('ai_review_later', 'Later'))}</button></div>
            </div>`;
        } else {
            fixBlock = `<div id="ai-review-fix-wrap" style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:11px; color:var(--text-secondary);">${fixBtn}<span>${_anEsc(_anTr('ai_review_fix_hint', 'Boxes wrong or a defect missed? Correct them for the AI Trainer.'))}</span></div>`;
        }
    }
    const prevNote = document.getElementById('ai-review-note');
    const noteVal = prevNote ? prevNote.value : (n.note || '');
    el.innerHTML = `
    <div role="dialog" aria-modal="true" aria-label="${_anEsc(n.title)}" style="background:#1e293b; border:1px solid #334155; border-radius:10px; width:100%; max-width:${path ? 1080 : 560}px; max-height:calc(100vh - 40px); overflow:auto; display:flex; flex-wrap:wrap; color:var(--text-primary);">
        ${imgPane}
        <div style="flex:1 1 320px; min-width:0; padding:16px; display:flex; flex-direction:column; gap:12px; font-size:12px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px;">
                <div style="min-width:0;">
                    <div style="font-size:10px; font-weight:800; letter-spacing:0.05em; color:${sev.color};">${sev.icon} ${_anEsc(isReview ? _anTr('ai_review_not_sure', 'MVE IS NOT SURE') : (KINDS_LABEL(n.kind)))}</div>
                    <h3 style="margin:3px 0 0; font-size:16px; line-height:1.3; color:var(--text-primary);">${_anEsc(n.title)}</h3>
                    <div style="color:var(--text-secondary); font-size:10px; margin-top:2px;">${_anAgo(n.time)}${n.source === 'ai' ? ' · 🤖' : ''}</div>
                </div>
                <button type="button" onclick="aiReviewClose()" aria-label="Close" style="flex-shrink:0; width:34px; height:34px; background:transparent; border:1px solid #475569; color:#cbd5e1; border-radius:6px; font-size:16px; cursor:pointer;">×</button>
            </div>
            ${facts ? `<div style="background:rgba(15,23,42,0.6); border:1px solid rgba(51,65,85,0.8); border-radius:6px; padding:6px 10px;">${facts}</div>` : ''}
            ${suggestion}
            ${decide}
            ${fixBlock}
            <div style="display:flex; gap:5px;">
                <input id="ai-review-note" maxlength="300" value="${_anEsc(noteVal)}" placeholder="${_anEsc(_anTr('ai_notif_why', 'Why? (optional, the AI reads this)'))}" style="flex:1; min-width:0; font-size:12px; padding:6px 8px; background:rgba(15,23,42,0.5); color:var(--text-primary); border:1px solid rgba(148,163,184,0.4); border-radius:4px;">
                ${isReview ? '' : `<button type="button" onclick="aiReviewSaveNote()" style="font-size:12px; padding:0 10px; border-radius:4px; border:none; background:var(--primary-color); color:#fff; cursor:pointer;">${_anEsc(_anTr('save', 'Save'))}</button>`}
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; border-top:1px solid rgba(51,65,85,0.8); padding-top:8px; font-size:10px; color:var(--text-secondary);">
                <span>${isReview ? _anEsc(_anTr('ai_review_keys', 'Keys: 1 OK · 2 Grade B · 3 Reject · Esc close')) : ''}</span>
                ${trainer}
            </div>
        </div>
    </div>`;
}
function KINDS_LABEL(kind) {
    const map = { defect_rate_jump: 'Defect rate', class_spike: 'Defect class', new_class: 'New class',
                  camera_silent: 'Camera', disk_full: 'Disk', ram_high: 'RAM', ai_insight: 'AI insight' };
    return (map[kind] || kind || '').toUpperCase();
}
function aiReviewOpen(id) {
    const n = _aiNotif.items.find(x => x.id === id);
    if (!n) return;
    _aiRev.id = id;
    _aiRev.reasons = new Set(Array.isArray(n.reasons) ? n.reasons : []);
    _aiRev.annotated = true;
    _aiRev.busy = false;
    _aiRev.askFix = false;
    const old = document.getElementById('ai-review-note');
    if (old) old.remove();                       // start from the item's own note
    const el = _aiRevEl();
    _aiRevRender();
    el.style.display = 'flex';
    document.addEventListener('keydown', _aiRevKey, true);
    if (!n.read) {                               // opening it = read
        n.read = true;
        fetch(`/api/ai_watch/notifications/${id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vote: n.vote || 0 }) }).catch(() => {});
    }
}
function aiReviewClose() {
    const el = document.getElementById('ai-review-modal');
    if (el) { el.style.display = 'none'; el.innerHTML = ''; }
    document.removeEventListener('keydown', _aiRevKey, true);
    _aiRev.id = null;
    _anRender();
}
function aiReviewToggleImg() { _aiRev.annotated = !_aiRev.annotated; _aiRevRender(); }
function aiReviewToggleReason(k) {
    if (_aiRev.reasons.has(k)) _aiRev.reasons.delete(k); else _aiRev.reasons.add(k);
    _aiRevRender();
}
function _aiRevSaved(text) {
    const el = document.getElementById('ai-review-saved');
    if (!el) return;
    el.textContent = '✓ ' + text;
    el.style.display = 'block';
    clearTimeout(_aiRevSaved._t);
    _aiRevSaved._t = setTimeout(() => { el.style.display = 'none'; }, 5000);
}
async function aiReviewDecide(verdict) {
    const id = _aiRev.id;
    const n = _aiNotif.items.find(x => x.id === id);
    if (!n || _aiRev.busy) return;
    _aiRev.busy = true;
    const noteEl = document.getElementById('ai-review-note');
    const note = noteEl ? noteEl.value.trim() : '';
    const reasons = Array.from(_aiRev.reasons);
    let ok = false, err = '';
    try {
        const r = await fetch(`/api/ai_watch/notifications/${id}/decision`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ verdict, reasons, note }) });
        const d = await r.json().catch(() => ({}));
        ok = r.ok && d.success;
        err = d.error || ('HTTP ' + r.status);
        if (ok) { n.verdict = d.verdict; n.reasons = d.reasons || []; n.vote = d.vote; n.read = true; if (note) n.note = note; }
    } catch (e) { err = e.message; }
    _aiRev.busy = false;
    if (!ok) { alert(_anTr('ai_review_save_failed', 'Could not save the decision') + ': ' + err); _aiRevRender(); return; }
    const v = _AN_VERDICT[verdict];
    _aiRevSaved(`${_anTr(v.key, v.lbl)} ${_anTr('ai_review_saved', 'saved')}: ${n.title}`);
    fetchAiNotifications();
    fetchAiLearning();
    // 4.0.482 — the model got it wrong: keep the window open and ask for the box fix
    if (_aiNeedsFix(n)) { _aiRev.askFix = true; _aiRevRender(); return; }
    aiReviewClose();
}
// 4.0.482 — open the frame in the annotation editor (annotate.js, the Charts tab's editor).
// It opens ON TOP of the review window; closing it returns here. A successful save fires
// 'mve-annotation-saved' with this item's id → boxes_fixed_at is recorded.
function aiReviewFixBoxes(id) {
    const n = _aiNotif.items.find(x => x.id === id);
    if (!n || !n.meta || !n.meta.image_path) return;
    if (typeof window.openFrameInAnnotator !== 'function') {
        alert(_anTr('ai_review_editor_missing', 'The annotation editor did not load. Reload the page (Ctrl+Shift+R).'));
        return;
    }
    const m = n.meta;
    const cls = m['class'] || '';
    const conf = Number(m.confidence);
    let t = null;
    try { t = m.frame_time ? new Date(m.frame_time).getTime() : null; } catch (e) { t = null; }
    window.openFrameInAnnotator({
        image_path: m.image_path, shipment: m.shipment || '', t,
        cls, classes: cls ? [cls] : [], best_confidence: Number.isFinite(conf) ? conf : 0,
        encoder: m.encoder != null ? m.encoder : null,
        camera_index: (m.camera != null && m.camera !== '') ? m.camera : null,
        ai_notif_id: n.id,
    });
}
window.addEventListener('mve-annotation-saved', async (e) => {
    const id = e && e.detail && e.detail.ai_notif_id;
    if (!id) return;
    try {
        const r = await fetch(`/api/ai_watch/notifications/${Number(id)}/boxes_fixed`, { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        const n = _aiNotif.items.find(x => x.id === id);
        if (r.ok && d.success && n) { n.boxes_fixed_at = d.boxes_fixed_at || new Date().toISOString(); n.read = true; }
    } catch (err) { }
    if (_aiRev.id === id) { _aiRev.askFix = false; _aiRevRender(); }
    _anRender();
    fetchAiNotifications();
});
async function aiReviewVote(vote) {
    const n = _aiNotif.items.find(x => x.id === _aiRev.id);
    if (!n) return;
    if (n.vote === vote) vote = 0;
    const noteEl = document.getElementById('ai-review-note');
    const note = noteEl ? noteEl.value.trim() : '';
    try {
        await fetch(`/api/ai_watch/notifications/${n.id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vote, note }) });
        n.vote = vote; n.read = true; if (note) n.note = note;
    } catch (e) { }
    _aiRevRender();
    fetchAiLearning();
}
async function aiReviewSaveNote() {
    const n = _aiNotif.items.find(x => x.id === _aiRev.id);
    const noteEl = document.getElementById('ai-review-note');
    if (!n || !noteEl) return;
    const note = noteEl.value.trim();
    if (!note) return;
    try {
        await fetch(`/api/ai_watch/notifications/${n.id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vote: n.vote || 0, note }) });
        n.note = note;
        _aiRevSaved(_anTr('ai_review_note_saved', 'Note saved'));
    } catch (e) { }
}
window.aiReviewOpen = aiReviewOpen; window.aiReviewClose = aiReviewClose; window.aiReviewDecide = aiReviewDecide;
window.aiReviewToggleImg = aiReviewToggleImg; window.aiReviewToggleReason = aiReviewToggleReason;
window.aiReviewVote = aiReviewVote; window.aiReviewSaveNote = aiReviewSaveNote; window.aiReviewFixBoxes = aiReviewFixBoxes;

// 4.0.478 — keep the shipment id on ONE line: shrink its font (18 → 10 px) until it fits.
function _fitShipmentText() {
    const el = document.getElementById('shipment-text');
    const box = document.getElementById('shipment-value');
    if (!el || !box || !box.offsetParent) return;
    let size = 18;
    box.style.fontSize = size + 'px';
    while (size > 10 && el.scrollWidth > el.clientWidth + 1) {
        size -= 1;
        box.style.fontSize = size + 'px';
    }
}
(function () {
    const el = document.getElementById('shipment-text');
    if (!el || typeof MutationObserver === 'undefined') return;
    let last = null;
    new MutationObserver(() => {
        if (el.textContent === last) return;
        last = el.textContent;
        _fitShipmentText();
    }).observe(el, { childList: true, characterData: true, subtree: true });
    window.addEventListener('resize', _fitShipmentText);
    // also catch "shown again after editing" and tab switches (hidden → no size): cheap check
    setInterval(() => { if (el.offsetParent && el.scrollWidth > el.clientWidth + 1) _fitShipmentText(); }, 3000);
    window._fitShipmentText = _fitShipmentText;
})();

window.aiNotifVote = aiNotifVote; window.aiNotifSaveNote = aiNotifSaveNote;
window.aiNotifToTrainer = aiNotifToTrainer; window.aiNotifRun = aiNotifRun; window.aiNotifReadAll = aiNotifReadAll;

// Start Server-Sent Events for real-time status updates (replaces all polling)
startStatusStream();

// Load audio settings from localStorage
loadAudioSettings();

// Pre-populate object classes from model
fetchModelClasses();

// Load ejection procedures
loadProcedures();

// Start timeline image refresh
startTimelineRefresh();

// Initial inference stats fetch and set up refresh interval
// 4.0.430 — pollers go through _mvePoll: ONE request in flight each. Plain setInterval
// kept firing while the backend was slow, and the pile-up filled the browser's ~6
// connections per host, so the operator's own Save / Apply requests queued behind them.
// The stats polls also skip while the browser tab is hidden.
function _mvePoll(fn, ms, skipHidden) {
    let busySince = 0;
    return setInterval(async () => {
        if (skipHidden && document.hidden) return;
        if (busySince && Date.now() - busySince < 30000) return;
        busySince = Date.now();
        try { await fn(); } catch (e) { /* each poller reports its own errors */ }
        finally { busySince = 0; }
    }, ms);
}
window._mvePoll = _mvePoll;

fetchInferenceStats();
_mvePoll(fetchInferenceStats, 2000, true);  // Update every 2 seconds

// Initial system metrics fetch and set up refresh interval
fetchSystemMetrics();
_mvePoll(fetchSystemMetrics, 3000, true);  // Update every 3 seconds

// 4.0.477 — AI notifications feed
fetchAiNotifications(); fetchAiLearning();
_mvePoll(fetchAiNotifications, 20000, true);
_mvePoll(fetchAiLearning, 120000, true);

// Polling disabled - using SSE for audio alerts now

// Initial config fetch (once on page load)
fetchConfig();
fetchHealth();  // Get YOLO status
loadDataFile();
refreshStates();
refreshInferenceConfig();

// Refresh health status periodically (for YOLO status)
_mvePoll(fetchHealth, 10000, false);

// Set default API type fields (Gradio with HuggingFace URL)

// Apply saved language preference
applyLanguage(currentLang);

// ── Info Tooltips for all configuration fields ──
(function() {
    const tooltips = {
        // Image Processing
        'parent_objects': 'Objects that must be detected as parents before child objects are processed. Use _root when no parent is needed.',
        'remove_raw': 'Delete the original raw image file after DataMatrix has been successfully decoded to save disk space.',

        // DataMatrix
        'valid_dm_sizes': 'Accepted character lengths for DataMatrix codes. Codes with other lengths will be rejected.',
        'confidence_threshold': 'Minimum confidence score (0-1) for DataMatrix detection. Lower = more detections but more false positives.',
        'overlap_threshold': 'Maximum allowed overlap (0-1) between detected DataMatrix regions. Used to filter duplicate detections.',

        // Feature Toggles
        'histogram_feature': 'Analyze color/brightness distribution of captured images for quality metrics.',
        'save_histogram': 'Save histogram analysis images to disk alongside raw captures.',
        'class_count_check': 'Verify that all specified classes have equal detection counts per package. Flags NG if counts differ.',
        'classes_to_check': 'Object classes to include in the equal-count check.',
        'class_confidence': 'Minimum confidence for detections to be counted in the class count check.',
        'light_status': 'Verify light state via serial response before capturing. Slower but ensures correct lighting.',

        // Hardware - PWM
        'upper_pwm': 'PWM duty cycle for the upper light bar. 0 = off, 255 = maximum brightness.',
        'bottom_pwm': 'PWM duty cycle for the bottom light bar. 0 = off, 255 = maximum brightness.',
        'warning_led': 'Control the warning LED indicator on the hardware unit.',

        // OK Configuration
        'ok_counter_adj': 'Manually adjust the OK counter by adding or subtracting a value.',
        'ok_config': 'Settings for the ejector/marker action when a package passes inspection (OK).',

        // NG Configuration
        'ng_counter_adj': 'Manually adjust the NG (reject) counter by adding or subtracting a value.',
        'ng_config': 'Settings for the ejector/marker action when a package fails inspection (NG).',

        // Shared OK/NG fields (matched by label text below)
        'offset_delay': 'Delay in milliseconds after encoder trigger before activating the ejector.',
        'duration_pulses': 'How long the ejector stays active, measured in pulses (each pulse = 16 microseconds).',
        'duration_percent': 'Ejector activation duration as a percentage of the interval between two packages.',
        'encoder_factor': 'Scaling factor applied to encoder counts for timing calculations.',

        // Counter Service
        'ejector_enabled': 'Enable or disable the physical ejector mechanism.',
        'ejector_offset': 'Encoder count delay between detection and ejection. Adjusts for physical distance.',
        'ejector_delay': 'Time delay (seconds) after encoder target is reached before sending the ejector command.',
        'ejector_duration': 'How long the ejector solenoid stays activated in seconds.',
        'ejector_poll': 'How frequently the system checks for packages to eject. Lower = more responsive.',
        'time_between': 'Minimum time gap between two consecutive package captures. Prevents double-captures.',
        'capture_mode': 'Single = one capture per trigger. Multiple = capture from all cameras per trigger.',

        // Serial Port
        'serial_port': 'System device path for the serial connection to the hardware controller.',
        'baud_rate': 'Communication speed for the serial port. Must match the hardware controller setting.',
        'serial_mode': 'Normal mode uses the new protocol. Legacy mode for older hardware controllers.',

        // Watcher
        'downtime_threshold': 'Seconds of no encoder movement before the system reports a downtime event.',
        'external_reset': 'Allow the hardware controller to reset counters via serial command.',
        'verbose_mode': 'Request detailed configuration readback from the hardware controller.',

        // Timeline
        'camera_order': 'Display order of camera columns in the timeline view.',
        'image_rotation': 'Rotate all timeline images by the specified angle.',

        // Redis
        'redis_host': 'Hostname or IP of the Redis server used for inter-service communication.',
        'redis_port': 'Port number for the Redis connection (default: 6379).',

        // AI
        'model_name': 'A friendly name for this AI model configuration.',
        'provider': 'The AI service provider (Claude, ChatGPT, Gemini, or local Ollama).',
        'api_key': 'Authentication key for the AI provider API.',

        // Database
        'profile_name': 'A name to identify this database connection profile.',
        'host': 'Hostname or IP address of the TimescaleDB/PostgreSQL server.',
        'port': 'Port number for the database connection (default: 5432).',
        'database': 'Name of the database to connect to.',
        'user': 'Username for database authentication.',
        'password': 'Password for database authentication.',

        // State Management
        'state_name': 'Unique name for this capture state configuration.',
        'enabled': 'Whether this state is active and can be selected.'
    };

    function createTooltipIcon(text) {
        const span = document.createElement('span');
        span.className = 'info-tooltip';
        span.innerHTML = 'i<span class="info-tooltip-text">' + text + '</span>';
        return span;
    }

    // Apply tooltips to all .control-label elements with data-i18n
    document.querySelectorAll('.control-label[data-i18n]').forEach(label => {
        const key = label.getAttribute('data-i18n');
        if (tooltips[key]) {
            label.appendChild(createTooltipIcon(tooltips[key]));
        }
    });

    // Apply tooltips to labels by text content (for fields without data-i18n)
    const textTooltips = {
        'Image Quality': 'JPEG compression quality for timeline images. Higher = better quality but larger files.',
        'Rows per Page': 'Number of capture rows shown per page in the timeline view.',
        'Total Frames Stored': 'Maximum number of frames kept in the timeline history buffer.',
        'Pipeline Name': 'Unique identifier for this inference pipeline.',
        'Description': 'Optional description of what this pipeline does.',
        'Models in Pipeline': 'Select which inference models run in this pipeline, in order.',
        'Model Name': 'A friendly name to identify this model configuration.',
        'Inference URL': 'The HTTP endpoint for the inference server (Gradio or YOLO).',
        'Model Name (for Gradio)': 'The specific model name exposed by the Gradio API.',
        'Min Confidence': 'Minimum detection confidence (0-1). Lower = more detections, more false positives.',
        'Type': 'Inference backend type: Gradio (HuggingFace) or YOLO (local).',
        'Light Mode': 'Which lights to turn on/off during this capture phase.',
        'Delay (s)': 'Wait time in seconds after setting lights, before capturing.',
        'Cameras': 'Comma-separated camera IDs to capture in this phase.',
        'Steps (-1=loop)': 'Capture every N encoder steps. -1 = continuous capture loop.',
        'Analog (-1=off)': 'Analog sensor threshold. -1 = disabled. N = trigger when value >= N.'
    };
    document.querySelectorAll('.control-label, label').forEach(label => {
        if (label.querySelector('.info-tooltip')) return;
        const text = label.childNodes[0]?.textContent?.trim() || label.textContent.trim();
        for (const [match, tipText] of Object.entries(textTooltips)) {
            if (text.startsWith(match)) {
                label.appendChild(createTooltipIcon(tipText));
                break;
            }
        }
    });
})();
