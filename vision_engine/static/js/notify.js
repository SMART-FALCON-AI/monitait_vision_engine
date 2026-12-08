// 4.0.492 — Notifications table (Advanced tab): the operator adds, changes, copies, tests and
// removes notifications and channels. Self-contained; talks to /api/notifications/items.
(function () {
    'use strict';
    const g = id => document.getElementById(id);
    const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const WHEN_EN = { shift_end: ['📋', 'Shift ends'], every_hours: ['🕑', 'Every few hours'], daily: ['📅', 'Every day'] };
    const whenTxt = k => (WHEN_EN[k] ? WHEN_EN[k][0] + ' ' + tr(WHEN_EN[k][1]) : k);
    let D = null, edit = null, editCh = null, S = null;

    // 4.0.501 — report settings: every number the reports use, with its default
    const SET = [
        ['stop_min', 'Stop length', 'min', 'A gap this long counts as a stop, in every report and template.'],
        ['silent_min', 'No data after', 'min', 'A watcher that sends nothing this long counts as "no data", not "stopped".'],
        ['event_end_min', 'Rule ended after', 'min', 'A camera rule that has not matched this long is over: the "ended" message.'],
        ['max_per_hour', 'Most messages per hour', '', 'For each channel. More are held back.'],
        ['report_wait_min', 'Wait before a report', 'min', 'An every-few-hours report waits this long after its period, for late watcher data.'],
        ['report_drop_h', 'Drop a report after', 'h', 'A report that could not be sent this long is not sent (every report kind).'],
        ['late_event_min', 'Skip events found after', 'min', 'A rule event noticed this late (e.g. after a restart) is not announced.'],
        ['max_pictures', 'Most pictures', '', 'In one message.'],
        ['max_list', 'Most lines in a list', '', 'Rules or stops listed in one report.'],
    ];
    const tzTxt = m => (m < 0 ? '-' : '+') + String(Math.floor(Math.abs(m) / 60)).padStart(2, '0') + ':' + String(Math.abs(m) % 60).padStart(2, '0');
    // the UTC offsets in use around the world
    const TZS = [-720, -660, -600, -570, -540, -480, -420, -360, -300, -240, -210, -180, -120, -60, 0, 60, 120, 180, 210, 240, 270, 300, 330, 345, 360, 390, 420, 480, 525, 540, 570, 600, 630, 660, 720, 765, 780, 840];
    // 4.0.505 — a few capitals / big cities on each offset (standard time)
    const TZN = {"-720": 'Baker Island', "-660": 'Pago Pago', "-600": 'Honolulu', "-570": 'Marquesas Islands', "-540": 'Anchorage', "-480": 'Los Angeles, Vancouver', "-420": 'Denver, Phoenix', "-360": 'Mexico City, Chicago', "-300": 'Washington, Ottawa, Bogotá, Lima', "-240": 'Caracas, La Paz, Santo Domingo', "-210": "St. John's", "-180": 'Brasília, Buenos Aires, Montevideo', "-120": 'South Georgia', "-60": 'Praia, Azores', "0": 'London, Lisbon, Dakar, Accra', "60": 'Paris, Berlin, Rome, Madrid, Lagos', "120": 'Cairo, Athens, Kyiv, Johannesburg', "180": 'Moscow, Istanbul, Riyadh, Baghdad, Nairobi', "210": 'Tehran', "240": 'Abu Dhabi, Dubai, Baku, Tbilisi, Yerevan', "270": 'Kabul', "300": 'Islamabad, Karachi, Tashkent, Astana', "330": 'New Delhi, Mumbai, Colombo', "345": 'Kathmandu', "360": 'Dhaka, Bishkek', "390": 'Yangon', "420": 'Bangkok, Jakarta, Hanoi', "480": 'Beijing, Singapore, Kuala Lumpur, Perth', "525": 'Eucla', "540": 'Tokyo, Seoul', "570": 'Darwin, Adelaide', "600": 'Canberra, Sydney, Port Moresby', "630": 'Lord Howe Island', "660": 'Honiara, Nouméa', "720": 'Wellington, Suva', "765": 'Chatham Islands', "780": "Nuku'alofa, Apia", "840": 'Kiritimati'};
    const tzSel = cur => '<select id="nt-tz" dir="ltr" style="' + INP + '">' + (TZS.includes(cur) ? TZS : TZS.concat([cur]).sort((a, b) => a - b)).map(m => '<option value="' + m + '"' + (m === cur ? ' selected' : '') + '>UTC' + (m ? tzTxt(m) : '') + (TZN[m] ? ' · ' + esc(tr(TZN[m])) : '') + '</option>').join('') + '</select>';
    function setBox() {
        const box = g('nt-set'); if (!box || !S) return;
        const cell = 'padding:5px 8px;';
        box.innerHTML = '<table style="border-collapse:collapse; font-size:13px; color:var(--text-primary);"><tbody>'
            + SET.map(([k, label, unit, hint]) => '<tr style="border-top:1px solid rgba(51,65,85,0.5);"><td style="' + cell + '">' + esc(tr(label)) + '</td>'
                + '<td style="' + cell + ' white-space:nowrap;"><input type="range" data-set="' + k + '" min="' + S.limits[k][0] + '" max="' + S.limits[k][1] + '" value="' + esc(S.settings[k]) + '" style="width:180px; vertical-align:middle; cursor:pointer;"> <b data-val="' + k + '" style="display:inline-block; min-width:42px; text-align:end;">' + esc(S.settings[k]) + '</b> ' + esc(unit ? tr(unit) : '') + '</td>'
                + '<td style="' + cell + ' color:var(--text-secondary); font-size:12px;">' + esc(tr('default')) + ': ' + esc(S.defaults[k]) + (unit ? ' ' + esc(tr(unit)) : '') + ' · ' + esc(tr(hint)) + '</td></tr>').join('')
            + '<tr style="border-top:1px solid rgba(51,65,85,0.5);"><td style="' + cell + '">' + esc(tr('Time zone')) + '</td>'
            + '<td style="' + cell + ' white-space:nowrap;">' + tzSel(S.tz_offset_minutes) + '</td>'
            + '<td style="' + cell + ' color:var(--text-secondary); font-size:12px;">' + esc(tr('default')) + ': UTC' + (S.tz_default ? esc(tzTxt(S.tz_default)) : '') + ' · ' + esc(tr('For shift times and reports.')) + '</td></tr>'
            + '</tbody></table><div style="margin-top:8px; display:flex; gap:8px; align-items:center;"><button type="button" id="nt-set-save" style="' + BTN + '">' + esc(tr('Save')) + '</button>'
            + '<button type="button" id="nt-set-def" style="' + BTN + '">' + esc(tr('Back to defaults')) + '</button><span id="nt-set-msg" style="font-size:12px;"></span></div>';
        const send = async body => {
            try { S = await call('/api/notifications/settings', body); setBox(); msg('nt-set-msg', tr('✓ Saved'), true); }
            catch (x) { msg('nt-set-msg', '✗ ' + x.message); }
        };
        box.querySelectorAll('[data-set]').forEach(e => e.addEventListener('input', () => { const v = box.querySelector('[data-val="' + e.dataset.set + '"]'); if (v) v.textContent = e.value; }));
        g('nt-set-save').addEventListener('click', () => {
            const body = {};
            box.querySelectorAll('[data-set]').forEach(e => { body[e.dataset.set] = e.value; });
            body.tz_offset_minutes = Number(g('nt-tz').value);
            send(body);
        });
        g('nt-set-def').addEventListener('click', () => { const body = Object.assign({}, S.defaults, { tz_offset_minutes: S.tz_default }); send(body); });
    }
    // 4.0.506 — the fixed words of the reports, editable; the operator's own replace the default
    let X = null, xg = 'full';
    // 4.0.508 — each report is shown as a SAMPLE message; the words can be typed over, the
    // values (blue: numbers, names, times) are sample values and are locked.
    // [name, the lines of the sample in order ('' = empty line), lines shown only sometimes]
    const SK = {
        full: ['Full report (shift end)', ['title_shift', 'date_line', '', 'watcher', 'sh_good', 'sh_bad', 'sh_quality', 'against_shift', 'sh_oee', '',
            'sh_cam_avg', 'events', ['event_line', 'event_minutes'], 'stops_head', ['stop_line', 'stop_no_data'], 'sh_silent'],
            ['sh_oee_missing', 'sh_target_speed', 'sh_stop_time', 'sh_empty', 'oee_table', 'picture_caption']],
        full_period: ['Full report (every few hours or daily)', ['title_hours', 'date_line', '', 'watcher', 'p_counts', 'p_speed', 'against_period', 'p_stops', '',
            'events', ['event_line', 'event_minutes']], ['title_daily', 'picture_caption']],
        short: ['Short summary', ['title_shift', 'date_line', '', 's_line', 's_oee', '', 's_events'], []],
        problems: ['Problems only', ['title_shift', 'date_line', '', 'events', ['event_line', 'event_minutes'], '', 'stops_head', 'pr_stop_line', '', 'no_data'], ['pr_none']],
        production: ['Production', ['title_shift', 'date_line', '', 'watcher', 'pd_counts', 'pd_speed', 'against_shift'], ['against_period']],
        pictures: ['Pictures', ['title_shift', 'date_line', 'pc_head'], ['picture_caption']],
        stops: ['Stops and downtime', ['title_shift', 'date_line', '', 'stops_head', ['stop_line', 'stop_no_data'], '', 'st_total', 'st_total_line', '', 'no_data'], ['st_none']],
        rule: ['Event messages', ['rule_msg', '', 'rule_end'], []],
        shipment: ['Shipment closed', ['shp_title', 'shp_time', 'shp_length', 'shp_score', 'shp_against', 'shp_status', 'shp_detections', 'shp_defects_head', 'shp_defect_line', 'shp_rule'],
            ['shp_release', 'shp_reinspect', 'shp_hold', 'shp_pending', 'shp_pulses']],
    };
    const WHEN = { sh_oee_missing: 'instead of the OEE line, when OEE can not be worked out', sh_target_speed: 'used in the line above', sh_stop_time: 'used in the line above',
        sh_empty: 'when no data came in the shift', pr_none: 'when nothing went wrong', st_none: 'when there was no stop',
        against_period: 'every few hours or daily, instead of the shift', oee_table: 'under the OEE picture', picture_caption: 'under each picture',
        title_daily: 'title of the daily report',
        shp_release: 'status: good, can be sent', shp_reinspect: 'status: check it again', shp_hold: 'status: bad, keep it',
        shp_pending: 'status: too little data', shp_pulses: 'the unit when the encoder has no unit set' };
    // sample values [English, Persian]; some lines have their own
    const VS = { name: ['Line 1', 'خط ۱'], count: ['4', '4'], minutes: ['35', '35'], good: ['12,480', '12,480'], bad: ['520', '520'], total: ['13,000', '13,000'],
        percent: ['4.0%', '4.0%'], quality: ['96.0%', '96.0%'], oee: ['78.2%', '78.2%'], missing: ['target speed', 'سرعت هدف'], avg: ['3.4', '3.4'],
        names: ['Watcher 4', 'واچر ۴'], speed: ['18', '18'], change: ['▲ 6%', '▲ 6%'], waste: ['4.0%', '4.0%'], idle: ['35', '35'],
        list: ['Line 1 78%, Line 2 82%', 'خط ۱ 78%، خط ۲ 82%'], stop_min: ['10', '10'], from: ['10:05', '10:05'], to: ['10:40', '10:40'],
        day: ['2026-12-04', '۱۴۰۵/۰۹/۱۳'], hours: ['2', '2'], reason: ['defect > 5: 9', 'defect > 5: 9'], time: ['10:14', '10:14'], end: ['10:40', '10:40'],
        shipment: ['Stitch2612051339571', 'Stitch2612051339571'], length: ['1,240.5', '1,240.5'], unit: ['Meter', 'Meter'], score: ['92.4', '92.4'],
        status: ['✅ Release', '✅ قابل ارسال'], rule: ['Stitch', 'Stitch'] };
    const EV = ['Camera 3 too many defects', 'دوربین ۳ عیب زیاد'];
    const VK = { event_line: { name: EV, minutes: ['22', '22'] }, event_minutes: { minutes: ['22', '22'] }, picture_caption: { name: EV }, rule_msg: { name: EV }, rule_end: { name: EV, count: ['9', '9'] },
        s_events: { count: ['2', '2'], list: ['Camera 3 too many defects ×4, Line 2 idle ×1', 'دوربین ۳ عیب زیاد ×4، توقف خط ۲ ×1'] },
        shp_detections: { count: ['37', '37'] }, shp_against: { change: ['▲ 3.2%', '▲ 3.2%'] }, shp_defect_line: { name: ['Weft', 'Weft'], count: ['12', '12'] }, shp_time: { from: ['07:12', '07:12'], to: ['09:40', '09:40'], minutes: ['148', '148'] } };
    const VN = { name: 'name', count: 'count', minutes: 'minutes', good: 'good count', bad: 'bad count', total: 'total', percent: 'bad percent', quality: 'quality',
        oee: 'OEE', missing: 'what is missing', avg: 'average', names: 'names', speed: 'speed', change: 'change in good count', waste: 'waste percent', idle: 'idle minutes',
        list: 'list', stop_min: 'stop length', from: 'start time', to: 'end time', day: 'date', hours: 'hours', reason: 'reason', time: 'time', end: 'end time',
        shipment: 'shipment id', length: 'length', unit: 'unit', score: 'quality score', status: 'status', rule: 'rule' };
    const skKeys = k => (SK[k] ? SK[k][1].concat(SK[k][2]).filter(x => x !== '').flat() : []);
    const TAIL = { event_line: 1, stop_line: 1 };          // can be followed by ", 22 min in total" / " (35 min)" / " — no data"
    const reEsc = x => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    function custom(txt, tpl) {                             // the (i) samples, with the operator's own words
        if (!X) return txt;
        const l = L(), use = skKeys(tpl).concat(['title_shift']);
        X.texts.filter(t => use.includes(t.key)).forEach(t => {
            const own = t.own[l], d = t.default[l];
            if (!own || own === d) return;
            const names = [], frag = /^ \S/.test(d);
            const src = d.split(/(\{\w+\})/).map(q => { const m = q.match(/^\{(\w+)\}$/); if (m) { names.push(m[1]); return '([^\\n]+?)'; } return reEsc(q); }).join('');
            let re;
            try { re = new RegExp((frag ? '' : '^') + src + (frag ? '' : (TAIL[t.key] ? '(?=$| \\(| —|,|،)' : '$')), 'gm'); } catch (e) { return; }
            txt = txt.replace(re, (...m) => own.replace(/\{(\w+)\}/g, (w, k) => { const i = names.indexOf(k); return i < 0 ? w : m[1 + i]; }));
        });
        return txt;
    }
    function txtBox() {
        const box = g('nt-txt'); if (!box || !X) return;
        const l = L(), li = l === 'fa' ? 1 : 0, T = {};
        X.texts.forEach(t => { T[t.key] = t; });
        const cur = k => (T[k].own[l] || T[k].default[l]);
        const VAL = 'color:#60a5fa; font-weight:600; user-select:none; cursor:help; unicode-bidi:isolate;';
        const ED = 'white-space:pre-wrap; outline:none; border-bottom:1px dashed rgba(148,163,184,0.45);';
        const part = k => '<span data-k="' + k + '">' + cur(k).split(/(\{\w+\})/).map(q => {
            const m = q.match(/^\{(\w+)\}$/);
            if (m) {
                const v = ((VK[k] || {})[m[1]] || VS[m[1]] || [m[1], m[1]])[li];
                return '<span contenteditable="false" dir="auto" data-v="' + esc(m[1]) + '" title="' + esc(tr('Filled in by MVE') + ': ' + tr(VN[m[1]] || m[1])) + '" style="' + VAL + '">' + esc(v) + '</span>';
            }
            return q ? '<span contenteditable="true" data-s style="' + ED + '">' + esc(q) + '</span>' : '';
        }).join('') + '</span>';
        const line = x => x === '' ? '<div style="height:10px;"></div>'
            : '<div dir="' + (l === 'fa' ? 'rtl' : 'ltr') + '" style="white-space:pre-wrap;">' + [].concat(x).map(part).join('') + '</div>';
        const extra = x => '<div style="margin-top:6px;"><div style="font-size:11px; color:var(--text-secondary);">' + esc(tr(WHEN[x] || '')) + '</div>' + line(x) + '</div>';
        const [name, main, more] = SK[xg];
        box.innerHTML = '<select id="nt-txt-g" style="' + INP + ' min-width:260px;">' + Object.keys(SK).map(k => '<option value="' + k + '"' + (k === xg ? ' selected' : '') + '>' + esc(tr(SK[k][0])) + '</option>').join('') + '</select>'
            + '<div style="font-size:12px; color:var(--text-secondary); margin:8px 0;">' + esc(tr('A sample of the report. Click the words and change them. The blue parts (numbers, names, times) are filled in by MVE and can not be changed.')) + '</div>'
            + '<div id="nt-txt-box" style="max-width:520px; background:rgba(15,23,42,0.6); border:1px solid rgba(51,65,85,0.8); border-radius:10px; padding:10px 14px; font-size:13px; color:var(--text-primary); line-height:1.8;">'
            + main.map(line).join('')
            + (more.length ? '<div style="margin-top:12px; padding-top:8px; border-top:1px dashed rgba(148,163,184,0.4); font-size:12px; color:var(--text-secondary);">' + esc(tr('Shown only sometimes:')) + '</div>' + more.map(extra).join('') : '')
            + '</div>'
            + '<div style="margin-top:8px; display:flex; gap:8px; align-items:center;"><button type="button" id="nt-txt-save" style="' + BTN + '">' + esc(tr('Save')) + '</button>'
            + '<button type="button" id="nt-txt-def" style="' + BTN + '">' + esc(tr('Back to defaults (this report)')) + '</button><span id="nt-txt-msg" style="font-size:12px;"></span></div>'
            + '<div style="font-size:11px; color:var(--text-secondary); margin-top:6px;">' + esc(tr(l === 'fa' ? 'This is the Persian text. For the English text, choose English in the language on top.' : 'This is the English text. For the Persian text, choose فارسی in the language on top.'))
            + ' ' + esc(tr('A line that is in other reports too (like the date) changes there too.')) + '</div>';
        g('nt-txt-g').addEventListener('change', e => { xg = e.target.value; txtBox(); });
        const ed = g('nt-txt-box');
        ed.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); document.execCommand('insertText', false, '\n'); } });
        ed.addEventListener('paste', e => { e.preventDefault(); document.execCommand('insertText', false, (e.clipboardData || window.clipboardData).getData('text')); });
        const send = async texts => {
            try { X = await call('/api/notifications/texts', { texts }); txtBox(); msg('nt-txt-msg', tr('✓ Saved'), true); }
            catch (x) { msg('nt-txt-msg', '✗ ' + x.message); }
        };
        g('nt-txt-save').addEventListener('click', () => {
            const t = {};
            ed.querySelectorAll('[data-k]').forEach(e => {
                let v = '';
                e.childNodes.forEach(n => { v += n.dataset && n.dataset.v ? '{' + n.dataset.v + '}' : (n.textContent || ''); });
                t[e.dataset.k] = { [l]: v };
            });
            send(t);
        });
        g('nt-txt-def').addEventListener('click', () => { const t = {}; skKeys(xg).forEach(k => { t[k] = { [l]: '' }; }); send(t); });
    }
    async function loadTxt() {
        try { X = await call('/api/notifications/texts'); txtBox(); }
        catch (e) { const b = g('nt-txt'); if (b) b.textContent = '✗ ' + e.message; }
    }
    async function loadSet() {
        try { S = await call('/api/notifications/settings'); setBox(); }
        catch (e) { const b = g('nt-set'); if (b) b.textContent = '✗ ' + e.message; }
    }

    // 4.0.498 — report templates; the ⓘ next to each shows a made-up sample (the real one: Preview)
    const L = () => (window.currentLang === 'fa' ? 'fa' : 'en');
    const tr = x => (window.mveTr ? window.mveTr(x) : x);
    const TPL = {
        full: { en: 'Full report', fa: 'گزارش کامل', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n\n🔹 Line 1\nGood: 12,480\nBad: 520 (4.0%)\nQuality: 96.0%\nGood count against the shift before: ▲ 6%\nOEE: 78.2%\n\n📷 Average detections per picture: 3.4\n🔔 Events:\n  • Camera 3 too many defects: happened 4 times, 22 min in total\n⛔ Stops of 10 min or more:\n  • Line 1: 10:05 – 10:40 (35 min)\n\n+ 🖼 OEE table and the worst pictures',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n\n🔹 خط ۱\nسالم: 12,480\nضایعات: 520 (4.0%)\nکیفیت: 96.0%\nتعداد سالم نسبت به شیفت قبل: ▲ 6%\nOEE: 78.2%\n\n📷 میانگین تشخیص در هر تصویر: 3.4\n🔔 اتفاقات:\n  • دوربین ۳ عیب زیاد: 4 بار رخ داد، در مجموع 22 دقیقه\n⛔ توقف‌های 10 دقیقه به بالا:\n  • خط ۱: 10:05 تا 10:40 (35 دقیقه)\n\n+ 🖼 جدول OEE و بدترین تصویرها' } },
        short: { en: 'Short summary', fa: 'خلاصه کوتاه', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n\nLine 1: waste 4.0% · good 12,480 · idle 35 min\nLine 2: waste 3.2% · good 9,910 · idle 12 min\nOEE: Line 1 78%, Line 2 82%\n\n⚠ 2 events: Camera 3 too many defects ×4, Line 2 idle ×1',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n\nخط ۱: ضایعات 4.0% · سالم 12,480 · توقف 35 دقیقه\nخط ۲: ضایعات 3.2% · سالم 9,910 · توقف 12 دقیقه\nOEE: خط ۱ 78%، خط ۲ 82%\n\n⚠ 2 اتفاق: دوربین ۳ عیب زیاد ×4، توقف خط ۲ ×1' } },
        problems: { en: 'Problems only', fa: 'فقط مشکلات', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n\n🔔 Events:\n  • Camera 3 too many defects: happened 4 times, 22 min in total\n\n⛔ Stops of 10 min or more:\n  • Line 1: stopped 3 times, 35 min in total\n\n⚠️ No data: Watcher 4\n\n(If nothing went wrong: ✅ No problems)',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n\n🔔 اتفاقات:\n  • دوربین ۳ عیب زیاد: 4 بار رخ داد، در مجموع 22 دقیقه\n\n⛔ توقف‌های 10 دقیقه به بالا:\n  • خط ۱: 3 بار توقف، در مجموع 35 دقیقه\n\n⚠️ بدون داده: واچر ۴\n\n(اگر مشکلی نبود: ✅ مشکلی نبود)' } },
        production: { en: 'Production', fa: 'تولید', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n\n🔹 Line 1\nGood: 12,480  |  Bad: 520  |  Total: 13,000\nSpeed: 18 / min\nGood count against the shift before: ▲ 6%\n\n🔹 Line 2\nGood: 9,910  |  Bad: 330  |  Total: 10,240\nSpeed: 14 / min\nGood count against the shift before: ▼ 3%',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n\n🔹 خط ۱\nسالم: 12,480  |  ضایعات: 520  |  کل: 13,000\nسرعت: 18 در دقیقه\nتعداد سالم نسبت به شیفت قبل: ▲ 6%\n\n🔹 خط ۲\nسالم: 9,910  |  ضایعات: 330  |  کل: 10,240\nسرعت: 14 در دقیقه\nتعداد سالم نسبت به شیفت قبل: ▼ 3%' } },
        pictures: { en: 'Pictures', fa: 'تصویرها', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n🖼 The worst picture of each event\n\n+ one picture per event, under it:\n🔔 Camera 3 too many defects\ndefect > 5: 9\n10:14',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n🖼 بدترین تصویر هر اتفاق\n\n+ برای هر اتفاق یک تصویر، زیر آن:\n🔔 دوربین ۳ عیب زیاد\ndefect > 5: 9\n10:14' } },
        stops: { en: 'Stops and downtime', fa: 'توقف‌ها', s: {
            en: '📋 Shift report\n🗓 2026-12-04  |  07:00 – 19:00\n\n⛔ Stops of 10 min or more:\n  • Line 1: 10:05 – 10:40 (35 min)\n  • Line 2: 13:20 – 13:28 (8 min) — no data\n\n⏱ Idle in total:\n  • Line 1: 35 min\n  • Line 2: 8 min',
            fa: '📋 گزارش پایان شیفت\n🗓 ۱۴۰۵/۰۹/۱۳  |  07:00 تا 19:00\n\n⛔ توقف‌های 10 دقیقه به بالا:\n  • خط ۱: 10:05 تا 10:40 (35 دقیقه)\n  • خط ۲: 13:20 تا 13:28 (8 دقیقه) — داده نرسید\n\n⏱ جمع توقف:\n  • خط ۱: 35 دقیقه\n  • خط ۲: 8 دقیقه' } },
    };
    const tplName = k => (TPL[k] || TPL.full)[L()];
    function tplPick(v) {
        const opt = Object.keys(TPL).map(k => '<div data-t="' + k + '" style="display:flex; justify-content:space-between; align-items:center; gap:14px; padding:6px 10px; cursor:pointer;' + (k === v ? ' background:rgba(59,130,246,0.2);' : '') + '"><span>' + esc(tplName(k)) + '</span><span class="info-tooltip" data-i="' + k + '">i</span></div>').join('');
        return '<div id="nf-tpl" data-v="' + v + '" style="position:relative; display:inline-flex; align-items:center; gap:8px;">'
            + '<button type="button" id="nf-tpl-b" style="' + INP + ' cursor:pointer; min-width:200px; text-align:start;">' + esc(tplName(v)) + ' ▾</button>'
            + '<span class="info-tooltip" data-i="' + v + '" id="nf-tpl-i">i</span>'
            + '<div id="nf-tpl-l" style="display:none; position:absolute; top:100%; inset-inline-start:0; z-index:50; margin-top:3px; min-width:230px; background:#0f172a; border:1px solid rgba(59,130,246,0.5); border-radius:6px; font-size:13px; color:var(--text-primary);">' + opt + '</div>'
            + '<pre id="nf-tip" dir="auto" style="display:none; position:fixed; z-index:60; max-width:420px; white-space:pre-wrap; font-family:inherit; font-size:12px; margin:0; padding:10px 12px; background:#111827; color:#e5e7eb; border:1px solid rgba(147,197,253,0.6); border-radius:8px; box-shadow:0 6px 20px rgba(0,0,0,0.5);"></pre></div>';
    }
    function tplWire() {
        const box = g('nf-tpl'), list = g('nf-tpl-l'), tip = g('nf-tip');
        if (!box) return;
        g('nf-tpl-b').addEventListener('click', () => { list.style.display = list.style.display === 'none' ? 'block' : 'none'; });
        box.addEventListener('mouseover', e => {
            const i = e.target.closest('[data-i]'); if (!i) return;
            tip.textContent = custom(TPL[i.dataset.i].s[L()], i.dataset.i);
            const r = i.getBoundingClientRect();
            tip.style.display = 'block';
            const w = tip.offsetWidth, h = tip.offsetHeight;
            let x = r.right + 10; if (x + w > window.innerWidth - 8) x = Math.max(8, r.left - w - 10);
            tip.style.left = x + 'px'; tip.style.top = Math.max(8, Math.min(r.top - 10, window.innerHeight - h - 8)) + 'px';
        });
        box.addEventListener('mouseout', e => { if (e.target.closest('[data-i]')) tip.style.display = 'none'; });
        list.addEventListener('click', e => {
            if (e.target.closest('[data-i]')) return;           // the ⓘ only shows the sample
            const o = e.target.closest('[data-t]'); if (!o) return;
            edit = read(); edit.template = o.dataset.t; form();
        });
        document.addEventListener('click', e => { if (!box.contains(e.target)) list.style.display = 'none'; }, { once: true });
    }

    async function call(url, body) {
        const r = await fetch(url, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        let d = {};
        try { d = await r.json(); } catch (e) { /* not JSON */ }
        if (!r.ok && d.sent === undefined) throw new Error(d.error || d.detail || ('HTTP ' + r.status));
        return d;
    }
    function msg(id, text, good) { const m = g(id); if (m) { m.style.color = good ? '#34d399' : '#f87171'; m.textContent = text; } }

    async function load() {
        const box = g('nt-box'); if (!box) return;
        loadSet();
        loadTxt();
        try { D = await call('/api/notifications/items'); edit = null; editCh = null; render(); }
        catch (e) { box.innerHTML = '<div style="color:#f87171;">✗ ' + esc(tr('Could not load the notifications: ')) + esc(e.message) + '</div>'; }
    }
    async function save(part, okText) {
        const keep = { watchers: D.watchers };
        D = Object.assign({}, keep, await call('/api/notifications/items', part));
        edit = null; editCh = null; render(); msg('nt-msg', okText || tr('✓ Saved'), true);
    }
    const nameOf = (list, id) => { const x = (list || []).find(o => String(o.id) === String(id)); return x ? x.name : String(id); };
    function about(i) {
        const t = [];
        if (i.procedures) t.push(i.procedures.map(p => nameOf(D.procedures, p)).join(', '));
        t.push(tplName(i.template || 'full'));
        if (i.when === 'every_hours') t.push(tr('every') + ' ' + i.hours + ' ' + tr('h'));
        if (i.when === 'daily') t.push(tr('at') + ' ' + i.time);
        if (i.minutes) t.push('after ' + i.minutes + ' min');
        if (i.when === 'waste_jump') t.push('over ' + i.factor + '× normal');
        if (i.targets && i.targets.length) t.push(i.targets.map(x => nameOf(D.watchers, x)).join(', '));
        if (i.cameras && i.cameras.length) t.push(i.cameras.map(x => nameOf(D.cameras, x)).join(', '));
        if (i.images) t.push(i.images + ' ' + tr(i.images > 1 ? 'pictures' : 'picture'));
        if (i.cooldown_min) t.push(tr('wait') + ' ' + i.cooldown_min + ' ' + tr('min'));
        if (i.quiet_from) t.push(tr('quiet') + ' ' + i.quiet_from + '–' + i.quiet_to);
        return t.filter(Boolean).join(' · ');
    }
    const BTN = 'padding:3px 9px; border-radius:5px; cursor:pointer; font-size:12px; background:rgba(59,130,246,0.15); color:#93c5fd; border:1px solid rgba(59,130,246,0.4);';
    const RED = 'padding:3px 9px; border-radius:5px; cursor:pointer; font-size:12px; background:rgba(239,68,68,0.15); color:#f87171; border:1px solid rgba(239,68,68,0.4);';
    const INP = 'padding:5px 7px; background:rgba(15,23,42,0.6); color:var(--text-primary); border:1px solid rgba(51,65,85,0.8); border-radius:6px; font-size:13px;';

    function render() {
        const box = g('nt-box'); if (!box || !D) return;
        box.innerHTML = '<div style="overflow-x:auto;"><table style="border-collapse:collapse; width:100%; font-size:13px; color:var(--text-primary);">'
            + '<thead><tr style="color:var(--text-secondary); font-size:12px;">' + ['On', 'Name', 'When', 'Details', 'Channels', ''].map(h => '<th style="padding:5px 8px; text-align:start;">' + (h ? tr(h) : '') + '</th>').join('') + '</tr></thead><tbody>'
            + (D.items.map((i, k) => '<tr style="border-top:1px solid rgba(51,65,85,0.5);">'
                + '<td style="padding:6px 8px;"><input type="checkbox" data-on="' + k + '"' + (i.enabled ? ' checked' : '') + ' aria-label="on / off" style="width:16px; height:16px; cursor:pointer;"></td>'
                + '<td style="padding:6px 8px;"><bdi>' + esc(i.name) + '</bdi></td>'
                + '<td style="padding:6px 8px; white-space:nowrap;">' + whenTxt(i.when) + '</td>'
                + '<td style="padding:6px 8px; color:var(--text-secondary); font-size:12px;"><bdi>' + esc(about(i)) + '</bdi></td>'
                + '<td style="padding:6px 8px; font-size:12px;"><bdi>' + esc((i.channels || []).map(c => nameOf(D.channels, c)).join(', ') || '—') + '</bdi></td>'
                + '<td style="padding:6px 8px; white-space:nowrap;"><button type="button" data-edit="' + k + '" style="' + BTN + '">' + tr('Edit') + '</button> <button type="button" data-copy="' + k + '" style="' + BTN + '">' + tr('Copy') + '</button> <button type="button" data-del="' + k + '" style="' + RED + '">' + tr('Delete') + '</button></td></tr>').join('')
                || '<tr><td colspan="6" style="padding:12px; color:var(--text-secondary);">' + tr('No reports yet.') + '</td></tr>')
            + '</tbody></table></div>'
            + '<div style="margin-top:10px; display:flex; gap:10px; align-items:center; flex-wrap:wrap;"><button type="button" id="nt-add" style="' + BTN + '">' + tr('+ Add report') + '</button><span id="nt-msg" style="font-size:12px;"></span></div>'
            + '<div id="nt-form"></div>'
            + '<h4 style="margin:18px 0 8px; color:var(--text-primary);">' + tr('Channels') + '</h4>'
            + '<div style="overflow-x:auto;"><table style="border-collapse:collapse; width:100%; font-size:13px; color:var(--text-primary);"><tbody>'
            + D.channels.map((c, k) => '<tr style="border-top:1px solid rgba(51,65,85,0.5);"><td style="padding:6px 8px;">' + (c.enabled ? '🟢' : '⚪') + ' <bdi>' + esc(c.name) + '</bdi></td><td style="padding:6px 8px;">' + esc(c.kind) + '</td>'
                + '<td style="padding:6px 8px; color:var(--text-secondary); font-size:12px;">' + tr(c.has_token && c.chat_id ? 'ready' : 'token or chat id missing') + (!c.builtin && c.has_token && !c.own_token ? ' · ' + tr('default bot') : '') + (c.builtin ? ' · ' + tr('used when a channel has no bot of its own') : '') + '</td>'
                + '<td style="padding:6px 8px; white-space:nowrap;"><button type="button" data-ctest="' + k + '" style="' + BTN + '">' + tr('Test') + '</button>'
                + ' <button type="button" data-cedit="' + k + '" style="' + BTN + '">' + tr('Edit') + '</button>' + (c.builtin ? '' : ' <button type="button" data-cdel="' + k + '" style="' + RED + '">' + tr('Delete') + '</button>') + '</td></tr>').join('')
            + '</tbody></table></div><div style="margin-top:8px;"><button type="button" id="nt-cadd" style="' + BTN + '">' + tr('+ Add channel') + '</button> <span id="nt-cmsg" style="font-size:12px;"></span></div><div id="nt-cform"></div>';
        box.querySelectorAll('[data-on]').forEach(e => e.addEventListener('change', async () => {
            const items = D.items.map((i, k) => k === +e.dataset.on ? Object.assign({}, i, { enabled: e.checked }) : i);
            try { await save({ items }); } catch (x) { e.checked = !e.checked; msg('nt-msg', '✗ ' + x.message); }
        }));
        box.querySelectorAll('[data-edit]').forEach(e => e.addEventListener('click', () => { edit = JSON.parse(JSON.stringify(D.items[+e.dataset.edit])); form(); }));
        box.querySelectorAll('[data-copy]').forEach(e => e.addEventListener('click', () => {
            edit = JSON.parse(JSON.stringify(D.items[+e.dataset.copy])); delete edit.id; edit.enabled = false; edit.name += ' (2)'; form();
        }));
        box.querySelectorAll('[data-del]').forEach(e => e.addEventListener('click', async () => {
            const k = +e.dataset.del;
            if (!confirm(tr('Delete the report') + ' "' + D.items[k].name + '"?')) return;
            try { await save({ items: D.items.filter((_, j) => j !== k) }, tr('✓ Deleted')); } catch (x) { msg('nt-msg', '✗ ' + x.message); }
        }));
        g('nt-add').addEventListener('click', () => { edit = { name: '', enabled: false, when: 'shift_end', template: 'full', channels: ['default'], text: '', cooldown_min: 0, images: 4 }; form(); });
        g('nt-cadd').addEventListener('click', () => { editCh = { name: '', kind: 'bale', base_url: '', chat_id: '', enabled: true }; chForm(); });
        box.querySelectorAll('[data-cedit]').forEach(e => e.addEventListener('click', () => { editCh = Object.assign({}, D.channels[+e.dataset.cedit]); chForm(); }));
        box.querySelectorAll('[data-cdel]').forEach(e => e.addEventListener('click', async () => {
            const c = D.channels[+e.dataset.cdel];
            if (!confirm(tr('Delete the channel') + ' "' + c.name + '"?')) return;
            // a notification left without a channel is switched off, not refused
            const items = D.items.map(i => { const ch = (i.channels || []).filter(x => x !== c.id); return Object.assign({}, i, { channels: ch, enabled: i.enabled && ch.length > 0 }); });
            try { await save({ items, channels: D.channels.filter(x => !x.builtin && x.id !== c.id) }, tr('✓ Deleted')); } catch (x) { msg('nt-cmsg', '✗ ' + x.message); }
        }));
        box.querySelectorAll('[data-ctest]').forEach(e => e.addEventListener('click', async () => {
            msg('nt-cmsg', tr('Sending…'), true);
            try { await call('/api/notifications/channels/test', { id: D.channels[+e.dataset.ctest].id }); msg('nt-cmsg', tr('✓ Sent'), true); }
            catch (x) { msg('nt-cmsg', '✗ ' + x.message); }
        }));
    }

    function checks(name, list, chosen) {
        if (!list || !list.length) return '<span style="color:var(--text-secondary);">' + tr('none') + '</span>';
        const on = new Set((chosen || []).map(String));
        return '<div style="display:flex; gap:6px 14px; flex-wrap:wrap; max-height:150px; overflow:auto;">' + list.map(o =>
            '<label style="display:flex; gap:5px; align-items:center; font-size:12px; cursor:pointer;"><input type="checkbox" data-c="' + name + '" value="' + esc(o.id) + '"' + (on.has(String(o.id)) ? ' checked' : '') + '><bdi>' + esc(o.name) + (o.action === 'notify' ? ' 🔔' : '') + '</bdi></label>').join('') + '</div>';
    }
    const row = (label, html, hint) => '<div style="display:grid; grid-template-columns:minmax(110px,170px) 1fr; gap:10px; align-items:start; margin-top:9px;"><div style="font-size:13px; color:var(--text-secondary); padding-top:5px;">' + tr(label) + '</div><div>' + html + (hint ? '<div style="font-size:11px; color:var(--text-secondary); margin-top:3px;">' + tr(hint) + '</div>' : '') + '</div></div>';
    const num = (id, v, min, max, step) => '<input id="' + id + '" type="number" min="' + min + '" max="' + max + '" step="' + (step || 1) + '" value="' + esc(v) + '" style="' + INP + ' width:90px;">';

    function form() {
        const f = g('nt-form'); if (!f || !edit) return;
        const i = edit, w = i.when;
        let h = '<div style="margin-top:12px; padding:14px; border:1px solid rgba(59,130,246,0.5); border-radius:8px; background:rgba(15,23,42,0.45);">';
        h += row('Name', '<input id="nf-name" dir="auto" maxlength="120" value="' + esc(i.name) + '" style="' + INP + ' width:min(100%,360px);">');
        h += row('When', '<select id="nf-when" style="' + INP + '">' + Object.keys(WHEN_EN).map(k => '<option value="' + k + '"' + (k === w ? ' selected' : '') + '>' + whenTxt(k) + '</option>').join('') + '</select>');
        if (w === 'every_hours') h += row('Every', num('nf-hours', i.hours || 2, 1, 12) + ' ' + tr('hours'));
        if (w === 'daily') h += row('At', '<input id="nf-time" value="' + esc(i.time || '07:15') + '" placeholder="07:15" dir="ltr" style="' + INP + ' width:90px;">', 'The last 24 hours.');
        h += row('Template', tplPick(i.template || 'full'), 'Hover ⓘ for a sample. Preview shows the real one.');
        h += row('Watchers', checks('targets', D.watchers, i.targets), 'None ticked = all.');
        h += row('Pictures', num('nf-images', i.images == null ? (w === 'shift_end' ? 1 : 0) : i.images, 0, S ? S.settings.max_pictures : 6), 'Used by Full report and Pictures.');
        h += row('Channels', checks('channels', D.channels, i.channels));
        h += row('Your own text', '<textarea id="nf-text" dir="auto" rows="3" maxlength="2000" style="' + INP + ' width:min(100%,480px);">' + esc(i.text) + '</textarea>',
            'Empty = only the report. Your text goes above it.');
        h += row('Quiet hours', '<input id="nf-q1" value="' + esc(i.quiet_from) + '" placeholder="23:00" dir="ltr" style="' + INP + ' width:80px;"> – <input id="nf-q2" value="' + esc(i.quiet_to) + '" placeholder="06:00" dir="ltr" style="' + INP + ' width:80px;">', 'Empty = always.');
        h += '<div style="margin-top:14px; display:flex; gap:8px; align-items:center; flex-wrap:wrap;"><button type="button" id="nf-save" style="' + BTN + '">' + tr('Save') + '</button><button type="button" id="nf-prev" style="' + BTN + '">' + tr('Preview') + '</button><button type="button" id="nf-send" style="' + BTN + '">' + tr('Send a sample now') + '</button><button type="button" id="nf-cancel" style="' + RED + '">' + tr('Cancel') + '</button><span id="nf-msg" style="font-size:12px;"></span></div>'
            + '<pre id="nf-out" dir="auto" style="display:none; white-space:pre-wrap; font-family:inherit; font-size:13px; margin:10px 0 0; padding:10px; border:1px solid rgba(51,65,85,0.6); border-radius:6px; color:var(--text-primary);"></pre></div>';
        f.innerHTML = h;
        tplWire();
        g('nf-when').addEventListener('change', () => { edit = read(); edit.when = g('nf-when').value; form(); });
        g('nf-cancel').addEventListener('click', () => { edit = null; f.innerHTML = ''; });
        g('nf-save').addEventListener('click', async () => {
            const it = read(), items = D.items.slice(), k = it.id ? items.findIndex(x => x.id === it.id) : -1;
            if (k >= 0) items[k] = it; else items.push(it);
            try { await save({ items }); } catch (x) { msg('nf-msg', '✗ ' + x.message); }
        });
        const show = async send => {
            msg('nf-msg', send ? tr('Sending…') : '…', true);
            try {
                const d = await call('/api/notifications/items/preview', { item: read(), send });
                const o = g('nf-out'); o.style.display = 'block'; o.textContent = d.text + (d.pictures ? '\n\n[+ ' + d.pictures + ' 🖼]' : '');
                msg('nf-msg', send ? (d.sent ? tr('✓ Sent') : '✗ ' + (d.error || tr('not sent'))) : '', !send || d.sent);
            } catch (x) { msg('nf-msg', '✗ ' + x.message); }
        };
        g('nf-prev').addEventListener('click', () => show(false));
        g('nf-send').addEventListener('click', () => show(true));
        f.scrollIntoView({ block: 'nearest' });
    }
    function read() {
        const i = Object.assign({}, edit), v = id => { const e = g(id); return e ? e.value : undefined; };
        const set = (k, id, n) => { const x = v(id); if (x !== undefined) i[k] = n ? Number(x) : x.trim(); };
        set('name', 'nf-name'); set('when', 'nf-when'); set('hours', 'nf-hours', 1); set('time', 'nf-time'); set('minutes', 'nf-min', 1);
        set('factor', 'nf-factor', 1); set('points', 'nf-points', 1); set('images', 'nf-images', 1); set('text', 'nf-text');
        set('cooldown_min', 'nf-cool', 1); set('quiet_from', 'nf-q1'); set('quiet_to', 'nf-q2');
        const tp = g('nf-tpl'); if (tp) i.template = tp.dataset.v;
        ['procedures', 'targets', 'cameras', 'image_cams', 'channels'].forEach(k => {
            const all = document.querySelectorAll('#nt-form [data-c="' + k + '"]');
            if (all.length) i[k] = Array.from(all).filter(e => e.checked).map(e => e.value);
        });
        return i;
    }

    function chForm() {
        const f = g('nt-cform'); if (!f || !editCh) return;
        const c = editCh;
        f.innerHTML = '<div style="margin-top:12px; padding:14px; border:1px solid rgba(59,130,246,0.5); border-radius:8px; background:rgba(15,23,42,0.45);">'
            + (c.builtin ? row('Name', '<b>' + esc(c.name) + '</b>') : row('Name', '<input id="cf-name" dir="auto" value="' + esc(c.name) + '" style="' + INP + ' width:min(100%,300px);">'))
            + row('Type', '<select id="cf-kind" style="' + INP + '"><option value="bale"' + (c.kind !== 'telegram' ? ' selected' : '') + '>Bale (بله)</option><option value="telegram"' + (c.kind === 'telegram' ? ' selected' : '') + '>Telegram</option></select>')
            + row('Bot token', '<input id="cf-token" type="password" autocomplete="off" placeholder="' + tr(c.builtin ? (c.has_token ? 'saved — leave empty to keep it' : 'the bot token') : (c.own_token ? 'saved — leave empty to keep it' : 'empty = the default bot')) + '" style="' + INP + ' width:min(100%,360px);">')
            + row('Chat id', '<input id="cf-chat" dir="ltr" value="' + esc(c.chat_id) + '" style="' + INP + ' width:min(100%,260px);">')
            + row('Address', '<input id="cf-url" dir="ltr" value="' + esc(c.base_url) + '" placeholder="' + tr('empty = the normal address') + '" style="' + INP + ' width:min(100%,360px);">', 'Only for a gateway of your own.')
            + row('On', '<input id="cf-on" type="checkbox"' + (c.enabled ? ' checked' : '') + ' style="width:16px; height:16px;">')
            + '<div style="margin-top:12px; display:flex; gap:8px; align-items:center;"><button type="button" id="cf-save" style="' + BTN + '">' + tr('Save') + '</button><button type="button" id="cf-cancel" style="' + RED + '">' + tr('Cancel') + '</button><span id="cf-msg" style="font-size:12px;"></span></div></div>';
        g('cf-kind').addEventListener('change', () => { g('cf-url').value = ''; });
        g('cf-cancel').addEventListener('click', () => { editCh = null; f.innerHTML = ''; });
        g('cf-save').addEventListener('click', async () => {
            const n = { name: c.builtin ? c.name : g('cf-name').value.trim(), kind: g('cf-kind').value, bot_token: g('cf-token').value.trim(), chat_id: g('cf-chat').value.trim(), base_url: g('cf-url').value.trim(), enabled: g('cf-on').checked };
            if (c.id) n.id = c.id;
            const list = D.channels.filter(x => !x.builtin && x.id !== c.id).concat([n]);   // the Default one (id 'default') is stored apart by the server
            try { await save({ channels: list }); } catch (x) { msg('cf-msg', '✗ ' + x.message); }
        });
        f.scrollIntoView({ block: 'nearest' });
    }

    function wire() {
        document.querySelectorAll('.tab-button').forEach(b => {
            if ((b.getAttribute('onclick') || '').indexOf("'advanced'") >= 0) b.addEventListener('click', () => { if (!edit && !editCh) setTimeout(load, 80); });
        });
        if ((localStorage.getItem('selectedTab') || '') === 'advanced') setTimeout(load, 1300);
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire); else wire();
    document.addEventListener('mve-lang', () => { if (D) { render(); if (edit) form(); if (editCh) chForm(); } setBox(); txtBox(); });
    window.mveNotify = { load };
})();
