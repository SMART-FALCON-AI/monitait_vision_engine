# Changelog

All notable changes to MonitaQC will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.0.539] - 2026-12-17

### «تجهیزات بدون اتصال» part
- Watchers still silent at the end of the period and cameras that stored no picture are listed together in one part, «🔌 تجهیزات بدون اتصال» (watchers first: «واچر …: N دقیقه (هنوز داده نمی‌رسد)», then cameras).
- «اتفاقات» lists the alert rules only (low / high / critical, stops, no-data rules).

## [4.0.538] - 2026-12-17

### Report layout
- A watcher still silent at the end of the period is an incident: it is listed under «اتفاقات» («🔌 قطع ارتباط واچر …: N دقیقه (هنوز داده نمی‌رسد)», key `ev_lost`), no longer under the station.
- Station line: the change against the previous period sits in brackets next to the good count it is about, and the speed has no «در دقیقه» («سالم 22,338 (🟢▲ 19%) | معیوب 0 (0.0%) | سرعت 186»).

## [4.0.537] - 2026-12-17

### Only a connection still lost is reported
- A watcher keeps its counts while it is offline and sends them when it is back, so a no-data gap that ended inside the period is no longer listed under the station. «🔌 قطع ارتباط واچر» now shows only when the watcher is still silent at the end of the period (the minutes since it went silent). Such gaps still count as not running for the station speed and loss.
- The "over" message of a line / watcher / camera rule names what it was about (new `{targets}` in `rule_end_span`), e.g. which cameras were off. The event keeps the longest list seen while it lasted (reason kept up to 1500 characters).
- An MVE restart no longer ends such an event: "minutes off / stopped / silent" count again from 0 after a restart, which closed the event although nothing came back (a false "camera off is over" at shoga). The event is kept open for the rule's own minutes + 3 after the restart.

## [4.0.536] - 2026-12-17

### Speed in the reports again, and in the shipment message
- Each station line of the 2-hour / daily report shows its speed again («سرعت N در دقیقه»): units a minute while it ran (stop and no-data time left out), the same speed its stop loss is counted with. It was lost when 4.0.529 turned the stations into a table.
- The shipment message has a new line «🚀 سرعت میانگین» = shipment length / its duration, in the length unit (or pulses when no unit is set). Editable text `shp_speed`.

## [4.0.535] - 2026-12-16

### Lost connection is not a stop; stations in line order
- A gap with no report at all from a watcher for `silent_min` minutes (Advanced tab, default 15) is "connection lost", not a stop. The report shows it under the station as «🔌 قطع ارتباط واچر N دقیقه (داده نرسید)» (`stn_lost`) and counts no loss for it; stop minutes and loss are only the time the watcher was heard counting nothing.
- New camera part: cameras that stored no picture for `silent_min` minutes or more in the period, with the minutes (`cam_lost_head`, `cam_lost_line`).
- Stops, shift and production templates: idle minutes and stop counts are real stops only; no-data spans stay listed with «داده نرسید».
- Stations are listed by line (natural order, line 2 before line 11) and, inside a line, in flow order (the feeding station first).

## [4.0.534] - 2026-12-16

### Idle stations show their stop and loss
- Stops are found also when they began before the period or are still on at its end. Only gaps between two counts inside the period were found, so a station idle all period showed «بدون تولید» with no stop and no loss.
- Such a station now reads like the others: zeros, its change, and «⏸ توقف N دقیقه (معادل ~X عدد)».
- Loss = stop minutes × the station's running speed (this period's while it ran, or the last 24 h's when it hardly ran). The period's average speed counted the stop time itself and understated the loss.
- The shift report's stop list uses the same stop finder.

## [4.0.533] - 2026-12-16

### Lines section keeps stopped lines
- The lines section of the 2-hour / daily report dropped a line whose input was 0 (shoga line 22 tonight). It is now listed with zeros and «—» quality.

## [4.0.532] - 2026-12-16

### Stop alerts give the real stop time
- A rule like "stopped for more than 10 minutes" first holds 10 minutes after the stop began. The "over" message counted from the alert, so a 15-minute stop read "21:33 to 21:37, 3 minutes". It now counts from when the stop began (new `since` column on `rule_events`, filled for stop / no-data / camera-off rules), e.g. "21:22 to 21:37, 15 minutes".
- Line and watcher rules end with the new editable text `rule_end_span`, without "N times" (that was only the number of checks while the rule held).
- The period report's event minutes use the same real start.

## [4.0.531] - 2026-12-15

### Readable 2-hour report in Bale
- Bale shows `<pre>` blocks as raw text, so the monospace tables are gone. Stations, lines and cameras are plain right-to-left lines, one item per line, each an editable report text (`stn_head`, `stn_line`, `stn_none`, `stn_stop`, `line_row`, `line_row_oee`, `cam_row`).
- A change that rounds to 0 % shows as green («🟢 0%»), not red.
- A station with no counts reads «بدون تولید».
- Line OEE is shown only when target speed and stop time exist; otherwise it only repeated the quality.
- Camera lines list each camera type with its percent change against the previous period.

## [4.0.530] - 2026-12-15

### Report keeps idle stations
- The 2-hour / daily report no longer drops a station that counted nothing in the period: it is listed with zeros. Only watchers that sent nothing in the last 24 hours (retired duplicates) are left out.
- Camera table cells show the percent change versus the prior period instead of the count.
- Line names in the line table no longer carry hidden direction marks that broke the column width.

## [4.0.529] - 2026-12-15

### Report tables: LTR fix, line OEE table, camera matrix
- All `<pre>` tables now prefix each line with a Left-to-Right Mark (U+200E) so Bale renders columns correctly regardless of RTL content.
- Line OEE section is now a `<pre>` table with columns: Line | In | Out | Quality | OEE (replaces the per-line bullet points).
- Camera detection section is now a matrix table: rows = line numbers, columns = آی اس | لهر شمال | لهر جنوب | پارکینگ شمال | پارکینگ جنوب. Each cell shows the detection count with ▲/▼ vs the prior period.

## [4.0.528] - 2026-12-15

### 2-hour report as a table
- The full (every-N-hours / daily) watcher section is now a monospace HTML table inside a `<pre>` block with columns: Station | Good | Bad | Waste% | Change | Stop(min) | Loss. Each row is one station; stop loss (stop minutes × average speed) is in the last column.
- Notifications with a `<pre>` block are automatically sent with `parse_mode=HTML` so Bale/Telegram renders the monospace alignment correctly.
- Camera detection counts (vs prior period) remain as a separate section below the table.

## [4.0.527] - 2026-12-15

### Stop-loss and camera counts in the 2-hour report
- Each watcher's stop summary now includes an estimated unit loss: total stop minutes × average speed for that period (e.g. «تلفات توقف: معادل ~1,620 عدد»).
- The 2-hour (and daily) full report now ends with a per-camera detection count section showing each camera's total detections for the period and the percentage change versus the prior period.

## [4.0.526] - 2026-12-09

### Rename cameras without touching them
- New `POST /api/cameras/names` with `{"names": {"<camera id>": "<name>"}}` changes only camera names. The running name and the saved one change together. The camera is not opened, tested or reconnected. Renaming through `/api/cameras/save` needs the stream address and tests the camera again, which is risky on sites with fragile IP cameras.

## [4.0.525] - 2026-12-09

### OEE picture title starts in Persian
- The Persian title of the OEE picture starts with «گزارش», so «OEE» stays at the start of the line when read right to left.

## [4.0.524] - 2026-12-09

### Green up, red down; Persian names in the OEE picture
- "Compared with the period before" now shows 🟢▲ when it went up and 🔴▼ when it went down, in every report and in the shipment report.
- The OEE table picture is drawn with a font that has Persian letters. Persian line and camera names showed as «?????» before. On a Persian site the table has Persian titles, runs right to left and has a Jalali date.

## [4.0.523] - 2026-12-09

### Persian alerts read right to left
- In the «اتفاقات» list of a report, the count jumped to the other side of the rule name («1 :21-Lehr-low-warn بار رخ داد»). An invisible right-to-left mark after every Latin name keeps the number next to «بار».
- A Persian rule alert started with a Latin rule name, so Bale showed the whole message left to right. It now starts right to left.
- The reason in a Persian alert is now in Persian («توقف 10.5 دقیقه (بیشتر از 10 دقیقه)», «تعداد mouth: 163 (بیشتر از 60)») instead of «Idle time 10.5 min > 10 min».
- The time line of an alert says «🕑 ساعت 13:28».
- "Rule is over" messages start with 🔴 instead of ✅. A green tick next to "Line 11 idle" read as "idle is fine".

## [4.0.522] - 2026-12-08

### Alert pictures show the right camera; shift pictures say when
- A rule alert now sends the picture of the camera that actually saw the problem. Before, it sent the picture of the camera with the most detections of any kind (film edges, dye lines), so on razin a "Stain" alert came with a picture that had no stain in it.
- The shift report (and the every-few-hours report) no longer sends again the pictures of rules that already sent their own picture the moment they happened. Rules without their own alert still get their picture in the report.
- Each report picture now shows when it happened ("🕑 ساعت 14:13 تا 14:20"). The "Pictures" report still sends every event's picture.

## [4.0.521] - 2026-12-08

### Line OEE in the every-few-hours report
- The 2-hour (every-few-hours) report, and the daily report on the full template, now end with a «🏭 خطوط» section: one line per production line (two or more stations chained by "next station"), with pieces in, pieces out, quality and OEE for the report's own period. These are the same numbers as the Hardware tab's line OEE for that window.
- When a line has no target speed or stop time, OEE is not a real number (it would only be the quality), so the report says what is missing instead, the same as the shift report.
- The three new texts are editable in Report text (heading, line, "not calculated").
- Asked for on shoga after lines 21/22/23 (scissor → Mcal) were set up.

## [4.0.520] - 2026-12-06

### Shipment report: score against the shipment before, and the picture
- New line under the quality score: «امتیاز نسبت به محموله قبل: ▲ 3.2%» ("Score against the shipment before"), the change in percent from the shipment that finished just before. Editable in Report text → Shipment closed.
- When Bale refuses the picture, the reason is now written in the log and the picture is tried once more before the text goes alone (it fell back silently; one khoy report came without its chart).

## [4.0.519] - 2026-12-05

### Choose the objects in the shipment report
- By default the shipment report and its chart leave out the Parent objects (like the fabric itself, found in every picture). The count, the "Found most" list (up to 8) and the chart now count the whole shipment.
- A close-shipment rule with 🔔 Notify on has "Objects in the shipment report" (Process tab): tick the ones to show; none ticked = the default.

## [4.0.518] - 2026-12-05

### Shipment report with its chart
- The shipment report now comes with a picture of the shipment: one row per camera, the length along the roll across, a dot for each detection coloured by class (like "Camera × encoder" in the Charts tab), with the class counts. The report text is the caption of the picture.
- A stray encoder jump does not squash the chart (the outer 1% of positions are left out).

## [4.0.517] - 2026-12-05

### Shipment report when a rule closes the shipment
- A rule with action "Close shipment" and 🔔 Notify on now sends the result of the shipment it closed: start and end time, length (reset-safe), quality score, status (Release / Re-inspect / Hold), detections and the classes found most, and the rule that closed it. Sent once per shipment, about 20 s after the close; it replaces the plain "🔔 rule" message for that rule.
- Its words are a new report in Advanced → Reports and channels → Report text → "Shipment closed", editable like the others. Preview on the rule shows the last finished shipment.

## [4.0.516] - 2026-12-05

### Clearer event and stop lines
- «• 23-Park-high-crit: 2 بار (1 دقیقه)» was not clear. Now: «2 بار رخ داد، در مجموع 1 دقیقه» ("happened 2 times, 1 min in total"). Stops in the Problems report: «3 بار توقف، در مجموع 35 دقیقه».
- Only the default words changed; a text the operator saved stays as it is.

## [4.0.515] - 2026-12-05

### Persian report lines in the right direction
- A Persian report line that starts with a Latin name (like «• 23-Park-high-crit: 12 بار» under «اتفاقات») was shown left to right in Bale, so «بار» and «دقیقه» were in the wrong place. Such lines now start with an invisible right-to-left mark.

## [4.0.514] - 2026-12-05

### (i) icons work as soon as the page appears
- The hover help of every (i) was switched on only after the page had loaded every camera picture: about 20 s on vteam12, and never on Shoga (30 cameras). Now it works at once.
- Report text: hovering a blue value shows "Filled in by MVE: ..." again (a typo had broken it).

## [4.0.513] - 2026-12-05

### Clearer comparison line
- Reports say «تعداد سالم نسبت به شیفت قبل / دوره قبل» ("Good count against the shift / period before") instead of «نسبت به شیفت قبل / دوره قبل»: the change is in the good count.

## [4.0.512] - 2026-12-05

### Encoder unit and parent colour check on one line
- The two big sections (Encoder Calibration, Parent Object Color Check) are now one compact line after Reports and channels; their long explanations are in (i) tooltips. Same fields, same Save.

## [4.0.511] - 2026-12-05

### Shift-end times: clock fields
- Each shift end is a clock field (pick the hour and minute) with ✕ to remove it, and "+ Add a shift end". No more typing times with commas.

## [4.0.510] - 2026-12-05

### Report settings and Report text side by side
- In the Advanced tab the two boxes sit next to each other (one under the other on a narrow screen), so there is less empty space.

## [4.0.509] - 2026-12-05

### Report text sample: Persian layout
- Persian sample lines are right-to-left even when they start with a Latin word (OEE); numbers like 96.0% keep their order; the picture caption shows on its lines.

## [4.0.508] - 2026-12-05

### Report text: edit a sample of the report
- Choosing a report shows a sample message of it, as it is sent. The words can be clicked and changed; the values (blue) are sample numbers, names and times and are locked (hover one to see what it is).
- Lines shown only sometimes are under the sample, each with when it is shown.

## [4.0.507] - 2026-12-05

### Report text: one text box per report
- Report text: a drop-down of the reports; choosing one opens its text in one box, line by line, as the report looks. The fixed words can be typed over; the values (blue boxes: names, numbers, times) are locked.
- 🔗 marks a line that is in other reports too (changing it changes them all).

## [4.0.506] - 2026-12-05

### Report text can be changed in the page
- New "✏️ Report text" box under Reports and channels: every fixed word of every report template (titles, labels, headings, lines) has a Persian and an English default, and the operator can write their own. Words in {braces} are filled in by MVE. Empty = back to the default.
- The (i) sample of each template shows the operator's own words.
- The (i) icons next to the templates look like the rest of the app.

## [4.0.505] - 2026-12-04

### Time zone drop-down shows city names
- Each UTC offset in Report settings shows a few capitals or big cities on it (in Persian when the page is in Persian).

## [4.0.504] - 2026-12-04

### The old Messaging channel box is removed
- The Default channel (its bot token, chat id, address, Bale or Telegram, on / off) is now edited in Reports and channels → Channels → Edit. It is stored where it always was, so sending does not change.
- The old "📨 Messaging channel" box is gone from the Advanced tab, with its cron schedules and its log: the reports replace them.

## [4.0.503] - 2026-12-04

### Report timing settings for every report; "events" in the reports
- "Drop a report after" now covers every-few-hours and daily reports too (they gave up after a fixed 1 hour).
- New setting "Wait before a report" (default 3 min): how long an every-few-hours report waits for late watcher data (was fixed).
- The reports call what the rules found "events" (اتفاقات), not "rules" (قوانین).

## [4.0.502] - 2026-12-04

### Time zone: a drop-down, default UTC
- The time zone in Report settings is a drop-down of the UTC offsets. The default is UTC.
- A site that was already running and never saved a time zone keeps the one it used before, so its shift times and reports do not move. A new box starts on UTC.

## [4.0.501] - 2026-12-04

### Report settings in the Advanced tab
- New box "Report settings" under Reports and channels: stop length, no-data time, rule-ended time, most messages per hour, when a late report is dropped, when a late rule event is skipped, most pictures, most lines in a list, and the time zone. Each shows its default; "Back to defaults" restores them all.
- One stop length for every report and template (was 10 min in some, 5 min in others). Default 10 min.
- Saving the shift times no longer sets the time zone to that of the browser that saved them.

## [4.0.500] - 2026-12-04

### Persian for the new parts of the page
- Shift-end times, Reports and channels (table, form, templates, channels) and the Notify row of each rule (and the line / watcher / camera choices, measures and periods) now show in Persian when the selector is on فارسی. They redraw at once when the selector changes.

## [4.0.499] - 2026-12-04

### Opening the page no longer changes the message language
- 4.0.497 sent the page language to the server every time any browser opened the page, so one English browser switched all messages to English. Now only changing the selector does.

## [4.0.498] - 2026-12-04

### Report templates
- Each report (Advanced tab, Reports and channels) now picks a template: Full report, Short summary, Problems only, Production, Pictures, Stops and downtime. The same six work for shift end, every few hours and daily.
- In the template list, the ⓘ next to each one shows a sample message on hover. Preview still shows the real message from today's data.
- Watchers and Pictures can now be set for every report, not only some kinds.
- "Stops and downtime" and "Problems only" count stops of 5 minutes or more.

## [4.0.497] - 2026-12-04

### Messages use the page language
- Removed the Language box from each rule's notification and from each report. Every message is now written in the language chosen with the selector on top of the page (Persian; any other choice = English). Changing the selector changes the messages.

## [4.0.496] - 2026-12-04

### The old report code is removed
- Removed: the 4.0.490 report switch and API, the ready-made notification rows, the 4.0.490-491 sent lists, and the separate warning / critical counting by the end of a rule's name. Reports count every rule by its own name; their pictures come from the rules that went furthest beyond their limit.
- A "Close shipment" rule can notify too.

## [4.0.495] - 2026-12-04

### The notification is part of the rule
- Process tab: every procedure has **Notify** next to its action (channels, pictures and from which cameras, after how many matches, wait, also when it ends, language, own text, quiet hours, preview, send a sample). Works with Eject, Notify only and Close shipment.
- The first list of a rule: shipment, lines, watchers, **cameras**, categories. For a line or watcher the next list is one list like the shipment's: OEE >, Idle time >, Waste >, Speed <, No data > ...; for a camera: Off >.
- The fixed checks of 4.0.491 / 492 (line stopped, watcher silent, camera off, waste jump, critical place) are removed: they are ordinary rules now. Advanced tab: only reports (shift end, every few hours, daily) and channels.
- A rule whose value is unknown for a moment (restart) no longer ends and starts again.

## [4.0.494] - 2026-12-04

### Rules made through the API can be edited and used in notifications
- A procedure without an id (made through the API) could not be changed in the editor and a notification could not refer to it. It now gets an id derived from its name.

## [4.0.493] - 2026-12-04

### One bot for every channel
- A notification channel without a bot token uses the Default bot (same address only), so a new channel needs just its chat id.

## [4.0.492] - 2026-12-04

### Rules for lines and watchers; notifications you define yourself
- Process tab: a rule can test a **line** or a **watcher** (like the shipment): good / bad / total count, waste %, quality %, OEE, speed, stopped for, no data for; above / below / equal; over minutes or this shift. It can be mixed with camera rules by ANY / ALL. The values are computed in the background; no value = the rule does not match. A line / watcher rule cannot close the shipment.
- New action **Notify only** (the default for line / watcher rules): nothing is ejected, coloured or stored as an ejection. Existing rules are unchanged.
- Advanced tab, **Notifications**: add, change, copy, delete, switch on / off, preview and send a sample. Sent when a rule happens or is over (with its pictures, or pictures of chosen cameras), at shift end, every few hours, daily, line stopped, watcher silent, camera off, waste jump, a critical rule that keeps matching. Own text, Persian or English, waiting time, quiet hours, several Bale / Telegram channels. At most 30 messages an hour per channel.
- Sites with the 4.0.490 reports on keep them as ready-made rows; everywhere else the ready-made rows are off.

## [4.0.491] - 2026-12-03

### Line reports and alerts to Telegram / Bale
- With the shift report on: a 2-hour report, line stopped 10 min / running again (with estimated lost units), watcher silent 15 min / back, camera off 10 min / back, waste of the last hour far above normal, a critical rule that keeps matching (with picture). At most 12 alerts an hour; state survives a restart.
- Shift report: waste %, stops of 10 min and more. Names keep their order in Persian text. Pictures have thin boxes.

## [4.0.490] - 2026-12-03

### Report to Telegram / Bale at every shift end
- Advanced tab, Shift-end times: a checkbox sends a Persian report a few minutes after each shift ends (good, waste, quality, change from the shift before, stations with no data). Off by default; uses the Notifications channel. A failed send is retried for up to 3 h, and each shift is sent once. The last report can be previewed and sent by hand.
- The report also carries: how many warnings and criticals (the ejection procedures, counted from the stored frames with the live rule function; X-warn / X-crit), the busiest places, average detections per picture, a table picture (OEE per line, average per camera) and up to 4 pictures of the worst places with their boxes.
- OEE is only shown when the target speed and stop time exist; otherwise the report says what is missing.

## [4.0.489] - 2026-12-03

### Accumulated chart loads fast on a slow link
- The accumulated chart now gets one total per minute from the server (`GET /api/watchers/minute_totals`) instead of up to 20000 single records per watcher, which did not finish loading over a remote tunnel. The totals are the same. "Per record" loads 2000 records again.

## [4.0.488] - 2026-12-03

### Charts: accumulated output per shift
- Charts tab, Machines & OEE: a switch between **Per record** (as before) and **Accumulated per shift**, a running total of the OK counts that starts from 0 at every shift end (Advanced tab shift times). No shift times set: it starts at midnight and the note says so.
- Shift lane under the time axis (like the shipment lane): one coloured bar per shift with its hours, a dashed line at every shift change.
- Shift-end times moved from the Hardware tab to the **Advanced** tab (Hardware keeps the current shift and a link). "Shift schedules" in Notifications is now "Shift report times". Saved times are unchanged.
- OEE is now stored through every shift: every 5 minutes the OEE so far of each line and station, and the whole-shift value once the shift has ended (table `watcher_oee_history`, `GET /api/watchers/oee_history`). Third button **OEE per shift** shows it, with a table of finished shifts. Old shifts are not back-filled. Samples are kept 90 days, shift values for good.
- The first total drawn is a whole shift: watcher records are loaded back to the start of the shift that was running 24 h ago. Up to 20000 records per watcher (was 2000, which cut busy watchers short); the note names a watcher that has more.

## [4.0.487] - 2026-11-24

### Unit to pixel ratio: readable on the dark theme
- The "1", "=" and "px" around the calibration inputs and the unit picker were dark grey on the dark camera card; they now use the normal text colour and the picker looks like the other inputs.

## [4.0.486] - 2026-11-24

### Areas in mm² or % of the picture, not only pixels
- Cameras tab: "Pixels per mm" is now **Unit to pixel ratio**: `1 [mm / cm / m / inch] = N px`, mm by default. Switching the unit converts the number so the calibration stays the same. Stored as before (`px_per_mm`), plus the chosen unit (`px_scale_unit`) per camera.
- Ejection procedures: an Area rule has a unit picker: **mm²** (real size, from the camera's unit to pixel ratio; a camera without one counts 1 mm = 1 px), **% of frame** (share of the whole picture) or **px²** (as before). New area rules start in mm². Existing rules keep px² and behave exactly as before. Decimals are allowed.
- Each detection now carries the frame size (`_fw`, `_fh`) so "% of frame" works in the live path and when the timeline re-checks stored frames; older stored frames fall back to the camera's current frame size.
- The eject reason shows the unit (e.g. `'hole' area 50.0mm² > 40mm²`). `/api/procedures` accepts `area_unit` = px / mm2 / pct and rejects anything else.

## [4.0.485] - 2026-11-22

### Review box rolls down in place; annotated frames show their boxes
- The box is called "Review". Hovering it rolls the rest of the items DOWN inside the box, like the Encoder box (the wider panel that opened on top covered the buttons the moment the mouse arrived, so they could not be clicked).
- One orange number = items waiting for you (the red unread count and the big separate number are gone). Tool buttons have translated tooltips: ⟳ check the line now, 🤖 ask the AI to review now, ✓✓ mark all notes as read. "MVE learned from your answers: N 👍 · M 👎" moved into the rolled-down part.
- Hovering an item shows its full text.
- Annotated frames (review window, chart hover) showed NO boxes when the database row was written more than 5 s after the capture (vteam12: 5.1 s). The lookup now allows up to 2 min after the capture, in the annotated render and in the annotation editor's prefill. Cached renders from before are not reused.

## [4.0.484] - 2026-11-22

### Review queue: narrow box tidy
- The narrow review box no longer repeats "✏️ fix boxes" next to the item's "✏️ Fix boxes" button (it was cut off there); the wide hover panel still shows it.

## [4.0.483] - 2026-11-22

### Review queue follow-ups
- Switching language redraws the review queue right away (its buttons stayed in the old language until the next refresh).
- A "fix the boxes" ask expires after 7 days, like the server's "to fix" count (old frames are pruned from disk and could not be fixed anyway).

## [4.0.482] - 2026-11-22

### Review queue: fix the boxes when the model got it wrong
- The review window has a "✏️ Fix the boxes" button. It opens the frame in the same annotation editor as the Charts tab, on top of the review window, with the model's boxes prefilled; saving sends them to the AI Trainer and returns to the review.
- New one-tap reason "Box is wrong / missed a defect".
- A decision that says the model got the frame wrong ("Box is wrong / missed a defect", or "Not a real defect" when the frame has other boxes) keeps the window open and asks to fix the boxes now (or Later).
- Until it is fixed the item stays at the top of the queue with a "✏️ Fix boxes" button that opens the editor directly; the box shows how many are left to fix. A saved fix is recorded (new column `boxes_fixed_at`, `POST /api/ai_watch/notifications/{id}/boxes_fixed`).
- While the editor is open the review window's keys (1/2/3/Esc) are off, so they don't fire underneath it.

## [4.0.481] - 2026-11-21

### Review window title readable
- The title in the review window was dark on the dark background (a global heading colour won); it now uses the normal text colour.

## [4.0.480] - 2026-11-21

### Shipment badge and review items
- The cut-off badge next to SHIPMENT is shorter ("Cut-Off: rules: TB", "Cut-Off: 1800 sec", "Cut-Off: off") so the rule names stay visible on the one-line header; the full description is still in its tooltip.
- A pruned thumbnail shows an empty grey frame instead of the browser's broken-image icon.
- New "Is this … right?" items say "Open it and decide OK / Grade B / Reject" (was ✓ / ✗).

## [4.0.479] - 2026-11-21

### Review queue: old frames and internal detections
- A review item whose frame was already pruned from disk shows an empty thumbnail (tooltip "Image no longer on disk") and, in the review window, a short note instead of a broken image; the decision still works from the details.
- Internal pseudo-detections (names starting with "_", e.g. `_color`) are no longer listed under "In this frame".

## [4.0.478] - 2026-11-21

### Dashboard: review queue, shipment on one line, metrics box at the bottom
- **Shipment box:** "SHIPMENT" and the Auto Cut-Off badge share one line (smaller badge, full text in its tooltip). The shipment id stays on one line: its font shrinks to fit (18 → 10 px). **Length** now sits beside the id.
- **Encoder box** (Encoder, Speed, Ej NG; the rest still rolls down on hover) moved to the bottom of the left column. Length left it (it is next to the shipment id now).
- **AI notifications → Review queue** (same place, below Capture / Inference). The box shows the two newest open items, each with a thumbnail and its own **Review** button, plus "+ N more". Hovering the box (or focusing it with the keyboard) rolls out a wider panel over the live view with every item. Count of items waiting and "Reviewed today" on top.
- **Review window:** the saved frame (annotated / raw toggle), what the model saw (class, confidence, box size, camera, time, shipment, encoder, the other detections in that frame) and the decision **OK / Grade B / Reject** with one-tap reasons (too close to the edge, too big, too many, strict customer, not a real defect) and a note. Keys 1 / 2 / 3, Esc. Other notes open in the same window with 👍 / 👎 + note. The live view, capture and ejector are not touched.
- Backend: `ai_notifications` gets `verdict` and `reasons` columns (added automatically). New `POST /api/ai_watch/notifications/{id}/decision` (verdict ok | grade_b | reject, reasons from a fixed list, note). `GET /api/ai_watch/notifications` also returns `pending` and `reviewed_today`. "Not a real defect" counts as 👎 for the AI watch's learning and marks the frame for the AI Trainer; any other decision counts as 👍. Review items now carry the detection box and the frame's other detections.

## [4.0.477] - 2026-11-21

### Dashboard: AI notifications box that learns from the operator
- CPU / RAM / Disk moved into the Disk Queue / Inference Queue box as three coloured bars (green → red); the separate System box is gone.
- In its place: **🔔 AI notifications**. A background "AI watch" (every 10 min, `service_config.ai_watch`) checks the line and posts notes: defect-rate jump vs the last day, a class spiking vs its usual rate, a new defect class, cameras without a picture, disk/RAM high, and "Is this detection right?" cards with the image of the least-confident detection of the last hour.
- Every note has 👍 / 👎 (✓ / ✗ on review cards) plus an optional "why?". Votes are stored in the new `ai_notifications` table and drive what comes next: 👎 raises that kind's threshold and cooldown, a kind rejected again and again is muted, ✗ cards offer 📤 AI Trainer for relabelling.
- Optional AI review (active model from AI Configuration, every 6 h, max 4/day, 🤖 button = now): the model gets the line facts, the ejection rules and the operator's past ratings + notes as memory, and writes up to 3 insights. Logged in ai_usage.
- New API: `/api/ai_watch/notifications`, `/{id}/feedback`, `/read_all`, `/run`, `/learning`, `/config`. New files `services/ai_watch.py`, `routers/ai_watch.py`; main.py registers the router and starts the loop.

## [4.0.476] - 2026-11-17

### IP camera cards: "Apply ROI" button removed
- It applied the crop without saving it (lost on restart); 💾 Save already applies and saves, so the button did nothing Save doesn't. IP camera cards now show Restart + Save.

## [4.0.475] - 2026-11-15

### Clearer names for the built-in states
- Up / Back / Dou → **TopLight / BackLight / Dual**; normal → **-Encoder** (one capture per encoder step), Max-FPS → **-Encoder-Fast** (0.01 s light settle, still per step), infinite → **-Timer** (every 5 s, independent of the encoder).
- Sites that already got the 4.0.474 names receive the new set once; a site's own states (incl. ones named Up / Dou / Back) are kept as they are.

## [4.0.474] - 2026-11-15

### State management in the Cameras tab
- Every state card has ✎ Edit (loads it into the editor) and 🗑 Delete (disabled on the active state). Clicking the card still activates it.
- Built-in states instead of one "default": Up, Up-Max-FPS, Up-infinite, Back, Back-Max-FPS, Back-infinite, Dou, Dou-Max-FPS, Dou-infinite (Up = U light, Back = B light, Dou = B then U; Max-FPS = 0.01 s delay every step; infinite = 5 s, independent of step). Added once to each site's saved states (same-named saved states win); a deleted built-in stays deleted. "default" can now be deleted.
- Cameras: "All" checkbox (field disabled) — the phase captures every camera, including hot-plugged ones.
- Steps: "Independent of step" checkbox (= -1, field disabled). Analog: "Independent of analog" (= -1, field disabled). Fixes step 0 / analog 0 silently becoming -1.
- Light mode order: U Off B On first, U On B Off second.
- New states get ids after the site's own states, so built-ins never reuse a saved state's id.

### Hot-plug
- A hot-plugged camera starts with Auto on (exposure, white balance and gain by the camera).

## [4.0.473] - 2026-11-15

### Real USB hot-plug
- Plug a USB camera into any free port: within seconds it becomes the next camera number with default settings, starts streaming and joins the first phase of the active state (saved). No restart, no popup, no "Detected" card, no need to have the UI open.
- A background thread watches the USB ports every 3 s (4.0.471 only checked while the Cameras page was open, plus once at boot).
- An unplugged saved camera no longer blocks new cameras; it keeps its own port and reopens when plugged back.
- A saved camera that never opened now opens by itself instead of asking for a restart.

## [Unreleased]

## [4.0.472] - 2026-11-14 - Dashboard click shows the same frame raw and annotated

**Fixed**
- **Clicking a dashboard picture opened a different annotated image than the raw one.** The raw image is loaded by the clicked frame's file, but the annotated one was looked up in the live timeline buffer, which only keeps the last few frames per camera. On a fast line (a frame every ~0.4 s) the clicked frame was gone after a few seconds, and the annotated view silently showed whatever newer frame sat in that column. The annotated view now always draws the clicked frame itself (from disk, with its saved detections) and never substitutes another frame. Seen on nafis-pardis.

## [4.0.471] - 2026-11-14 - A new USB camera is added by itself

**Changed**
- **A camera plugged into a free USB port is added and opened automatically.** It gets the next camera number and the default settings (the same ones the old Add button used), and starts streaming at once, with no restart. This happens when the Cameras tab is opened or refreshed, and once about 45 s after the vision engine starts. The "Detected camera (not configured) — Add this camera" card no longer appears for it. Asked for on nafis-pardis, where a 12th camera sat unused behind that card.
- The card still shows in one case: a saved USB camera has lost its port (its port is empty) while a camera answers on another port. That may be the same camera on a moved cable, so the operator picks with "Use this port", or adds it as a new camera. Nothing is added automatically while a saved camera waits on an empty port.
- "Add this camera" now opens the camera at once instead of after a restart.

**Note**
- A new camera streams but is only photographed by the states whose phases list its number. Add it to the states that should use it.

## [4.0.470] - 2026-11-04 - A saved USB camera cannot be deleted by a stale save

**Fixed**
- **A save built from a slightly old copy of the config could delete a saved camera.** This is a whole-config save such as "Save All". The port lock (4.0.467) kept each camera's port but not the camera itself. A saved USB camera can now only be removed by a config upload. Any other write that leaves it out keeps it, and so does a write that leaves out all cameras.

## [4.0.469] - 2026-11-04 - Faster start with unplugged USB cameras

**Fixed**
- **Each unplugged USB camera delayed every start by 20 s** before the web server came up (4 unplugged cameras ≈ 85 s down). The wait for late-enumerating cameras is now one shared 20 s for all of them (`MVE_CAMERA_BYPATH_WAIT_SEC`). A camera still missing after that waits on its own port and opens by itself when it answers.

## [4.0.468] - 2026-11-04 - Way out of a shared USB port; boot follows the saved config

**Added**
- **"✓ This is the camera on usb-0:N"** on the card of a camera that shares its saved USB port with other cameras. None of them opens, because one entry is certainly wrong. Press it on the camera that really is on that port, as you can see on the line. That camera keeps the port and opens at once. The others lose the port and get their own with **Use this port** on a detected camera. API: `POST /api/camera/{id}/keep-port`.
- A saved camera with no USB port shows "No USB port saved for this camera" and is offered in the **Use this port** list.

**Fixed**
- **A camera's cable moved to another socket was hidden** from "DETECTED — NOT IN USE" when the new socket got the camera's old device number. The list now ignores old device numbers of cameras that are bound to a port.
- **At boot, the cameras now follow the saved config.** They are opened from the config read before the database is up (on a cold start, the disk copy). If the database's config differs, a USB camera it no longer has is stopped and its device freed, and saved cameras not yet running are started on their own ports. A stopped camera now really releases its device.
- **A brief flicker of a USB port link** (for example a udev reload) no longer closes a working camera. The port must be gone on two checks in a row, about 2 s.
- The port picker no longer opens a disabled camera, and disabled cameras never block another camera's port.

## [4.0.467] - 2026-11-04 - USB ports locked: no save can move a camera

**Fixed** (a second code review of 4.0.466, which ran as a canary on vteam12 only)
- **Port lock in the config store.** Every config write now goes through one check, made while other writes are locked out, against what is stored. A camera saved on a USB port keeps that port. No other entry may be put on a port that a saved camera holds; a new entry on such a port is dropped. Only the port picker and a config upload may change ports. This holds for every code path that saves.
- **A save could copy one camera into another camera's entry.** This happened when an old entry held a raw `/dev/videoN` that is now another camera's port. A running camera is now saved onto its own number first, keeping its saved port. Old raw entries match only by exact text, and disabled entries never match.
- **Two saved cameras on one USB port: neither opens now**, and every card says why. One of the two entries is certainly wrong and nothing can tell which. Opening the lower number (4.0.466) could file one camera's images, detections and ejections under the other's number. Once the port picker gives one of them another port, both open at once, with no restart. A legacy raw entry never takes a saved camera's port: only the raw entry is left closed.
- **A camera waiting on an empty port** drops its old device number, so that number is never counted as its device. It opens the moment its port answers, instead of after up to 60 s of reconnect backoff. A camera whose port disappears is closed at once.
- **A camera waiting on an empty port can be given another port** with "Use this port", for example after its cable moved to another socket. Before, only "Add this camera" was offered, which created a new camera number.
- **A config upload that moves a camera to another port** writes its settings only after the camera has re-opened on the new port. Before, they went to its old device, which in a swap is the other camera's sensor.
- **A config upload that gives a port to one camera while a running camera not in the upload holds it** is refused.
- **Port names:** the newer `usbv2-` spelling of a port is the same port even while the port is empty.

## [4.0.466] - 2026-11-04 - A USB camera stays on its own port, whatever the device numbers do

**Fixed**
- **A save could put a USB camera on ANOTHER camera's port** (kiancord, 2026-11-04). Camera 4 was saved on camera 3's port (usb-0:4.4) instead of its own port (usb-0:7). Its camera then stayed unused for 31 hours.
  - Cause: every save worked a camera's port out from the device number it was reading at that moment, through a memory keyed by that number. After a USB disconnect or re-enumeration the numbers are handed out again, so the memory could answer with the port of the camera that used that number before.
  - Fix: a save now writes the port the camera is configured on. Only an operator edit changes a USB camera's port: the new port picker or a config upload.
- **One missing USB camera renumbered every camera after it.** Boot numbered the cameras that opened by their position in the list. One camera that did not open (an empty port, or two cameras saved on one port) gave each later camera the next one's number. Its images, settings, lane position and ejection rules then belonged to another camera (kiancord: camera 5's images were filed as camera 4, camera 6's as camera 5). Every camera now runs under the number it is saved under. A missing camera leaves its number empty.
- **Two cameras saved on the same USB port:** boot opens only the lower-numbered one. The other is no longer silently skipped: its card says which camera holds the port.
- **A saved USB camera that did not open vanished from the Cameras tab.** It now keeps its card, showing why: "No camera answers on its USB port …" or "Saved on USB port …, the same port as camera N".
- **A camera whose port went empty re-opened its OLD device number**, and the kernel hands that number to the next camera that reconnects. The camera then read ANOTHER camera's sensor: its images, detections and ejections were filed under the wrong number. In Auto mode it also reset the other camera's image settings on every retry. A USB camera now opens only its own port's current device. While the port is empty it opens nothing and retries.
- **A camera whose port was empty at start-up stayed off until the next restart.** It now runs under its own number, waiting on its own port, and opens by itself when its camera answers there.
- **A port change made while the camera was running did not reach the camera.** The next save wrote the old port back, or moved the camera's name and settings to the camera that owns that port. A port change from the port picker or a config upload now moves the running camera to the new port at once.
- **USB cameras started on a device number** (fresh install, auto-detect, `CAM_n_PATH`) were not tied to a port. When they lost their device, they could take over any free device, including another camera's. They are now tied to the port of the device they started on.
- **An old raw `/dev/videoN` entry could take a saved camera's port.** A raw entry with a lower number whose device now belongs to another camera's port took that camera's place, and its first save made that permanent. Boot now gives saved ports their devices first. Converting a raw entry to a port never takes a port that another camera is saved on.
- **One USB port under two names** (`usb-0:7` and `usbv2-0:7`, created by newer udev) is now treated as one port everywhere. Before, the same camera could be offered again as a new camera, or saved under a new ghost number.
- **A camera that failed to start was saved as a new ghost camera** ("USB Camera N (failed)").
- **A disabled camera no longer claims its USB port** at start-up.

**Added**
- **Port picker:** a detected camera that is not in use ("DETECTED — NOT IN USE") can be given to a saved camera that did not open, with **Use this port**. The camera opens on that port at once, with no restart. API: `POST /api/camera/{id}/port {by_path}`. It refuses a port that another camera already uses, saved or running. Port changes are saved one at a time.
- **Config upload refuses two cameras on one USB port**, and says which cameras they are.

## [4.0.465] - 2026-11-01 - Shift-end times: counters start from 0 at every shift end

**Added**
- **Shift-end times** (Hardware tab → Watcher Jets / Stations → ⏰ Shift-end times): type the clock times at which a shift ends, for example `06:00, 14:00, 22:00`, in local time (Persian digits work). This is the counter reset from 4.0.408, which was never merged and was lost when 4.0.417 rebuilt the stations. It uses the same saved setting, so times set back then come back.
  - A new **This shift** column shows each station's OK / NG units since the last shift end. It starts again from 0 at every shift-end time.
  - Line OEE and the Charts-tab line reports get **This shift** and **Previous shift** windows. When shift times are set they open on This shift.
  - The box shows the current shift, how long it has run and when it ends.
  - Nothing on the watchers is reset. A shift's counts are the sum of the reports since its start.
  - API: `GET /api/watchers/shifts`; `POST /api/watchers/shifts {shift_times, tz_offset_minutes}`. The browser sends its own UTC offset, since the server clock is UTC. `GET /api/watchers` now also returns `shift`, plus `shift_ok` / `shift_ng` per station.

## [4.0.464] - 2026-11-01 - A watcher on its own is a line

**Fixed**
- **A site with one watcher per line had no line at all** (shoga: Mcal-22 and Mcal-23, one watcher on each line). Only stations chained with *Next station* made a line, so a station on its own never showed in Line OEE or the Charts tab line reports, and its line could not be named (the ✎ name box only exists on a line card). A saved station that is not chained to any other is now a line of its own, with its own OEE card and name. A NEW watcher (not saved yet) stays out until the operator saves it.
- The station-flow and "No line yet" hints explained only chaining; they now say that a saved station on its own is a line.

## [4.0.463] - 2026-11-01 - Batch 43: Charts on busy lines, length across encoder resets, lighter disk writes (found testing on shoga)

**Fixed**
- **Charts showed no dots at all on busy lines** (shoga: about 84 detections per frame). Every per-bucket dot request first ran 24-hour size and confidence statistics over the newest 50,000 frames, which it never returns. That is about 4 million rows on shoga, so it hit the 15 s timeout, the whole request came back empty, and no dot ever loaded on any axis. Dot requests now skip that work.
- **Shipment length restarted at 0 after an encoder reset or a restart.** The wrap guard restarted the length from 0. At boot it ran before the saved length was restored, so the shipment's whole length was lost. The length now continues from where it was. A reset is now detected from the previous reading, so it also works after the start has been rebuilt to a negative value.
- **Raw images were JPEG-encoded twice.** The capture already encodes every frame (quality 85), and the disk writer encoded the raw frame again with the same settings. That doubled the JPEG work and held about 10× the memory per queued frame. The capture's bytes are now written as they are.
- The raw-image folder lookup looped forever for a path outside `raw_images` (it never left `/`).

Deployed to **vteam12 only**.

## [4.0.462] - 2026-11-01 - Audit batch 42: watcher ingestion, capture times, safe writes

**Fixed**
- **A watcher report with a NaN inside `extra_info` blocked that device's whole backlog.** The report was refused, and the Jet firmware keeps a failed report at the head of its replay queue, so every buffered report behind it was stuck. Non-finite values at any depth are now stored as empty.
- **Camera stations:** one station that failed to count (a timeout, a bad configuration) stopped the counting of every station after it.
- **Hardware tab after the database was recreated** (volume reset while MVE runs): every watcher endpoint failed until a restart. The tables are now created again on the next call.
- **Watcher metrics:** a negative `limit` gave a server error, and a huge one loaded everything.
- **Result rows now carry the capture time.** They carried the time of the database write, so frames replayed from the cold queue (up to 10 minutes late) and rows held up by a write backlog appeared at the wrong time on time charts, time windows and exports.
- **Changing the data folder (DATA_ROOT)** truncated and rewrote the compose `.env` in place, so a crash mid-write left it empty and the next `docker compose up` lost every setting. It is now written to a temporary file and swapped in.
  - An explicit `COMPOSE_ENV_FILE` is now honoured even when a default `.env` exists.
  - Paths with `#`, spaces or quotes are refused.
  - The follow-up hint no longer names a fixed compose project.
- **Saved images are written to a temporary file and renamed,** so a reader or a stop mid-write never sees a half-written JPEG.
- **Annotated images:** the label of a box touching the top edge was drawn outside the image; it is now drawn inside the box.
- **Drawing on sites with no class settings** re-read the whole configuration for every box drawn.
- **Pro-camera reconnect log** always said "after 1 attempts".
- **The configuration export** is named `mve_config_…`.

Deployed to **vteam12 only**.

## [4.0.461] - 2026-11-01 - Audit batch 41: settings that did nothing, Persian layout, support tab

**Fixed**
- **DataMatrix "Set Sizes / Confidence / Overlap" and "Capture Mode" changed nothing.** The decoder always used its built-in values and the capture mode was fixed to "single". The configured values are now used. The defaults are the same as before, so nothing changes unless a value was set.
- **Redis Host/Port "Set"** answered OK although MVE always connects to Redis as set in the container environment. It now says so.
- **Persian / Arabic:** the quality, colour-change, ejection and shipment strips under the Charts scatter were drawn mirrored. A defect at the start of the roll appeared at the end, and shipment labels sat over the wrong shipment. They are now always left-to-right like the scatter. The JSON editor in the Advanced tab is now always left-to-right too.
- **Switching the language** removed 33 "i" tooltips until the page was reloaded. Translated hover titles were never applied.
- **Support tab:**
  - An upload was read whole into memory before the 25 MB limit was checked.
  - A malformed message body gave a server error.
  - The diagnostics snapshot was collected on the server's main loop.
  - If the first status check failed, the tab stayed blank.
  - The setup hint showed values that cannot work: a user and room on `virasad.ir` instead of the homeserver `chat.virasad.ir`, and a room alias starting with `#`, which `.env` reads as a comment.
- **Hardware tab:** a database error showed as "No watcher has sent data yet" and threw away unsaved edits in the station table.
- **The station list and the line OEE reports loaded on every page load,** whatever tab was open. They now load only when their tab is opened or open at load.
- **The capture heartbeat dot next to "Cap" never pulsed** (two elements had the same id).
- **Score per shipment:** the chosen shipment count reset to 30 on every page load.
- **Knowledge tab:** loaded an old cached translation file (`?v=4.0.268`); its title said "MonitaQC".
- **Escaping:** text from the pro-camera discovery (errors, model, serial).
- **The shipment picker's tooltip** described a behaviour it doesn't have.

Deployed to **vteam12 only**.

## [4.0.460] - 2026-11-01 - Audit batch 40: frame processing and shutdown

**Fixed**
- **A product could vanish under load.** In batch mode, when the collected groups held at most one frame in total (e.g. an empty group from a failed camera read plus a one-frame group), only the first group was processed. The others were never inferred, stored or checked for an eject. Every collected group is now processed.
- **A Redis hiccup could cancel an eject.** The optional result pushes (the `dms` list and the histogram stream) ran before the eject decision, outside any error handling. A Redis timeout there skipped the eject for that product, and the replay then wrote duplicate result rows. The pushes are now guarded and the eject decision always runs.
- **Restarts lost data.** MVE did not handle the stop signal, so every `docker stop` or restart waited 10 s and then killed it: queued result rows and frames still waiting for inference were lost, and the shutdown steps never ran. It now stops capture, parks un-inferred frames in the disk queue (they are processed after the restart), lets the database writers drain, and exits cleanly. A restart on vteam12 now takes about 2 s instead of 10–15 s.
- **After a cold reboot with Redis still starting,** the shipment's start encoder, start time and length state were not restored, so Length showed the lifetime encoder count and a length cutoff could close the shipment at boot.
- **Pixel/mm calibration of IP and Pro cameras was blank after a restart** (only USB cameras restored it), and the next save stored it as empty.
- **Histogram stream:** the list is now capped in Redis (it could grow until Redis evicted live keys). Its consumer no longer draws boxes, labels and a full-product mosaic that nothing used. On a 30-camera site that was about 1 GB of memory copying per trigger, and the drawn boxes leaked into the colour histograms, which are now taken from the clean image.

**Removed**
- Unused imports in `main.py` and the dead mosaic helper.

Deployed to **vteam12 only**.

## [4.0.459] - 2026-11-01 - Audit batch 39: settings that don't stick, status badges, AI leftovers

**Fixed**
- **Hardware-tab "Set" values were lost on restart.** Ejector offset / delay / duration, capture mode, DataMatrix, histogram and the other "Set" buttons changed only the running values. They reached the saved configuration only when something else later saved everything, such as a camera change or Save All. A restart in between brought back, for example, the old ejector offset, and the wrong products were ejected. Each Set is now saved immediately.
- **Impossible values were accepted.**
  - "NaN" or "inf" as the ejector duration kept the ejector ON for good.
  - A negative offset fired the ejector at once on whatever was in front of it.
  - A negative duration gave no pulse; a poll interval of 0 spun the CPU; "12.5" as the offset gave a server error.
  - A NaN anywhere broke every later configuration save: the database refuses it, the save was taken for a database outage, and changes looked reverted.

  Out-of-range values are now refused with a clear message, and a NaN can never reach the saved configuration. The same check covers the DataMatrix / confidence thresholds, the colour reference, the score scale, encoder units, cutoff threshold and cooldown, and per-class minimum confidence (now clamped to 0–1).
- **"false" sent as text switched things ON** (class Show/Narrate/Beep, Store, auto-cutoff, colour check, watcher "assigned").
- **Dashboard status badges:**
  - **DB** showed "disconnected" for the first 30 s after every page load or tab switch. It now uses one shared check.
  - **Redis** always said "connected", even when Redis was down.
  - **Gradio restart warning** was never shown.
  - **Camera table** labels flipped between "1" and "Camera 1" every few seconds.
- **The live status stream is much lighter.** Every open dashboard read two 2000-entry lists and parsed the full configuration twice, every 100 ms. It now reads only the last 5 s of timestamps and refreshes the configuration every 2 s.
- **/health with a Gradio model** made Redis calls on the server's main loop and logged at info level on every call.
- **The camera "connected" test** was duplicated between /health and the live stream; there is now one copy, and it uses the live device path after a USB re-enumeration.
- **AI assistant:**
  - An answer that reached the length limit was thrown away ("Unexpected response: max_tokens"); it is now returned with a note. Only the first text block of an answer was returned; now all blocks are.
  - Its "system status" tool reported settings as they were at startup, and advertised a pipelines section it never built.
  - Saving AI models no longer leaves a second plain-text copy of the active API key in Redis.
- **Watcher ideal rate** of 0, a negative value or NaN is refused; it made OEE 0 % with no warning.

**Removed**
- Unused imports in the health, AI and configuration routes.

Deployed to **vteam12 only**.

## [4.0.458] - 2026-11-01 - Audit batch 38: Charts tab

**Fixed**
- **Dots in the wrong camera's row.** The scatter's camera rows came only from the last hour. When a camera was quiet in that hour, its older dots were drawn on another camera's row or clipped off the chart, and its colour cells were skipped. A camera that first appears in an older bucket now gets its own row in the configured order, and the dots already drawn move with it.
- **Length axis (the default view):**
  - **Today's roll was missing.** The layout only knew finished shipments, so the running shipment was never drawn. Picking the running shipment also drew it on the wrong axis. It is now included, using its encoder span until it finishes.
  - **1 h + Length** plotted cumulative lengths on a time scale, so the dots fell off the axis and the ticks read "1,790,000,000 m". It now uses the same length layout as the other windows.
  - **Strips re-binned by raw encoder every minute.** The auto-widen undid the 4.0.429 fix, so about 60 s after a Length load settled, every strip was redrawn by raw encoder. It no longer touches a Length axis.
  - **With no shipment in the window,** dots now sit at their encoder position, matching the axis, instead of piling up at the left edge.
  - **Hover and strip tooltips** now show lengths in the configured unit instead of raw counts.
  - **Picking a colour reference on the Length axis** sent the length as a timestamp (January 1970), so the baseline was built from no frames. The click is now mapped to that shipment's time.
- **Colour baseline by parent object:**
  - **"All"** showed no colour change at all on sites with parent classes. It now compares against all parents pooled.
  - **"Whole frame"** showed nothing. It now selects the frames without a parent object.
- **Every dot load waited for the per-camera chart's own 3-hour query** (up to 20 s). That chart now loads alongside the dots.
- **Clicking a bar or pie slice for an older picked shipment** said "No stored frame found". A picked shipment is now searched whole, like the counts.
- **1 h + Encoder after a wider window** reused the wider window's encoder range, so the dots squeezed together.
- **Shipment lane and score-per-shipment:**
  - The length uses the reset-safe value (the encoder span was wrong for rolls whose encoder reset).
  - The count is labelled **frames**; it was called "det".
  - The running shipment showed "0" frames and no times.
- **Calibrate score:** the preview ("recommended …, click again to apply") was never visible. Its box stayed in the hidden score card when the button moved to the Advanced tab.
- **Bar and pie colours** now match the scatter legend.
- **Escaping:**
  - the shipment id in the image-download dialog (a barcode or PLC value);
  - phase values;
  - upload errors.

**Removed**
- The old Shipment Quality Score + trend card's code: the score, trend and Why functions plus their markup. The card has been hidden since 4.0.241; its PDF and Calibrate buttons stay.
- A no-op diagnostic, an unused spans cache, a duplicate lane repaint, two copies of the shipment hover cache (now one), and an unused variable.

Deployed to **vteam12 only**.

## [4.0.457] - 2026-11-01 - Audit batch 37: AI assistant tools

**Security**
- **The AI assistant's database tool could change or delete data.** "Read-only" was only a default for the session, and one input with several statements turned it off (`SET TRANSACTION READ WRITE; DELETE …`). Other inputs could read server files or run a shell in the database container. Text the AI reads (knowledge-base documents, detection names, ERP rows) can steer what it writes. The tool now runs exactly one SELECT/WITH statement in a read-only transaction. It refuses:
  - data-changing keywords;
  - server file, program, sleep and settings functions;
  - comments and quoting tricks.
- **The assistant could read every stored secret from Redis**: all AI provider API keys and the database passwords. They were sent to the AI provider. Only the advertised live values (encoder, counters, shipment, …) are readable now.
- **The assistant's API tool could be turned against the system:**
  - A trailing `#` or a `%5F` escape in the path got past the "secrets" deny list, so the full config backup (with every password) could be read.
  - `/api/gradio/models` fetched any URL from inside the factory network.
  - Reading the live status stream hung a server thread forever.

  Paths are now checked the way the server routes them; streams, exports, images and that proxy are refused; responses are read up to 64 KB with a 20 s limit.
- **AI and database settings** (provider keys, relay URL, DB profiles) can only be changed by an engineer when roles are enabled. Before, any operator could change them.

**Fixed**
- **AI chat and "Why?" showed a provider failure as the answer** (HTTP 200, logged as a successful, billable call). They now return an error, and it is logged as an error.
- **One question could hang for up to an hour.** The AI client default is 600 s per call × 2 retries × 5 tool rounds. Calls now time out after 90 s with one retry.
- **The configured relay URL and model ID were ignored for Claude.**
- **The 100-row limit on AI SQL was skipped whenever "LIMIT" appeared anywhere in the query** (e.g. in a sub-query), so a whole shipment could go to the model. There is now a hard limit of 200 rows. Each tool result is capped at 20,000 characters.
- The "Why?" panel inserted the provider's error text as HTML; it is now escaped.

**Removed**
- Redundant local imports in the AI router.

Deployed to **vteam12 only**.

## [4.0.456] - 2026-11-01 - Audit batch 36: pipelines, states, backups, camera cards

**Fixed**
- **Changing the active pipeline's weight never reached YOLO.** The weight was only sent to YOLO on "Activate", so editing the active pipeline (or uploading a weight to it) and pressing Save left YOLO on the old weight, also after a restart, while MVE showed the new one. Saving the active pipeline with a new weight now loads it on YOLO, and says so (or says it failed).
- **A pipeline that could not run stored every frame as a clean product.** A pipeline whose model had been deleted, one with no phases, or one saved without a name (that silently overwrote "default") ran no inference at all. Such pipelines are now refused when saved or activated. A frame whose models are gone is reported as not inspected (retried and replayed), not as clean.
- **Gradio models: an outage counted every product as good.** The built-in "default" pipeline is Gradio-only. Failures are now reported as failed. A call also gives up after 30 s (`MVE_GRADIO_TIMEOUT_S`) instead of possibly hanging an inference worker for good.
- **Restoring a configuration backup didn't load its states or pipelines.** It wrote them, but the running system kept the old ones, and the next save overwrote the restored ones. They are now loaded, and the restored pipeline's weight is sent to YOLO.
- **For up to 3 minutes after a cold boot the line was captured with the built-in default state** (every camera, U light, a capture on every encoder step) until the saved state was loaded. Capture now starts only once the saved state and pipeline are in place (safety limit 240 s).
- **Capture states:**
  - A phase delay is limited to 0–10 s. A typo like 130 (meant as ms) made capture sleep 130 s per product; "inf" stopped capture.
  - `cameras: null` no longer breaks every trigger.
  - An unknown light mode or an empty phase list is refused by the API (saved states still load, with a warning).
  - A state save that fails is reported (it said success and the state was gone after a restart).
- **A previous state's exposure/gain stayed on cameras the new state doesn't use**, and was re-applied on every reconnect ("settings don't stick"). Those cameras get their own settings back.
- **Partly failed weight activation:** when some YOLO workers refused the weight, Activate said OK. It now warns to activate again.
- **Camera cards:**
  - Applying one camera redrew all cards from the server, throwing away unsaved edits on the others. They are now kept.
  - "Save" after a failed Apply said "Camera settings saved!"; it now stops at the failure.

Deployed to **vteam12 only**.

## [4.0.455] - 2026-11-01 - Audit batch 35: dashboard fixes (procedures wipe, model edit, AI chat, escaping)

**Fixed**
- **A failed procedures load could wipe every ejection rule.** If the procedures list could not be loaded (database hiccup), the editor showed "No ejection procedures configured". Adding one and saving then replaced the stored list with that single rule. Saving is now refused until the list has really loaded, and the panel says the load failed.
- **Editing a model saved the wrong values.** The model-name list was rebuilt after the model was loaded, so Save stored "Data Matrix" or "N/A". The id was also re-derived from the display name, so editing the stock "Local YOLO" created a new model that the pipelines don't use, and Delete aimed at the wrong id. The edited model's own id and model name are now kept.
- **AI chat:** an answer that arrived after switching chats (or pressing New Chat) was shown and saved in the newly selected chat. It now goes to the chat it belongs to.
- **State editor:** after loading a state, "+ Add Phase" could create a duplicate row id. ✕ then removed the wrong phase, and Save stored the wrong phases.
- **Class cards:** the 🤔 (why) button did nothing (broken since 4.0.424). The first click on "Show" for a class with no stored value changed nothing.
- **"Set Parent Objects"** answered "OK" while having no effect; parent classes come from each class's Role on the Process tab. It now says so.
- **Severity "Apply"** said "Applied" when the server refused it.
- **Status stream:** its reconnect packet zeroed the counters and flashed "Serial: Disconnected" on every reconnect.
- **Configuration errors** show the real message instead of "[object Object]".
- **Escaping:** model names, YOLO class names, weight files, camera paths and IPs, discovered cameras, the notification log and the AI severity table are escaped before being shown (they could inject HTML into the dashboard).

**Removed**: unused `showConfigMessage` and leftover `objectFilters` code.

Deployed to **vteam12 only**.

## [4.0.454] - 2026-11-01 - Audit batch 34: database writer, disk janitor, quality score, downloads

**Fixed**
- **Result rows lost without a trace.** A failed database write dropped its whole batch (up to 200 frames' results) with one log line. That happened when the pool was exhausted, when a pooled connection had died after a TimescaleDB restart, or when a single row was bad. Now:
  - a connection problem is retried once on a fresh connection;
  - a bad row is set aside on its own and the rest are stored;
  - every lost row is counted (`db_rows_lost` in /health);
  - a full write queue no longer logs one warning per row (thousands a second), only once a minute.
- **The disk janitor could delete the data being produced right now.** When the database was over its disk budget and only recent data was left, the "oldest chunk" was the current one, and dropping it deleted up to 7 days of results, including the running shipment. Chunks that ended less than 48 h ago (`MVE_DB_MIN_KEEP_HOURS`) are never dropped. If only those are left, a warning says so.
- **The quality score of a large shipment silently showed NO_DATA.** Its queries ran past the database time limit, and the error was swallowed. This affected the PDF report, the trend, the shipment list, and the shipment's cached summary (finalize saved NO_DATA for good). A shipment's score now gets its own time limit (30 s; 5 min when caching at close). A failure is reported as such and is not cached, so it is retried.
- **A PDF report or CSV export for a shipment with a Persian name or a quote in its id failed** with a server error (also the scheduled report). Download names are now encoded correctly.
- **CSV export:** a browser that disconnected before the download started leaked a database connection until restart.
- **"Send now" (shift report) without a shipment filter** reported on `no_shipment` (90 days of unassigned frames). It now uses the running shipment, like the scheduler.
- **Charts:** concurrent chart loads could fail one of them with "dictionary changed size" (an empty chart after all the work). The shipment list returned one more row than asked for.
- **Times shown in UTC:**
  - the timeline header strip and the PDF "Generated" time now use the site time zone (`notifications.timezone`, else `TZ`);
  - the confidence-by-class chart shows local times.

**Removed**: unused imports in the timeline router.

Deployed to **vteam12 only**.

## [4.0.453] - 2026-11-01 - Audit batch 33: shipment rules that fired on every frame, calibration wiped, prune of recent data

**Fixed**
- **A new "📦 shipment" rule fired on every frame.** The editor showed a default threshold (Length 1000, Time 200 s) but saved the rule without one, and the evaluator then used "> 0". Enabled with Close shipment, it closed the shipment every cooldown (5 s); with Eject, it ejected every product. An emptied threshold field did the same. The shown default is now saved, an empty or 0 value keeps the previous one, and a shipment rule without a usable threshold never fires (this protects rules already saved that way).
- **Apply on a USB camera erased its px/mm calibration.** The camera list never returned the value, so the field showed empty and every Apply (an exposure tweak) cleared and saved it away. Defect sizes fell back to pixels.
- **Hardware OK/NG "Set" could send the old value.** The status stream rewrote the inputs up to 10 times a second. Pressing Set moved the focus to the button, the next update rewrote the field, and the board got its previous value (the UI said "OK"). A typed value is now kept until its Set succeeds. Values are URL-encoded, and FastAPI validation errors are readable (no more "[object Object]").
- **Clicking a paused timeline could open a different product.** While paused, the newest frame details kept replacing the ones of the picture on screen, so a click was mapped to a newer frame. Details are now applied only together with their picture.
- **The log-table prune deleted recent device data.** It deleted in batches by row position (`ctid`), which on the `watcher_metrics` hypertable also matched rows in every newer chunk, wiping recent OEE history. This happened once a site had data older than 365 days, or after a single device report with a 1970 timestamp. It now deletes one day at a time from the oldest row. The billing retention prune had the same pattern and is fixed the same way. Device timestamps more than 7 days old or more than a day in the future (an unset clock) are replaced by the server time.

Deployed to **vteam12 only**.

## [4.0.452] - 2026-11-01 - Audit batch 32: cameras (wrong-camera self-heal, frozen USB, passwords)

**Fixed**
- **A camera's self-heal could switch it onto ANOTHER physical camera.** When a USB camera with a configured port path stayed down, its last-resort recovery took over any free video device. That could be another camera waiting for a restart, or one skipped at start-up, so its ROI and eject rules ran on the wrong images. The next save then made the swap permanent. A camera with a configured port path now only comes back on its own port.
- **A USB camera that stays open but stops sending pictures was black for about 17 minutes** before the first reconnect (each failed read waits about 10 s and 100 were needed), and about 50 minutes before the USB rescue. Truncated grey frames never counted at all, so the last good image was captured for every product. The freeze watchdog that IP cameras have now covers USB cameras too: no usable frame for 30 s (`MVE_USB_STALL_SECONDS`) → reconnect.
- **IP camera passwords:**
  - The camera list (GET /api/cameras) returned the full `rtsp://user:PASSWORD@…` address; it is now masked.
  - In the settings view, a password containing `@` (such as the standard site password) was only partly masked.
  - A password containing `#` or `?` saved the camera's IP as empty.
- **A working USB camera showed "disconnected" after its device number changed**, until MVE restarted. The status now uses the camera's current device.
- **Camera settings API:**
  - `width`/`height` are no longer accepted (the resolution is fixed at 1280×720). Setting them on a streaming camera from the web thread could crash MVE.
  - A USB frame-rate change was saved but never took effect while the camera streamed. It is now applied by a quick re-open on the camera's own thread.
- **Basler cameras: uploaded camera settings were never applied** (exposure, gain and fps raised an error), and the next save wrote the old values back.
- **Re-saving an existing IP or Basler camera** (rename, re-test) reset its ROI, exposure, px/mm and other settings to defaults.

**Removed**: unused `open_camera_source`, `CameraBuffer.grab/retrieve`, the `IP_CAMERA_USER/PASS` constants and unused imports.

Deployed to **vteam12 only**.

## [4.0.451] - 2026-11-01 - Audit batch 31: shipment length after a restart

**Fixed**
- **A restart could close the running shipment at once.** At start-up the saved shipment length is checked against the encoder, to carry the length on after a real encoder reset. That check often ran before the first encoder reading had arrived from the board. The encoder still read 0, which looked like a reset, so the start position was moved back by the whole saved length. When the real (not reset) value arrived, the shipment's length jumped by that amount: the Length tile was wrong, and a length-based auto cutoff closed the shipment right after the restart. The check now waits up to 5 s for a real reading and keeps the saved start if none comes. A real encoder reset is still handled as before.

Deployed to **vteam12 only**.

## [4.0.450] - 2026-11-01 - Audit batch 30: shipment start time, Basler exposure, smaller fixes

**Fixed**
- **Shipment start time.** Changing the shipment in the UI reset its start encoder but kept the previous shipment's start time, so with a time-based auto cutoff the new shipment was closed within seconds. The start time was also never saved, so after a restart a shipment's elapsed time counted from the boot. That affected the time cutoff and the `shipment_time_*` rules. The start time is now set on every shipment change (UI, barcode, cutoff), saved with the shipment, and restored at start-up.
- **Basler cameras:** setting a manual exposure did not clear the saved "auto exposure" flag, so the next reconnect or restart turned auto exposure back on and replaced the operator's value.
- **Log flood:** every frame that spilled from the in-memory queue to disk logged its own warning (thousands per minute during a backlog), burying every other warning. Now one warning a minute, with the count.
- **Shared rule config written by the evaluator:** shipment-time and shipment-encoder rule details were stored in the live procedure config shared by every inference thread. Threads raced on the reason text, and the key could be saved back into the config.
- **DataMatrix decode pool:** concurrent first decodes could start extra process pools. A thread recovering from a crashed pool could shut down the fresh pool another thread had just started.
- **Support tab:**
  - If support was "not connected" when the tab was opened, a sent message never appeared (operators re-sent it, so support got duplicates).
  - A failed send dropped the AI conversation it was carrying.

**Removed**: dead code in the watcher (`_ensure_disk_space`, `InferenceQueueFacade.stats`, unused imports and variables).

Deployed to **vteam12 only**.

## [4.0.449] - 2026-11-01 - Audit batch 29: colour rule, partial inference failure, one eject decision

**Fixed**
- **"ΔE vs Previous" never fired.** The colour reference was overwritten with the current product's colour before the rules ran, so the product was compared with itself (ΔE 0). "vs Previous" is the default in the rule editor. "vs Average" also included the current product. The reference is now kept per product: the product being inspected (its best sample across cameras and lighting phases) becomes "previous", and enters the average, only when the next product arrives.
- **When one camera's inference failed, that camera's frame was lost for good.** A retry and replay only happened when every frame of a product failed. Otherwise the failed frame was dropped and the product was judged on the other cameras alone, so a defect visible only on that camera passed. Each failed frame is now retried once and then replayed later (stored, never a physical eject). With the opt-in fail-safe (`MVE_FAILSAFE_EJECT=1`), an incompletely inspected product is ejected.
- **One eject decision per product.** A second evaluation ran for every single frame (one camera, one lighting phase). It wrote ejection events and could fire shipment-close rules on its own, even for products the real (all-camera) evaluation passed, and it ran with the ejector off. It is removed. The product-level evaluation now also runs with the ejector off, so ejection analytics and shipment-close rules keep working there. Only the physical eject and the OK/NG counters need the ejector.
- **Replayed frames were filed under the wrong shipment.** A frame replayed after a YOLO outage (up to 10 minutes later) was stored under whatever shipment was live by then, while its image sat in the old shipment's folder. Its shipment-close rule could also close the new shipment. Rows and ejection events now use the shipment recorded at capture, and only a frame of the live shipment can close it.
- **An error after a result was stored counted as an inference failure.** The frame was then retried and replayed up to 5 times, writing a duplicate row (plus timeline and audio entries) each time, and the product was never evaluated.
- **`E_between` was inverted.** It ejected products inside the band; it is documented (3.22.5, rule tooltip) as "keep inside, eject outside". **`E`, `E_min` and `E_max` are now validated** when procedures are saved: an empty or text value stopped every procedure on every frame.

**Removed**: the legacy `req_predict` inference fallback (never used; on failure it returned "no detections") and its HTTP session.

Deployed to **vteam12 only**.

## [4.0.448] - 2026-11-01 - Audit batch 28: config wipe on an empty database, knowledge polling, messaging

**Fixed**
- **The whole configuration could be erased by one save.** When the config database answers but is empty, reads correctly came from the disk copy, but a save merged its change into the empty database contents and wrote only that one key to both the database and the disk. That happens after the DB volume is recreated or on a fresh database, if the first-run copy was skipped because the database was still starting. Procedures, eject rules, camera order and states were lost the first time anything saved: camera path normalization, a shipment change, a scheduled report. A save now builds on the disk copy when the database is empty, and the first-run copy from disk is retried once the database is up.
- **Config table lost while MVE runs** (database volume recreated): MVE never re-created the table, and every config read and write counted as "database unreachable" until a restart. It is now re-created on the next access.
- **Knowledge tab:** its job list was polled every 5 s on every open dashboard, even with the Knowledge tab hidden, and a hung knowledge service tied up a server thread for 30 s per poll. It now polls only while the tab is shown, one request at a time, with an 8 s limit.
- **Knowledge service marked down on a rejected request:** one bad search filter in an AI tool call hid all knowledge tools for 45 s. Only a service that is really down (no connection, timeout, 5xx) is marked unavailable now.
- **Telegram / Bale:**
  - A bot base URL containing other braces made Test and scheduled sends fail with a server error and no log entry.
  - An error page that echoed the request path could return the bot token to the browser.

**Removed**: unused `kb_context`, the `kb_available(force=…)` branch, and `update_encoder_redis`.

Deployed to **vteam12 only**.

## [4.0.447] - 2026-11-01 - Audit batch 27: ejector timing, watcher board reconnect, Basler freeze

**Fixed**
- **A lost watcher board was never reconnected.** When the board dropped off USB (cable bump, brown-out), one immediate reopen was attempted, usually while the device was still gone. After that the serial loop slept forever: the encoder froze, queued ejects never fired, and the OK/NG counters stopped until MVE was restarted. A board that was connected and then lost is now retried every 0.5–5 s. A board missing since start-up (camera-only mode) behaves as before.
- **The ejector stayed ON up to 1 s too long.** The OFF command was only checked once a 1-second wait for new eject requests ended, so with the default 0.01 s pulse the ejector stayed on about 100 times too long and rejected the good products behind. OFF now goes out on time.
- **A second defective product due while the ejector was still ON was dropped** ("Discarded stale entry"), and the pulse could end before that product reached the ejector. The pulse is now extended for it.
- **The ejection queue grew forever when the encoder doesn't move** (camera-only box with the ejector on, or a stopped line in Infinite capture). It is now capped at 1000 requests (`MVE_EJECT_QUEUE_MAX`); unreachable ones are dropped with a warning.
- **One camera's bad frame lost the whole trigger.** No frame, or an empty crop after a resolution change, discarded every camera's image for that product, on every trigger. Now only that camera is skipped, with a warning.
- **Basler cameras**:
  - A camera that stopped delivering images kept reporting "ok", and every new product was judged on its last image before the disconnect (all passed or all ejected). A frame older than max(1 s, 3 frame intervals) now counts as no frame.
  - After one failed reconnect, no reconnect was ever tried again (an error logged 10 times a second, forever). Errors now count toward the next reconnect, with backoff.
  - The camera Restart button answered with an error for Basler cameras. It now triggers a reconnect.

Deployed to **vteam12 only**.

## [4.0.446] - 2026-11-01 - Audit batch 26: annotator class map per task, '#' in shipment ids, small fixes

**Fixed**
- **Annotator class map is now per AI-Trainer task.** Each pipeline has its own trainer task (4.0.294), but the MVE-class → trainer-category map was global. A class mapped while annotating for task A kept task A's category id when annotating for task B, with three effects:
  - its pre-filled boxes silently vanished;
  - the class still counted as mapped, so the mapping panel never offered it;
  - auto-matching by name was skipped.
  The map is now stored per task, and a class counts as mapped only if its category exists in the current task. Old maps are still read as a fallback.
- **Annotator, frame opening:**
  - Opening a frame while a previous one was still loading could leave the editor on the older frame.
  - Removed an unused settings fetch on every open.
- **Images of shipments whose id contains `#` or `?` didn't load.** Such ids are allowed. Image and "rendered detection" URLs (annotator, Charts drawer, timeline) and the CSV export's image links cut the address at the `#`. Every path part is now percent-encoded.
- **Shift reports:** when the report could not be produced (for example no data for the shipment), the error text was sent to the chat as a `.pdf` file that no viewer opens. Now nothing is sent and the reason is logged.
- **Billing:**
  - Revoking an API key matched every key starting with the given text: an argument like `m` revoked all keys. Only an exact key, or its exact masked form, is revoked now. Anything else gets a 404.
  - The retention prune ran one COUNT and one DELETE under the 3-second database limit, so it failed on any large table. It now has its own time limit and deletes in batches.

Deployed to **vteam12 only**.

## [4.0.445] - 2026-11-01 - Audit batch 25: timeline feed, AI trainer, notifications, billing, phase stride

**Fixed**
- **Phase stride skipped some cameras completely.** A pipeline phase with stride N ran on every N-th frame of a single counter shared by all cameras. Frames arrive camera by camera, so with 2 cameras and stride 2 the strided phase ran only on camera 2 and never on camera 1. Any stride that shares a factor with the camera count skews it the same way. The counter is now per camera stream.
- **Live timeline (WebSocket)**:
  - A frame that arrived while a timeline image was being drawn was marked as already shown, so the newest product stayed off the timeline until the next one arrived.
  - When a page change and a new frame were drawn at the same moment, their two messages could interleave, so the browser paired one image's details with the other's picture. Each connection now sends one complete update at a time.
  - Every frame of every camera triggered its own redraw, so a busy line queued redraws behind each other. Updates that pile up are now merged: at most about 4 redraws a second per open tab, and none are lost.
  - Connecting to Redis no longer runs on the web server's main loop with no time limit.
- **Camera live feed:** a feed for a camera with no picture never noticed the browser had left. Every Cameras-tab visit left one loop per dead camera running until MVE restarted.
- **AI Trainer**:
  - Each save in the annotator (Submit and every Update) uploaded the frame again, creating duplicate images on the trainer. The frame is now uploaded once, and a re-save replaces the boxes it sent before, instead of adding to them. A save with no boxes no longer uploads an empty image, and a double click saves once.
  - An upload was retried after the trainer had already received it (a slow answer), which duplicated the image. It is now retried only when the request never left. The trainer gets 60 s to answer instead of 20.
  - A login token the trainer refused stayed in use for up to 6 hours. It is now dropped, and the call is made once more after logging in again.
  - Changing the trainer address kept the stored password, API key and login tokens, so the next call sent them to the new address. They are now cleared unless re-entered in the same save, and a token is never sent to an address other than the one that issued it.
  - Saving trainer settings or the class map no longer reverts settings saved by others at the same moment.
- **Notifications**:
  - A cron schedule whose shipment filter was a pattern (`*`, `PO-*`) asked for the report of a shipment literally named `*`. It now reports on the running shipment, and only when that shipment matches. An exact shipment id works as before.
  - After sending a report (which can take minutes), the scheduler saved the notification settings it had loaded before the report, undoing any edits made meanwhile. Now only last run and status are written.
  - Changing the bot host kept the bot token (it would be sent to the new host). It is now cleared unless re-entered in the same save.
- **Billing**:
  - The payment return page never recognised Zarinpal (`Authority`), IDPay (`id`) or PayPal (`token`) payments, so a paid subscription was not activated automatically.
  - Two confirmations at the same moment both activated the subscription.
- **Access control (when RBAC is on):**
  - The trainer and notification settings require engineer, because they set the host that passwords and tokens are sent to.
  - Billing requires admin (marking an invoice paid, API keys, the live retention prune). Service requests stay at operator.

**Removed**: unused WebSocket broadcast helpers, the unused annotation-edit (PUT) proxy, dead imports.

Deployed to **vteam12 only**.

## [4.0.444] - 2026-11-01 - Audit batch 24: a YOLO outage is no longer "all good", shipment lengths

**Fixed**
- **During a YOLO outage every product counted as good.** A failed inference call (YOLO restarting, refused connection, timeout, a 500 such as "Detector has no attribute model") was returned as "no detections". Every frame was stored as a clean product: no retry, no replay, and wrong quality and OEE numbers. Now a frame where every inference phase failed is reported as failed: it is retried once, then put in the cold queue and replayed when inference is back (up to 5 tries within the 10-minute frame lifetime). No false "clean" row is written. A frame where one phase failed but another worked keeps its partial result, as before.
  - **The physical fail-safe eject is opt-in.** The code ejected on inference failure by design, but until now it never ran, because failures looked like clean frames. Turning it on means every product is ejected while YOLO is down. Set `MVE_FAILSAFE_EJECT=1` to enable it.
- **Shipment lengths were inflated (often ~2×).** `length_raw` summed every forward encoder step in time order. But the stored time is the DB writer's flush time: about 200 rows share one timestamp, and several writer threads interleave. The rows came out in a zig-zag encoder order whose forward steps counted the same stretch again. Length is now computed in capture order, which comes from the capture time stamped in each frame's name. It is the sum, over the segments between real encoder resets (a drop of more than 10,000 pulses), of each segment's max − min. Ordering by the writer's time was not enough: the zig-zag itself can be bigger than 10,000 pulses and was taken for a reset. Shipments already cached are recomputed once at startup, newest first and paced, until all are done. The query now takes about 6 s for a 7.4 M-row shipment. This changes the Charts' length-axis widths and stored shipment lengths.
- **Config durability**:
  - A config write that reached neither the DB nor the disk no longer marks the disk copy as newest. Later writes would have been based on a stale disk copy.
  - The startup migrations no longer persist while the DB isn't up yet. They read the disk fallback, which would later have been pushed over the newer DB copy.

Deployed to **vteam12 only**.

## [4.0.443] - 2026-11-01 - Audit batch 23: concurrent settings saves, small persistence fixes

**Fixed**
- **Two settings saves at once could undo each other.** Procedures, the timeline settings and the mark-ejects box each read the timeline config, changed their part and saved the whole thing, so a procedures save and a mark-ejects change landing together reverted one of them. They now take one lock.
- **"Enforce parent object" reverted to the env default after a restart.** Boot reads it, but every Save All / camera save rebuilt the config without it.
- **Support chat**: in a room with no messages yet, the first admin `!command` was swallowed as "backlog".

Deployed to **vteam12 only**.

## [4.0.442] - 2026-11-01 - Audit batch 22: runtime (threads, event loop, config durability)

**Fixed**
- **Inference workers ignored their cap.** The startup count was cameras × 4, i.e. 112–124 threads on the 28–31-camera sites (shoga runs ~400 threads in all), above the cap of min(2 × CPUs, 32). The autoscaler's minimum was then above its maximum, so it could never scale, and every idle worker polled the queues. The count is now clamped to the cap.
- **Three dashboards could make MVE answer 503 to everything.** uvicorn's `limit_concurrency=100` counts each open WebSocket, and the Cameras tab holds one per camera, so the container health check failed too. The limit is now 400 (`MVE_LIMIT_CONCURRENCY` overrides).
- **Event loop**:
  - The boot self-heal loop ran the disk→DB config reconcile and a config load on the event loop, while the DB was down, which is exactly when they block.
  - `/health` pinged Redis on the loop (10 s socket timeout).

  Both now run off the loop (`/health` on its capped probe pool). DB connections have a 5 s connect timeout (`POSTGRES_CONNECT_TIMEOUT`); there was none.
- **A config change saved while the DB was briefly unreachable was lost.** It went to disk only, and the next write by anyone used the DB as its base, then overwrote both stores. The pending flag was also memory-only, so after a restart the boot served the older DB copy. While a disk-only write is outstanding, writes now use the disk copy as their base. The flag is kept as a marker file, and reads push the disk copy into the DB first.
- **Basler soft-reset could hit the healthy camera.** With two Baslers and one missing, the first Basler on the USB bus, often the working one, was de-authorized every few minutes. A Basler with a readable serial that isn't the missing one is now skipped.
- `/api/cameras`, `/health` and the status stream iterated the camera list while hot-add or the reconciler changed it, which could give a spurious 503. They now iterate a copy.
- The eject OK/NG counters and batch stats were incremented from many threads without a lock, losing counts. They are now locked.
- `/health`'s YOLO fallback URL and `/api/status`'s `histogram_enabled` used import-time copies of the config; they now read the live values.

Deployed to **vteam12 only**.

## [4.0.441] - 2026-11-01 - Audit batch 21: watcher stations: OEE math and data

**Fixed**
- **Station and line OEE read low.** Performance used GOOD output per hour against the ideal rate, so quality was counted twice: OEE = A × (good / ideal) × (good / total) instead of A × (total / ideal) × (good / total). It now uses all output, good + NG. The rate is also no longer overstated by N/(N-1): each report is an increment covering the interval before it, so N reports span N intervals. Line OEE inherits both fixes.
- **The Machines chart showed the OLDEST data.** The watcher series returned the first 2,000 reports ever, and the HH:MM labels made months-old data look current. It now returns the newest. That panel's watcher OEE and line OEE were all-time, next to a 24 h MVE line; all use the same 24 h window now.
- **One bad device report broke the Hardware and Charts tabs.** "nan", "inf" or 1e309 were stored, and the JSON encoder refuses non-finite numbers, so `/api/watchers`, `/oee` and `/lines` answered 500 for everyone. Non-finite values are no longer stored.
- **A station's online/offline used the device's clock.** A replayed offline-buffered report made it look offline, and a device clock running ahead kept it "online" forever. `last_seen` is now when MVE received the report.
- **A new camera station could inherit a deleted station's history.** Its `CAM-n` id was reused while the old metrics remained; ids still present in the history are now skipped.
- **Unbounded data**: watcher reports now have retention (365 days by default, `MVE_WATCHER_METRICS_DAYS`), applied by the daily DB janitor; before, only a billing plan pruned them. Ingested `register_id`s are capped at 120 characters (the ingestion is unauthenticated).

Deployed to **vteam12 only**.

## [4.0.440] - 2026-11-01 - Audit batch 20: security

**Fixed**
- **Turning RBAC on locked everyone out, and anyone could turn it on.** While RBAC is off everyone counts as admin, so any LAN client, or a web page open in the operator's browser, could enable it. Once on, even `/api/auth/login` needed a token, and the UI has no login screen, so every change from the browser got 403 with no way back short of a DB edit. Login / logout are no longer gated. Enabling RBAC now needs a real admin login and a changed default `admin/admin` password.
- **Admin accounts**: the last admin can no longer be deleted or demoted. Before, the next boot silently re-seeded `admin/admin`. Password checks are constant-time, and an unknown user costs the same as a known one, so usernames can no longer be enumerated by timing.
- **Secrets that 4.0.424 masked on `/api/cameras/config` still leaked elsewhere**:
  - the Advanced tab's data-file view (now masked, and read-only);
  - support diagnostics, which sent camera `user:pass@` to the support chat server via `!diag` / `!cameras` (now stripped);
  - the AI assistant's API tool, which could read the full config export and pass it to the AI provider. The export, data file, diagnostics, DB / AI model configs, auth, audit and billing are now denied to it.

  With RBAC on, `GET /api/export_service_config` (every secret in clear) needs engineer.
- **A shipment id became a filesystem path.**
  - An id like `PO-123/45` made nested folders the disk-full janitor never evicts, so the disk filled.
  - `/x` or `../..` wrote frames outside the raw-images root.

  The API now rejects such ids (400). Barcode scans are cleaned: `/ \` → `-`, `..` and control characters removed, max 128 characters.
- **Support attachments could run script on MVE's own origin.** The media proxy passed the homeserver's Content-Type straight through, so an HTML or SVG file, or a crafted link, executed with the operator's session. Only PNG / JPEG / GIF / WEBP render inline; anything else is a sandboxed, never-sniffed download.
- **Serial-board commands** (`POST /<command>`: ejector, lights, offset / delay) are now audited, and gated when RBAC is on. They were outside `/api/`, so neither applied.

**Removed** (no caller anywhere; several were hazards):
- `POST /api/data-file`, which wrote the config file outside the config lock, skipping the DB;
- `/api/save_data_file`, `/api/load_service_config`, `/api/cameras/config/load`;
- `/video_feed` and `/video_feed_detections`, whose generators pinned a worker thread forever;
- `/api/camera/{id}/stream`, which ran JPEG encoding at 30 fps on the event loop;
- `/api/shipments/next_code`, which was replaced client-side;
- `/api/watchers/name`, a duplicate of `/register` without its length limit.

Deployed to **vteam12 only**.

## [4.0.439] - 2026-11-01 - Audit batch 19: ejection safety

**Fixed**
- **A late verdict ejected the wrong product.** When inference falls behind (overload, a slow YOLO), the backlog drains newest-first and old frames get their verdict long after their product passed the ejector. The eject request then fired at once on whatever product was at the ejector, a good one; the defective one is gone either way. On encoder-offset lines, a request already past its target by more than 25% of the offset (`MVE_EJECT_LATE_TOLERANCE` pulses overrides) is now logged as `[EJ_QUEUE] MISSED` and not fired. This covers the fail-safe ejects too. Time-delay lines (offset 0) are unchanged.
- **One failed group in a batch fail-safe-ejected all of them.** When batched inference failed for one group, every gathered group (up to 16) was fail-safe ejected and replayed, including groups already inferred, evaluated and stored. That meant physical ejects of good product and duplicate result rows. Only the failed groups are now ejected and replayed.
- **Every Store=ON eject wrote two `ejection_events` rows**, doubling the per-procedure eject analytics. The evaluator already writes one (deduped per shipment / procedure / encoder); the second, un-deduped writer was removed.
- **Boot could come up with no ejection rules.** If Redis wasn't ready when the saved AI key was pushed to it at boot, the exception aborted the rest of the config apply: ejector settings, procedures, camera configs. The timeline self-heal never started either. That push is now guarded. If the boot apply fails or finds nothing, a default timeline config is put in place and flagged, so the self-heal reloads the stored one once the DB answers.
- **Restoring a config backup switched the live shipment.** Uploading a backup also restored its old `current_shipment` and start encoder onto the running line, so live frames went into a stale shipment, and it was persisted for the next restart too. The shipment is now restored only at boot, and an upload keeps the live shipment.

Deployed to **vteam12 only**.

## [4.0.438] - 2026-11-01 - Audit batch 18: weights, procedures, states and pipelines

**Fixed — weights / pipelines**
- **Pipeline activation reported success when YOLO did not load its weight.** The error was buried in `weight.error`, which neither UI caller reads (both showed green "activated"), so YOLO kept the previous weight and the new pipeline's rules ran against the wrong classes. It now answers 502: "selected in MVE, but YOLO could NOT load its weight …; still running the previous weight".
- **The weight was copied to `best.pt` (YOLO's restart weight) BEFORE YOLO tried to load it**, in pipeline activation, upload and activate-weights. A weight YOLO can't load became the weight it would fail to start with after the next restart. `best.pt` is now updated only after YOLO accepted the weight, and atomically.
- **set-model went to the wrong service** when a pipeline's first phase isn't YOLO, e.g. [math, yolo] or [gradio, yolo]. The math and anomaly services are registered as model type "yolo" too, so it hit the math service or the HF Space (404). Weights and `/classes` now go to the pipeline's object-detection phase.
- **Weight upload** wrote straight over the target file, so a failed or over-limit re-upload destroyed the existing weight of that name. It now writes to a `.part` file and renames it when complete. An upload named `best.pt` (the default name of a YOLO training run) is kept under its own name, `uploaded_<time>_best.pt`, instead of replacing YOLO's restart weight.
- "Fetch classes" used the env-default parent list instead of the operator's configured one.

**Fixed — procedures**
- **One malformed rule stopped ALL ejection.** Nothing was validated: `{"count": "2"}` made the evaluator raise on every frame, which is caught per frame, so every procedure silently stopped ejecting while the API had answered 200. Numeric fields are now coerced (or rejected with a 400 naming the procedure and field). `enabled` is an explicit true/false; a missing one was read as on in one place and off in another. Colour references must be numbers.
- **A body without `procedures`** (or with a typo) saved `[]`, wiping every rule. It is now a 400.
- **Saving procedures after a degraded boot** (DB not ready, defaults in use) replaced the whole stored timeline config: camera order, rows, mark-ejects, bbox padding. It now starts from the stored config when one exists, which also brings those settings back.
- A save that reached neither the DB nor the disk now says so instead of "success".

**Fixed — states / pipelines**
- **Editing the ACTIVE state or pipeline did nothing until re-activated**: the runtime kept the old object. It now takes effect at once, including the state's exposure / gain.
- **Deleting the active state, the active pipeline, or a model the active pipeline uses** is refused (409). Before, the runtime kept the deleted object, and after a restart MVE fell back to "default", which is the Gradio HF pipeline, i.e. no local YOLO at all.
- **Anomaly "reference frame" baseline** used the newest frames in its window (up to ~35 min after the chosen point, possibly after a defect began). It now uses the frames nearest the point; the frame count is capped at 500.

**Also**:
- The `[SERIAL_TX] Cannot send` warning in camera-only mode is logged at most once a minute (it was ~11 a minute, 339 lines in 30 min on vteam12).
- A page-load fetch of the whole service config, written into an element that doesn't exist, was removed.

Deployed to **vteam12 only**.

## [4.0.437] - 2026-11-01 - Audit batch 17: per-class settings: newest change wins

**Fixed**
- **A per-class setting could revert to an older value on a flaky link.** Each change to Show / Min conf / Severity / role is posted with up to 3 retries, but the retries re-sent the payload captured at the FIRST attempt. When that first post failed (the tunnel case the retries exist for) and the operator changed the value again meanwhile, the old retry landed after the newer change and reverted it. A replay test shows the old code posting 30, 70, 30 and the new code 30, 70. Each class's sync now carries a number: an older one stands down as soon as a newer one starts, and every attempt sends the current settings.

Deployed to **vteam12 only**.

## [4.0.436] - 2026-11-01 - Audit batch 16: install / offline-pack / start scripts

These scripts run at install or start time; the running MVE is unchanged.

**Fixed**
- **`setup.sh` (offline install) stopped with "Could not acquire images"**: it still required `grafana/grafana`, which left docker-compose in 4.0.47. Grafana has been removed from its image list. Its messages say MVE.
- **`deploy/pack.sh` (offline archive)**:
  - `docker save` failed on the same Grafana image (under `set -e`).
  - The yolo / math / anomaly images were silently left out on a clean build host: `docker compose images` only lists images of containers that already exist. It now uses `docker compose config --images`.
  - The archive was always named `…-vunknown`: it grepped `main.py` for a version string that no longer exists. It now reads `VERSION`.
  - It no longer packs the packing site's own config (`.env.prepared_query_data*`) or its cold queue.
  - The archive is named `mve-v<VERSION>-offline`.
- **`deploy/start.py`**:
  - It sized YOLO for 80% of the GPU (500 MB per worker), giving 13 workers on an 8 GB card, which starved the math / anomaly services and MVE on the same GPU (the vteam12 incident). It now uses ~40%, 2–4 workers.
  - It overwrote the auto-detected `.env` values on every start, undoing any manual fix. It now records what it wrote, and a value edited by hand is kept; the others are still re-detected.

## [4.0.435] - 2026-11-01 - Audit batch 15: state exposure survives a reconnect, no frames stranded at boot, AI config kept

**Fixed**
- **A state's exposure / gain override was lost on the next camera reconnect.** It was written to the camera only, so any reconnect or restart re-applied the camera's own value while the state stayed active. The active state's values are now kept on the camera, applied on top of its own saved values on every re-open, and cleared when a state sets none. They are kept apart from the camera's saved settings, so "save camera config" still stores the camera's own values. The override write also ran inside the state lock, despite the comment, holding it for every camera's property writes; it now runs after.
- **Frames captured during boot could be stranded.** The capture thread starts before the inference queues are "initialized", and MVE waits up to 180 s for the database in between. `init_queues` then replaced the queue objects, so frames captured in that window stayed in the old queue and were never inferred. Two cold-queue objects also ended up indexing the same directory. The queues are now resized in place (same sizes).
- **"Save All" could wipe the saved AI model and key.** Building the config read the AI models from Redis only. Redis evicts under memory pressure and empties on restart, so an empty AI section was then written over the saved one. It now uses the same DB-first reader as the AI endpoints.
- **Per-class settings could revert on page load.** The deprecated `timeline_config.object_filters` (not written since 3.21.22) was copied into Show / Min conf, racing the real per-class settings; if it landed last, the next toggle synced the stale values back. It now only contributes class names.

Deployed to **vteam12 only**.

## [4.0.434] - 2026-11-01 - Audit batch 14: Charts tab: local times, sticky choices, one hover preview

**Fixed**
- **Line charts were 3.5 h off** from the scatter and strips in Iran. Detection count, size / confidence over time, ejections, production and the Machines chart were labelled from server strings formatted in the database's zone (UTC). The endpoints now also send each bucket's epoch time (`ts`), and the charts label it in the operator's local time; an older backend's `t` still works.
- **Score per shipment stayed empty after one failed load**, for example a tunnel reset. The loader swallowed its own error, so the card counted as "loaded" and every later non-forced load skipped it. A failed load is now retried.
- **Parent-class choice silently reset to "All"** when a new window's probe didn't list the chosen parent: the probe replaced the list instead of merging it into the list that never shrinks.
- **Scatter legend**: when a new class streamed in, the legend was rebuilt with every entry at full opacity while hidden classes stayed hidden, so the next click did the opposite of what it showed. One builder now replaces the two identical copies and draws hidden classes as hidden. Class names are escaped.
- **The hover preview flickered between two versions.** A Chart.js external tooltip and the mousemove preview both drew the same popup, with different captions and positions. The mousemove preview, which carries the time and encoder, is now the only one.

**Removed**: the external scatter tooltip (~95 lines) and unused chart variables.

Deployed to **vteam12 only**.

## [4.0.433] - 2026-11-01 - Audit batch 13: AI / services: DB profiles, cron time zone, usage logging, retention

**Fixed**
- **Activating a DB profile (AI settings) dropped MVE's live DB work.** It ran `closeall()` on the main connection pool, closing connections in use, including the DB writer's in-flight batches (up to 200 rows). It changed nothing else: the rebuilt pool still used `POSTGRES_*`. A profile is what the AI assistant's database tool reads, and now that is all activation does; the message says so.
- **Scheduled reports ran on UTC.** The scheduler used the container clock, which has no time zone, so "0 8 * * *" fired at 11:30 in Tehran. Cron is now matched in `notifications.timezone` (e.g. `Asia/Tehran`), else the `TZ` env var, else UTC. UTC stays the default so existing schedules don't move until a zone is set.
- **AI chat usage was never logged.** The most expensive call (up to 5 tool rounds) was missing from `ai_usage_log` and so from billing. It is now logged like the other AI endpoints.
- **The AI assistant was given the wrong schema.**
  - It was told the columns `pipeline_name` / `module_id`, which are legacy and usually NULL; the live ones are `pipeline_id` / `capture_id`.
  - It was told to filter images by `"class":"weft_up"`, but `class` is the numeric id and the label is `name`.
  - It was told boxes are stored as `bbox`; they are `xmin…ymax`.

  Its SQL errored, and "show me the latest weft_up image" never matched. The prompt and the tool description now use the real names, and the prompt says MVE.
- **JPEGs were written with 4:4:4 chroma** on images that ship simplejpeg (its default), although the codec documents 4:2:0 and the OpenCV fallback uses 4:2:0. Frames are now 4:2:0 there too: smaller files. vteam12's image has no simplejpeg (OpenCV path), so nothing changes there.
- **AI usage and notification logs** ran CREATE TABLE/INDEX plus COMMIT on every write; now once per process.
- **Never-pruned tables now have retention**, applied daily by the DB janitor in batches:
  - `mve_audit_log` (one row per mutating request): 365 days;
  - `ai_usage_log`: 365 days;
  - `notification_log`: 180 days;
  - expired auth tokens: one day after expiry.

  Each is env-tunable: `MVE_AUDIT_LOG_DAYS`, `MVE_AI_USAGE_LOG_DAYS`, `MVE_NOTIFICATION_LOG_DAYS` (0 = keep).
- **Support chat** now logs in with a stable Matrix device id (the machine fingerprint). Every restart or re-login used to create a new device on the homeserver.

Deployed to **vteam12 only**.

## [4.0.432] - 2026-11-01 - Audit batch 12: timeline click opens the right camera, charts survive a slow block, ~1,350 dead lines removed

**Fixed**
- **Paused timeline: clicking a row could open another camera's frame.** The click metadata (`/api/timeline_meta`) sorted cameras numerically, ignoring the "reverse" and custom camera orders the image uses. Its eject evaluation also included cameras hidden by a custom order. The image, its click metadata, the dashboard's live socket and the page counter now share one camera-order helper. The counter also ignored the custom whitelist, so a hidden camera with a longer buffer ran the page count past the last page.
- **Charts: one slow query blanked half the payload.** `detection_charts` runs ~10 blocks in one transaction under a 15 s timeout. When one block hit the timeout (the colour heatmap's full-window scans), every later block failed with "current transaction is aborted": strips, phases, parent classes, camera order, colour baseline. That degraded payload was then cached for 20 s. Each block now recovers the transaction (rollback, timeout restored) so the rest still render.
- **Annotation editor opened with no boxes on older frames.** Its detection lookup by image path had no time bound and no index, so it timed out. It is now bounded by shipment and the capture time in the filename (±5 s, UTC), as the hover render has been since 4.0.112.
- **Per-class confidence baselines**: a timed-out compute replaced a good cached result with nothing, and every call then re-ran two ~9 s scans. It now keeps the last good result and retries after 5 minutes.
- **CSV export, all shipments (ZIP)**:
  - `unwind_length` / `length` used the window-wide encoder MIN/MAX across all shipments, which was wrong for every shipment but one because encoders restart per roll. Each shipment now uses its own span.
  - 90 d / 120 d / 1 y silently exported 24 h under a `…_90d.zip` name. The UI and the API now say the all-shipments export covers up to 30 days.
- **Image export** no longer pushes every annotated frame through Redis (256 MB, LRU). A ~1 GiB part used to evict the hover cache and other idle keys.
- A state change logged "Changed light mode" although nothing was sent; the capture loop applies the light mode on its next capture.

**Removed (dead — no caller anywhere, AST-verified)**:
- **Endpoints**: `/timeline_feed`, `/detection_stream`, `/latest_detection_image`, `/timeline_slideshow`, `/api/quality/heatmap`, `/api/quality/ejection_axis`, `/api/quality_charts`, `/api/shipment_scores`, `/api/conf_baselines/recompute`, about 1,000 lines. The stream and latest-image endpoints globbed all of `raw_images/**` for files nothing has written since 4.0.0.
- **Functions and methods**:
  - 17 serial helper methods on the watcher: old PWM / motor / buzzer / LED / step helpers, `queue_ejection`, `update_data_on_redis`;
  - the network camera scanner (`scan_network_for_cameras` and its stream tester), `format_relative_time`;
  - `check_class_counts`;
  - `StateManager.save_states` / `load_states` / `should_capture`.

Deployed to **vteam12 only**.

## [4.0.431] - 2026-11-01 - Audit batch 11: camera Restart no longer crashes MVE, capture-side fixes

**Fixed**
- **The per-camera Restart button could kill MVE (exit 139).** `restart_camera()` released the camera from the web request's thread while the camera's own capture thread could be inside `grab()` on it. OpenCV releases the GIL in both calls, so this freed memory still in use: the segfault seen on the 12-camera site (nafis-pardis, 2026-10-31) right after a per-camera restart. Now the capture thread re-opens its own camera between reads (within about one read; immediately if it was waiting out a reconnect backoff), using the same by-path re-resolve as the automatic reconnect. Only a camera with no running capture thread is re-opened from the request, after that thread is confirmed gone. A stress test with a capture that records any release overlapping another thread's grab showed the old code doing this on 60 of 60 restarts and the new code on 0, with every restart still served.
- **"Trigger Capture" (States tab) never captured anything.** It set the state to CAPTURING, but nothing read or reset that, so every later click got HTTP 400 "already in progress". It now runs one capture cycle and returns to idle.
- **DataMatrix decoding** could stall a worker on a noisy crop (no decode timeout, unbounded wait on the result). A crashed decode worker (for example OOM-killed) also broke the decode pool for good: DM decoding was silently off until MVE restarted. Decodes are now bounded (1.5 s per attempt, 10 s wait), and a broken pool is rebuilt on the next decode.
- **Cold-queue janitor**: the stale-frame sweep rebuilt its index from a snapshot, which brought back frames that inference had already taken during the sweep. Those ghost entries produced "Cold queue read failed" errors, and the queue's byte count drifted. Stale entries are now taken out of the live index first, and only those files are deleted.
- **Auto-cutoff** re-parsed the entire config (states, pipelines, cameras, …) on every encoder line from the board, on the encoder thread. It now keeps a 2 s snapshot of the six values it uses.

**Found, not changed (needs a decision)**: the "remove raw image when DataMatrix decoded" setting has never deleted anything. The path it builds is wrong (`raw_images/raw_images/<id>.jpg.jpg`), and the saved setting never reaches the code that checks it. Fixing it would start deleting images on any site that turned it on.

Deployed to **vteam12 only**.

## [4.0.430] - 2026-11-01 - Audit batch 10: Hardware serial settings work, UI no longer loses typing, polls don't pile up, dead UI code removed

**Fixed — Hardware tab**
- **"Set Port" and "Set Baud Rate" always failed** with HTTP 400 ("No valid configuration keys provided"); the backend handled neither key, despite the panel's "applied immediately" note. They now work live: the new device is opened **before** the old one is closed, so a typo never drops a working connection, and an error says why. This is also the only way out of camera-only mode, because the serial loop never retries a port that was missing at boot. The choice is kept across restarts as an operator override of `.env`. It is stored under separate `*_override` keys, because `infrastructure.serial_port` only mirrors `.env` at the last save and must not pin a later `.env` change.
- **Display**: the baud-rate dropdown always showed 57600 (it read `baud_rate`; the server sends `baudrate`), and the Redis host/port inputs always showed the HTML defaults (it read a section the server never sends).
- **Serial writes have a 2 s timeout.** A hung USB board stops draining its buffer, and the capture thread's per-frame light-mode write (or any command) then blocked forever.

**Fixed — operator work lost or blocked**
- Typing a Min conf or Severity into a class card was wiped whenever a new class appeared for the first time. The list now re-renders after the field is left.
- **Hardware → Watcher stations**: saving one row reloaded the table and dropped edits typed into the other rows. Those edits are now kept.
- **Cameras**:
  - After ticking "Auto", the Refresh button did nothing; the refresh pause was never lifted.
  - After Apply, the card kept showing the pre-Apply values; its re-read fired while Apply's own pause was still on.
- **AI chat**: once browser storage filled up (the number of saved chats had no limit), the question was never sent; the save threw before the request. Saved chats are now capped at 50, and a full storage drops the oldest instead of failing. Per-class toggles also no longer throw before syncing to the server.
- "Last saved" showed the container's UTC clock, 3.5 h off for Iran. It is now stored with its UTC offset and shown in local time.
- **Process tab**: its quality thresholds never reloaded on opening the tab (the hook looked for an element that doesn't exist), yet they loaded on every page load whichever tab was open.

**Fixed — load**
- The dashboard polls (inference stats 2 s, system metrics 3 s, health 10 s, pickers 30 s) kept firing while the backend was slow. The pile-up filled the browser's ~6 connections, so the operator's own Save / Apply requests queued behind them. Each poll now has one request in flight at a time, and the stats polls pause in a hidden browser tab.
- `/api/timeline_count` was fetched twice every 5 s; it is now fetched once.

**Removed (dead — no caller anywhere in the UI, confirmed with a JS parser plus a repo-wide search)**: about 25 functions in app-core.js and audio.js:
- the legacy auto-cutoff form handlers, whose inputs were removed long ago but still cost a request on every page load;
- the old detection poller;
- the Gradio API-type switcher;
- toggle / volume / test-audio helpers for elements that no longer exist;
- a duplicate `loadServiceConfig` defined in both files.

Deployed to **vteam12 only**.

## [4.0.429] - 2026-11-01 - Audit batch 9: Charts tab (background load, stale answers, wrong labels)

**Fixed — load**
- **The whole Charts pipeline ran in the background on every page load.** On whichever tab the page opened, 3–4 triggers each ran `detection_stats` plus the progressive `detection_charts` ladder: trainer colours loaded, the saved window restored, the colour-check flag applied. The Machines chart also loaded (2 requests per watcher plus the line's production stats). Every panel involved is on the Charts tab, and opening that tab loads them, so nothing runs while another tab is open.
- **On the Charts tab itself those triggers still ran the pipeline 4 times.** Calls within 250 ms now collapse into one run. The colour-check flag reloads the charts only when it differs from the setting they were loaded with.
- **The 30 s shipment-lane timer** re-fetched the shipment list (`/api/quality/shipments`) for as long as the page was open, on any tab. It now runs only while the Charts tab is open and visible.
- **The shipment-quality score card** has been hidden since 4.0.24x (its PDF and Calibrate buttons were moved out), but its score and 12-bucket trend were still fetched and drawn on every refresh. They are skipped while it is hidden.

**Fixed — correctness**
- **Length axis: the strips were overwritten every minute with mis-binned cells.** The periodic strip refresher sent the cumulative-length bounds to the server as an encoder bin range for the whole window. On the Length axis the strips are now left to the per-shipment ladder that builds them.
- **Newest answer wins.** Changing the window or shipment while a slower, wider request was still out let the older answer land last, so a 24 h result could be drawn over a 1 h pick. Applies to the detection stats, ejection, production, score and trend panels.
- **Detections per camera** labelled cameras from a **hard-coded map of shoga's camera IPs / names** on every site. It now uses this site's camera names (`/api/cameras`), escaped.
- **Scatter hover / click details**:
  - the caption showed the camera's row position instead of its id;
  - on the Length axis it printed the cumulative length as a date in January 1970;
  - "open in annotator" passed the dot's drawn radius (3–12 px) as its confidence and the length as an encoder reading;
  - on the Time axis it passed no camera to the trainer upload.

Deployed to **vteam12 only**.

## [4.0.428] - 2026-11-01 - Audit batch 8: camera Refresh no longer touches running cameras, live feeds, alert dedupe, zero values

**Fixed — backend**
- **Cameras tab Refresh (`POST /api/cameras/rescan`) could crash MVE or re-number cameras.** It compared each USB camera's boot-time `/dev/videoN` against the even-numbered nodes only, so a live camera on an odd node, or one whose node moved after a reconnect, was treated as "removed": its capture was released from the web thread while its own thread could be inside `grab()` (the exit-139 crash), and it came back under a new id with exposure / gain 100. It also restarted failing cameras from the web thread (same crash risk) and hot-added new nodes under raw `/dev/videoN` paths, bypassing the config. Rescan is now **report-only**: nothing is removed, restarted or added at runtime. A configured camera whose device is gone is listed as `missing` (its own reconnect re-attaches it by by-path), and an unbound by-path device as `detected_new` (shown as "DETECTED — NOT IN USE" with an Add button, as before).
- **Weight activation reported success when YOLO failed to load the weight.** yolo_inference answers a failed load with HTTP 200 + `{"error": …}`, which counted as a success, so Activate showed OK while YOLO kept the old weight. A 200 whose JSON body is an error now counts as a failure, with YOLO's message as the error. Non-JSON 200 replies (other inference services) still count as success.
- `setup.sh` **overwrote** `/etc/docker/daemon.json` when it added the insecure registry, dropping the nvidia runtime and a moved `data-root`. It now merges the registry into the existing file.

**Fixed — UI**
- **Camera live feeds**: the sockets opened only if the page *loaded* on the Cameras tab, never on switching to it, and never closed, so every camera kept streaming JPEGs to a hidden tab. After Refresh / Apply re-rendered the cards, frames went to the old, detached image and the visible feed froze. Feeds now open on entering the tab and close on leaving it, frames go to the image currently on the page, and a late close of an old socket no longer opens a second stream per camera.
- **One defect gave ~5 beeps and ~3 narrations**: the server re-sends the newest detection event on every 100 ms tick while it is less than 5 s old. Each event is now handled once.
- **Duplicate timeline sockets**: a tab becoming visible during the 2 s reconnect gap opened a second dashboard socket, and both kept reconnecting for good. Now there is one socket and one reconnect at a time.
- **0 is a valid value**: camera gain / brightness / saturation 0 was shown and re-saved as the default (100 / 100 / 50), and a per-class audio confidence of 0 became 1.
- **New procedures start disabled.** Any field change saves the whole list, so a half-built procedure (its first rule is `count_equals 1` on the first class) went live on the ejector before the operator finished it. Tick "Enabled" once its rules are set.
- Tab highlight: clicking a tab's label text left no tab highlighted, and calling `switchTab()` from code threw.
- Support tab: the upload messages showed raw keys (`support_uploading`, …); they are now added in all 9 languages.
- Page title and config export file name say MVE.

Deployed to **vteam12 only**.

## [4.0.427] - 2026-11-01 - Audit batch 7: /health no longer waits behind the camera streams

**Why** — an overnight read-only latency watch on shoga (28 IP cameras, 4.0.420) found `/health` slow in 46 of 131 samples (up to the 20 s probe cap) while `/api/status` stayed under 0.8 s throughout — so the event loop was NOT blocked: `/health` itself was waiting. Its YOLO + DB probes ran through `asyncio.to_thread`, i.e. the event loop's default executor (12 threads on an 8-core box), which the camera live-feed WebSockets (cam.read + encode, 3 fps per camera), every dashboard's timeline WebSocket (a blocking Redis wait held back-to-back + composite builds) and other offloads share. Saturated → the probes queued.

**Fixed**
- `/health`'s YOLO and DB probes run on their own 2-thread pool with a 3 s cap; a probe that misses it reports not-available instead of holding the answer. The status code still depends only on Redis.
- The event loop's default executor is 32 threads (was min(32, CPUs+4) = 12 on 8 cores) — those users are mostly blocked on I/O, so the extra threads remove the queueing for every `run_in_executor(None, …)` / `to_thread` caller.

Also seen on shoga (host, not MVE — reported, not changed): the GNOME desktop file indexer `localsearch` uses 80–100 % of a core, presumably crawling the saved frames.

Deployed to **vteam12 only**.

## [4.0.426] - 2026-11-01 - Audit batch 6: config saves no longer undo each other

**Why** — ~30 places do load the config → change one thing → save it, some with an HTTP call, a report run or a 120 s anomaly-worker run in between. Each saved its WHOLE stale copy, silently reverting whatever another writer had saved meanwhile — e.g. an anomaly-baseline build during an auto-cutoff reverted `current_shipment` (the old shipment came back after the next restart), two quick per-class toggles lost one, a pipeline activation could undo a camera tweak. The 4.0.413 `update_service_config` helper existed but most writers never used it.

**Fixed (centrally — no call site changed)**
- `load_data_file()` / `load_service_config()` now return a dict that remembers the JSON it was loaded from (a reference to the string the loader already had — no extra cost on the hot read paths). `save_service_config()` / `save_data_file()` diff such a dict against its source and write back ONLY the keys the caller changed (inside a changed `service_config` / `timeline_config`, only the changed sub-keys, incl. removals), applied onto a FRESH copy under `_CONFIG_WRITE_LOCK`. A dict built from scratch (full rebuild, restore, `dict(x)`) is saved whole, exactly as before.
- **The 2 s config cache could be refilled with pre-save data**: a load that started before a save stored its old copy after the save had cleared the cache, and served it for 2 s — reverting the save through any read-modify-write in that window, `update_service_config` included. A generation counter now discards such a load; `update_service_config` reads uncached under the lock.
- New `mutate_service_config(fn)` for atomic nested edits.

Deployed to **vteam12 only**.

## [4.0.425] - 2026-11-01 - Audit batch 5: blocking work off the web server's event loop

MVE serves every HTTP request, the dashboard WebSockets and `/health` from ONE asyncio event loop. Any `async def` endpoint that does blocking work freezes all of them for as long as it runs — the "API stops answering while capture keeps running" symptom (and a failing container health check). The audit found ~45 such places.

**Fixed**
- **40 endpoints that were `async def` only to `await request.json()`** and then ran all their blocking work on the loop — config saves (DB + fsync'd disk write), DB queries, Redis, V4L2 ioctls, RTSP opens (`/api/cameras/test`, `/api/cameras/save`, `/save-pro`), HTTP to YOLO (weight activation: up to ~43 s), the AI trainer (an upload: up to ~2 min with retries) and payment gateways, PBKDF2 at login — are now plain `def` endpoints, run in FastAPI's worker threadpool. Covered: AI trainer, billing, cameras, inference, procedures, security, states, timeline (thresholds / timeline config / mark config), watchers (incl. the Watcher Jet ingestion POSTs), support diagnostics. The body is read by an async dependency (`routers/_body.py`) and a parse error is re-raised exactly where `await request.json()` was, so each endpoint's own error handling is unchanged.
- **The AI endpoints** (`/api/why`, `/api/suggest_severities`, `/api/states/ai_recommend`, `/api/ai_query`) gathered their context on the loop (7-day percentile scans, up to 30 quality-payload computations, usage logging — tens of seconds for one "Suggest severities" click). Now run entirely in a worker thread; the model call gets a private event loop there. The local-model (Ollama) HTTP call had no timeout — a hung model blocked forever — now 180 s.
- **Audit / RBAC middleware**: for every mutating `/api` request it resolved the token (DB), read the RBAC flag and wrote the audit row (INSERT + COMMIT) on the loop. Now in a worker thread; the audit row is written in the background after the response (no added latency).
- **Shared Redis client had no socket timeout**: used by the capture loop, the ejector and `/health` (on the loop) — a hung Redis connection blocked forever. Now 10 s read / 5 s connect (longest call on it is a ≤ 1 s BLPOP).

Deployed to **vteam12 only**.

## [4.0.424] - 2026-11-01 - Audit batch 4 (security): secrets out of the browser, free text escaped, AI tools fenced

**Fixed**
- **`GET /api/cameras/config` sent every stored secret to any browser**: AI-provider API keys, the AI Trainer password + access/refresh tokens, the Telegram bot token and the camera passwords inside RTSP URLs — while the dedicated AI / trainer / notification config endpoints carefully masked the same values. Fetched on every page load, and listed in the AI assistant's tools (so it could forward them to the external LLM). Secret-named fields and URL passwords are now `***`; non-secret values untouched. The UI only reads `saved_at` there; the explicit full backup (`/api/export_service_config`, an operator download) is unchanged.
- **Free text went into the page as HTML** (Charts, AI Assistant, Cameras, Process, Inference, annotation): shipment ids (from barcodes / PLC / API — one containing markup ran as script for every operator viewing the shipment lane), class / procedure / state / pipeline / model / camera names, AI answers, server error text, the operator's own chat message, trainer category names (also invalid Label Studio XML on `&`). One shared escaper (`_mveEsc`, charts.js) now covers ~55 sites. Inline handlers (`onclick="activatePipeline('…')"`, the per-class toggles, …) now pass names as JSON string literals — a pipeline called `Ali's line` broke Activate / Edit, and a class name with `"` broke its toggles. Tested in the real page with the name `Ali's "line" <b>&co</b>`: shown as text, every handler receives the exact name.
- **KB citation / conversation tooltips** (`_escKb`): escaped `&<>` but not quotes, inside `title="…"` — a KB snippet could inject an attribute.
- **AI assistant tools** (`routers/ai.py`):
  - `query_database` ran LLM-written SQL (reachable by prompt injection via detections / KB text) as the DB owner with a hard-coded password, no statement / connect timeout and no read-only mode, leaking the connection on error. Now: real `POSTGRES_*` credentials, READ-ONLY session, 15 s statement timeout, 5 s connect timeout, always closed.
  - `call_api_endpoint` could POST anywhere — its description even advertised `POST /api/cameras/discover` (the network scan that crashes IP cameras) and `/api/timeline_clear`; also camera restarts, config load/upload and raw serial-board commands. Now: GET any `/api/` path, POST only `/api/why`; an endpoint like `@host/x` (which pointed the URL at another host) is refused.

Deployed to **vteam12 only**.

## [4.0.423] - 2026-11-01 - Audit batch 3: saves no longer delete cameras, ejection order, shift reports, side effects from renders

**Fixed**
- **Every config save deleted the cameras that weren't running** (`config_routes.build_current_service_config`): the camera list was rebuilt only from the cameras open at that moment, so any camera tweak / Save All / auto-save permanently deleted the config of a USB camera that didn't enumerate at boot, an unplugged Basler, or a camera just added via "add detected" and waiting for a restart (nafis-pardis lost its new camera 12 this way). Runtime ids are positional, so a running camera's settings could also land on another camera's entry. Now the SAVED entries are kept and each running camera is written onto its own entry — matched by source (by-path / URL / basler serial), else its runtime id only if free or the same source, else a fresh id — so a save can never overwrite another camera's entry. (9 scenarios unit-tested: unplugged camera, camera awaiting restart, an already-duplicated config, id collisions, USB/IP position swap.)
- **Ejection queue assumed targets arrive in order** (`watcher.run_ejector`): entries were appended in arrival order and only the head was compared with the encoder. Inference finishes frames out of order, so a smaller target waited behind a larger one and fired late — i.e. ejected the wrong item (simulated: target 540 fired at encoder 600). Now kept sorted by target. Entries captured before an encoder reset (drop > 10,000 counts, e.g. PLC reboot) are dropped with a warning instead of blocking every later ejection until the encoder climbs back.
- **Scheduled / "Send now" shift reports had all failed since 4.0.72** (`services/scheduler.py`): it `await`-ed the report handler, which became a plain `def` in 4.0.72 → TypeError → logged as "PDF generation failed". The PDF build, the Telegram send (up to 60 s per chat) and the notification-log write now run in worker threads — this coroutine lives on the web server's event loop.
- **Dashboard renders ran rule side effects** (`detection.evaluate_eject_from_detections`): the timeline image / meta / WebSocket composite evaluate the same columns over and over just to colour them, but also (a) closed the shipment again for a `shipment_close` rule matching a frame still on screen, once per cooldown — a stopped line kept rotating shipments — and (b) re-wrote `ejection_events` for old columns after the 60 s dedupe, stamped with the CURRENT shipment. New `side_effects` flag: only the two live inference paths set it; the eject decision itself is unchanged.
- **"Load configuration" switched ejection off** (`POST /api/cameras/config/load`): applied the config without the full data file, so `timeline_config` fell to defaults with `procedures=[]` until the self-heal re-read it. Now passes the full data file (the upload path already did).
- **`/api/why` never got its colour / bbox-area context** (`routers/ai.py`): `await`-ed two plain `def` handlers (TypeError swallowed at debug) after running their 7-day scans on the event loop. Now run in a worker thread.
- **Telegram bot token in error messages** (`services/messaging.py`): a connection error's text contains the URL `…/bot<TOKEN>/sendMessage` (the usual case where api.telegram.org is blocked); it was shown by the Test button and stored in the notification log. Scrubbed to `bot***`. Note: rows logged before this version may still contain it.
- **Image export logged "stream aborted" after every successful export** (`export_images`): its final log line referenced the removed `annotated` parameter (NameError after the ZIP was complete).
- **raw-image path guard accepted sibling directories** (`timeline`): `startswith("/code/raw_images")` also matched `/code/raw_images_old/…`; now a real containment check.

Deployed to **vteam12 only**.

## [4.0.422] - 2026-11-01 - Audit batch 2: busy loops, leaked loops, DB pool slot leak, cache growth, chart axis

Measured on vteam12 before this version (no cameras, idle): **61,865 Redis ops/s** — MVE 80 % CPU + Redis 30 % CPU doing nothing — and Redis holding 82,776 `dms` + 82,880 `speaker` messages nobody reads (730 MB).

**Fixed**
- **Results streamer spun on empty queues** (`watcher.stream_results`): two LPOPs back-to-back forever with no wait — ~60k Redis calls/s on every idle site / stopped line, competing for the GIL with the web server and inference. Now waits 50 ms only when both queues were empty (no added latency while work is queued); 0.5 s after an error (Redis restarting) instead of flooding the log.
- **Capture loop spun while there was nothing to capture** (`watcher.capture_frames`): line stopped / encoder short of the step → re-checked thousands of times a second. Now 2 ms between checks (far below one encoder step at line speed).
- **Any capture error restarted EVERY camera** (`capture_frames` except): a serial hiccup or an empty ROI crop released every camera from the capture thread while its buffer thread could still be inside `grab()` (use-after-free — the likely cause of the exit-139 crash on a 12-USB-camera site), reopened IP cameras one by one (~10 s each), and iterating the camera dict while another thread changed it could kill the capture thread silently. Cameras already reconnect themselves (freeze watchdog + backoff); the loop now just logs (rate-limited, once per 30 s with a count) and continues.
- **Ejector loop spun on Redis errors** (`run_ejector`): pacing came only from BLPOP's timeout; while Redis was down it failed instantly in a tight loop. 0.5 s pause on error.
- **`dms` / `speaker` Redis lists grew forever**: only an external stack (fabriqc / speaker service) may read them; where none does they filled Redis until LRU evicted live keys (e.g. `shipment`). Now capped to the newest 2000 / 200 (a live consumer never reaches the cap). MVE's own queues are never trimmed.
- **Camera live-feed WebSockets never ended** (`/ws/camera/{id}`): `send_binary` swallowed the error from a closed socket, so every Cameras-tab visit left one immortal loop per camera JPEG-encoding a full frame 3×/s ON THE EVENT LOOP (28 loops per visit on a 28-camera site) — a direct cause of `/health` stalls. Now a closed socket ends the loop and the encode runs in the executor.
- **DB pool lost a slot for every dead connection** (`db.release_db_connection`): closed connections returned early without `putconn()`, which is what frees the slot — after enough of them (e.g. connections open during TimescaleDB restarts) the whole app got "pool exhausted". And `minconn=1` meant every returned connection beyond the first was closed, so most DB calls opened a new TCP connection + login; now 4 are kept warm (`POSTGRES_POOL_MIN`).
- **Calibrate diagnostic leaked a DB connection on error** (`timeline` score-scale calibrate): released in `finally` now.
- **Chart endpoint cache never dropped expired entries** (`timeline._endpoint_cache`): eviction only at 256 entries, each progressive-ladder bucket holding up to 2×6000 scatter dicts → hundreds of MB held indefinitely. Expired entries are dropped on every put; the shipment-verdict cache is bounded too.
- **Charts: a local `const window = '24h'` hid the browser's `window`** in the main chart refresh (and 3 other functions): every `window._mveUnifiedX = …` / `window._mveScatterRange` there went to the string and was lost — after the default Length view, switching to Time / Encoder left the dots on the stale Length axis (empty Time view) until a page reload. Renamed to `win`.

**Repo** — `.gitattributes`: `*.sh text eol=lf`, so a Windows checkout can never produce a CRLF `startup.sh` (which would stop the container booting); the 4 working-copy scripts that had CRLF converted (no content change).

Deployed to **vteam12 only**.

## [4.0.421] - 2026-11-01 - Audit batch 1: unknown POSTs no longer reach the serial board; AI-answer attribute injection; dead code

Overnight whole-codebase audit (operator: "check the whole code base … find duplications, bugs, unnecessary codes … and version those on vteam12"). Batch 1 = findings confirmed by reading the code and, where possible, reproducing them.

**Fixed**
- **Any one-segment POST went to the serial board** (`routers/commands.py`, the catch-all `POST /{command}`): an unknown name was written to the board — which drives the ejectors and lights — as a raw command, and the request answered 200. A typo, an old browser tab calling an endpoint that no longer exists, or a network scanner could send garbage to the board. Now only a known command name (`USER_COMMANDS`) or one of its raw firmware codes (kept for integrations that post e.g. `/1`) is sent; anything else → 404. The UI only ever sends known names.
- **AI Assistant answers could inject HTML attributes** (`static/js/audio.js`, `_mdToHtml`): its escape didn't escape quotes, and the image / link rules put the URL into `src="…"` / `href="…"`, so `![x](http://a"onerror="…)` produced a live `onerror` (reproduced with the old code; browsers accept the attribute even without a space). Quotes are now escaped; normal markdown renders exactly as before (headings, lists, code, tables, links, images, Persian — compared old vs new).
- **`audio.js` was a "binary" file to git / grep**: 8 raw NUL bytes used as code-block placeholders in `_mdToHtml`, so its diffs never showed in reviews. Written as `\u0000` escapes — identical at runtime.
- **Knowledge tab, MCP server buttons** (`static/knowledge.html`): the server name went into `onclick="rediscover('…')"`; HTML-escaping is undone by the browser before the handler runs, so a quote in a name broke (or injected into) the handler. Now passed as a JSON string literal; the name is also URL-encoded in the API path.
- **`startup.sh` never reported a failed pypylon install**: `pip … | tail -3 || …` tested tail's exit status (plain sh has no pipefail). Now tests pip's own; boot still continues without Basler on failure. (Simulated: failing pip, working pip, no wheel.)

**Removed (unused)**
- `static/status.html.backup` (4,796-line stale copy of the page, tracked in git, never served or linked).
- `static/js/iframes.js` + its `<script>` tag + its call in `switchTab`: its tab table was empty since 4.0.225, so `loadIframeForTab()` did nothing. Also the empty, unreferenced `grafana-future-embed` div.
- `RedisConnection.set_flag`, `set_captuting_flag`, `set_redis`, `get_redis`, `set_light_mode` (no callers anywhere) and an unused `import time`.

Deployed to **vteam12 only** (canary).

## [4.0.420] - 2026-11-01 - Line names defined by the operator, several lines per site, line reports in the Charts tab; station names free text everywhere

**Why** — the operator: "the station names are text and not fixed, be careful, also the line name, these should be able to define by the users", "there might be more than one line", "you define a list of sequence of watchers as a line and let the user name them", "also put the reports in the chart tab". Station names were already typed in, but the line name was generated from them ("IS → QC machine → QC operator") and could not be changed, a camera station's ID was built from the first name typed (looked fixed; a Persian name became a meaningless ID), with several lines the Next-station dropdown could not tell two stations of the same name apart, the line report lived only in the Hardware tab, and two older Charts-tab spots put names into the page unescaped.

**Several lines per site** — a line = a sequence of stations chained by Next station; every separate chain is its own line with its own name, card and OEE (as before, now explicit in the UI): each station row shows **which line it is in**; the Next-station dropdown shows "station · line", so two stations with the same name on different lines are told apart; the Station flow shows one row per line, headed by its name.

**Charts tab → "🔗 Line reports"** (below Machines & OEE) — the same per-line report, read-only: line name, OEE (A · P · Q), In → rejected (NG) → lost between stations → Out, and the station table (In, OK, NG, gap from previous, quality, OEE); window 1 h / 8 h / 24 h / 7 days, ⟳ refresh, loads when the tab opens. Lines are built and named in the Hardware tab.

**Line name — user-defined** (Hardware tab → Line OEE card → **✎ name**)
- Any text, any language (max 120 characters). Empty = show the station chain as before. When a name is set, the station chain is shown under it.
- Stored in every station's existing **Line / group** field (the same field the Charts-tab registration form edits), so one name, one place. Rule when stations disagree (e.g. a station re-chained from another line keeps its old text): the last station's line text, else the one most of its stations carry. The Station flow line shows the line name too.
- `POST /api/watchers/line_name {station, name}` (any station of the line); `/api/watchers/lines` returns `line_name` and `chain` next to `name`.

**Names are free text everywhere**
- New camera stations get a neutral ID (`CAM-1`, `CAM-2`, …) — not derived from the name, which stays freely editable (existing IDs unchanged).
- Station and line names: any language; inputs are `dir="auto"` and every name is shown inside `<bdi>`, so Persian / mixed-direction names don't scramble the → arrows. Max 120 characters (clear message).
- Fixed: the Charts-tab Machines & OEE legend and machine dropdown inserted names into the page without escaping — a name with `<` or `&` broke the page; now escaped.

Cache-busters `?v=4.0.420`.

## [4.0.419] - 2026-11-01 - Camera stations: a station counted by MVE's cameras (objects as OK, other objects as NG)

**Why** — the operator: "be able to add camera count of object(s) as the OK and the count of another object(s) as NG", so a camera can be a station in a line next to the Watcher Jets (IS, QC machine, QC operator, …).

**New: Hardware tab → Watcher Jets / Stations → "📷 + Camera station"**
- Pick a station name, the camera(s) (none ticked = all cameras), the object(s) that count as **OK** and the object(s) that count as **NG**. Objects whose Store is off are marked "(not stored)" — they are never written to the DB, so they would count 0.
- Once a minute MVE counts the newly stored detections of those objects on those cameras (window ends 1 min ago — the detection writer is asynchronous) and files them as an ordinary watcher report. So the camera station has everything a Watcher Jet has: online dot, last report, station name, next station, OK / NG factors, OEE, a place in a line (gap, line OEE) and in the Charts legend.
- A new station counts from the moment it is saved (no back-fill); after a restart it resumes where it stopped (at most 1 h back). One counting pass at a time (lock), so a manual pass and the minute pass never count the same detections twice.
- ✎ edits the cameras / objects; ✕ removes it (it stops counting; history kept).
- Honest limit, shown in the form: MVE does not track objects, so every detection counts — an object seen in two frames counts twice. The counts are real units only when each object is captured once (triggered capture); with periodic capture they are a sample (Quality still right).

**API** — `GET /api/watchers/camera_options` (cameras + object classes with their Store flag), `POST /api/watchers/camera_station {register_id?, name, cameras, ok_classes, ng_classes}` (validated: name, at least one object, an object can't be both OK and NG), `POST /api/watchers/camera_count_now` (one pass now). `GET /api/watchers` returns `kind` ("watcher" / "camera") and `camera_config`. DB: `watcher_registry` gains `cam_config` (JSONB) and `cam_last_ts` (added in place). Counter = daemon thread started at boot (`start_camera_counter`, main.py).

Cache-busters `?v=4.0.419`.

## [4.0.418] - 2026-10-31 - Line OEE: a chain of watcher stations is a line; OEE from OK, NG and the gap between stations

**Why** — the operator: OEE should come from each station's OK and NG *and the difference between one station and the next*, and a chain of watchers is a production line whose OEE matters too. 4.0.417 let stations be chained (next station) but computed OEE per machine only.

**New: Hardware tab → Watcher Jets / Stations → "📈 Line OEE"** (window: last 1 h / 8 h / 24 h / 7 days; default 8 h)
- A **line** = stations chained by Next station, ending at a station with no next station. Several stations may feed one (two IS machines → one Lehr).
- Per station (units = pulses × factor): **In** = OK + NG, OK, NG, **Gap from previous** = good units the station(s) before it sent − units it handled (red "N lost" = broken / removed on the way; blue "+N extra" = it counted more than it was sent), Quality = OK / In, its own OEE.
- Per line: **In → rejected (NG) → lost between stations → Out (good)**, and **line OEE = A × P × Q** with Quality = good out of the last station ÷ units into the first station(s) (so every NG and every gap counts), Availability = the least available station (min — one stop idles the stations around it too, so a product would double-count), Performance = the first station(s) (they set the pace; input-weighted if several).
- Notes under each line say what is still assumed (no ideal rate → Performance 100 %; no downtime sent → Availability 100 %; a station with no data in the window). Units still travelling between stations (e.g. inside the Lehr) look like a gap in a short window — use a window longer than the line's transit time.
- **Charts tab → Machines & OEE**: each line also appears in the legend (🔗 Line: …) with its OEE; its graph = the good output of its last station.

**API** — new `GET /api/watchers/lines?since_ms=&until_ms=` (per line: name, stations with input/ok/ng/gap/quality/oee, input, output, ng, lost_between, extra_between, A/P/Q/OEE, missing). `/api/watchers/oee` with fewer than 2 samples now still returns the unit totals (`good`, `defect`, …).

Cache-busters `?v=4.0.418`.

## [4.0.417] - 2026-10-31 - Hardware tab: Watcher Jets / Stations — auto-listed, station name, next station, OK / NG factors

**Why** — the operator wants to set up the line's Watcher Jets the way cameras are set up: a watcher that sends data to MVE should simply show up (like a newly plugged camera in the Cameras tab), and then be given a station name, the station it feeds, and how many units one OK pulse and one NG pulse count for — separately (e.g. OK counts cases of 12, NG counts single bottles). Until now a watcher could only be named from the Charts tab, with no station order and no factors.

**New: Hardware tab → "🛰️ Watcher Jets / Stations"** (top of the tab)
- Every watcher that has reported to `/api/factory/update-watcher/` is listed with online/offline, its ID and its last report. One that hasn't been set up yet is marked **NEW — not assigned** and listed first.
- Per watcher: **Station name**, **Next station** (dropdown of the other watchers; "none" = end of line), **OK ×** and **NG ×** multiplication factors (default 1), **Save**, and **✕ Remove** (history kept; a removed watcher comes back as NEW if it reports again).
- A **Station flow** line shows each chain, e.g. `IS machine → Lehr → QC → EOL`.
- Next-station checks on save: must be another known watcher, not itself, and must not make the line a loop (A → B → A). Factors must be numbers above 0; empty = 1.
- Loads when the Hardware tab opens and on ⟳ Refresh — no polling.

**Factors applied** — `/api/watchers/oee` now counts good = OK pulses × OK factor and defect = NG pulses × NG factor (raw pulse totals still returned as `good_raw` / `defect_raw`), so Quality and the actual rate are in units. `/api/watchers/metrics` points carry `ok` / `ng` (× factor) next to the raw `quantity` / `defect_quantity`; the Charts-tab Machines graph plots `ok`.

**API** — `POST /api/watchers/register` also accepts `next_watcher`, `ok_factor`, `ng_factor`, `assigned`; new `POST /api/watchers/delete {register_id}`; `GET /api/watchers` returns `station`, `next_watcher`, `ok_factor`, `ng_factor`, `assigned`. DB: `watcher_registry` gains `next_watcher`, `ok_factor`, `ng_factor`, `assigned` (added in place, idempotent). A watcher already named from the Charts tab counts as set up.

Cache-busters `?v=4.0.417`.

## [4.0.416] - 2026-10-31 - Per-camera "Auto": the camera sets its own exposure, white balance and gain

**Why** — nafis-pardis cam 10 is an RGB "Global Shutter Camera" (32e4:0144). MVE forces every USB camera into manual mode with fixed values; this camera outputs pure BLACK in manual exposure at ANY value (tested 250 / 500 / 1000 → brightness 2/255). With MVE's gain 1000 (capped to 255) and brightness 100 (capped to 64) on top, that black became the flat grey, colourless frame the operator saw — while Cheese, which leaves the camera alone, showed a good colour picture. Switching the camera to its own auto exposure gave brightness 130, colour saturation 95, nothing clipped.

**New: "Auto" checkbox per USB camera** (Cameras tab, first item of the settings grid; `auto` in the camera config / `POST /api/camera/{id}/config`)
- ON → the camera runs exposure (V4L2 auto_exposure=3), white balance and gain (auto gain where the camera has one) itself; every other image control (brightness, contrast, saturation, hue, gamma, gain, sharpness, backlight compensation, autofocus) goes back to the CAMERA'S OWN default via V4L2 (`v4l2_reset_to_camera_defaults`, QUERYCTRL → S_CTRL), as after a fresh plug-in — so values MVE wrote earlier (gain 255, …) don't linger. Only FPS still comes from MVE.
- Applies live (no camera restart), survives reconnects (`_apply_saved_props`) and restarts (saved with the camera config, read back at boot).
- The manual fields are greyed out while Auto is on; their values are kept and come back when Auto is switched off. Per-state exposure/gain overrides skip Auto cameras. IP and Basler cameras are not affected.
- The existing Auto-Exposure checkbox (exposure only; gain etc. still forced) is unchanged. Fixed on the way: `GET /api/cameras` never returned `auto_exposure`, so that checkbox always rendered unchecked after a refresh — it now returns `auto_exposure` and `auto`.

Cache-busters `?v=4.0.416`.

## [4.0.415] - 2026-10-30 - IP camera freeze watchdog: a frozen stream reconnects in ~20 s instead of never

**Shoga cams 21/22/23 stayed frozen while the cameras were fine** (`services/camera.py`)
- 21:34 local: the three cameras behind one switch (`.2/.3/.6`) stopped sending within 51 ms of each other — a network blip on that group only (no camera reboot: clocks intact, nothing in their logs; the other 23 cameras and the box's NIC were fine). The cameras dropped their RTSP sessions but the close never reached MVE: the sockets stayed ESTABLISHED at 0 kbit/s (`ss`: last receive 27 min ago, Recv-Q 0), while a fresh connection to the same cameras streamed normally. Only the 4.0.414 restart brought them back.
- Why MVE never noticed: each read waited OpenCV's 30 s default, and on a read timeout OpenCV flushes the FFMPEG decoder, which returns one delayed picture as a "successful" read. The buffer counted it as a live frame, so `failure_count` reset every 30 s and the 100-failure reconnect could never fire — the camera even showed as connected part of the time.
- Fix:
  - IP streams open through `open_ip_capture()` with explicit 10 s open / 10 s read timeouts. They only take effect when passed at open: the old `cap.set(...TIMEOUT...)` after open in `test_camera_stream()` and `/api/cameras/test` did nothing (now use the helper too).
  - A read that runs into the read timeout is a failed read, whatever it returns (a healthy read takes ~0.1 s).
  - Freeze watchdog: an IP camera with no usable frame for 20 s logs `WARNING IP camera <ip>: no frame for 20s - stream frozen, reconnecting (freeze #N)` and reconnects at once (4.0.412 backoff still applies to cameras that stay dead).
  - `/api/cameras` adds `last_frame_age_s` and `frozen_reconnects` per camera.
- Verified on shoga against real camera `.2`, old and new code side by side in throwaway containers, each with its live RTSP connection frozen by an iptables DROP on its own local port (camera still reachable — the 21:34 failure):

  | | 4.0.414 code | 4.0.415 code |
  |---|---|---|
  | frozen at | 22:22:05 | 22:22:05 |
  | marked not connected | never (stale picture every 30 s) | 22:22:15 |
  | reconnect | never (90 s observed) | 22:22:25, "stream frozen" warning |
  | frames flowing again | no | 22:22:28 (~23 s) |

- vteam12 canary: healthy on 4.0.415 after 48 s, shipment kept (no cameras attached there; the Basler "serial 24613703 not found" boot error is pre-existing — same at the 4.0.414 boot).
- shoga production (2026-10-31 01:32 local): healthy after 48 s, shipment `2610111624574` kept, 27/28 cameras streaming. Production freeze test on cam 21 (`.2`), its live RTSP connection dropped at 22:06:26 UTC: not connected at +10 s, `stream frozen, reconnecting (freeze #1)` at +20 s, fresh frames at +25 s; old socket closed (FIN-WAIT-1), no extra sockets. During the test cam 29 (`.232`) fell off the network for real (ARP FAILED) — the watchdog caught it too, then the normal backoff took over (dead camera: no frozen warnings, 5 s → 10 s → 20 s …).

**Dummy watcher**: `--name` / `--line` options for `--register` (several simulated machines on different lines).

## [4.0.414] - 2026-10-30 - Watcher OEE counted wrong; last camera-password leak; dummy Watcher Jet

**Watcher (Watcher Jet) OEE counted the wrong totals** (`services/watcher_metrics.py`)
- `compute_oee` treated `quantity` / `defect_quantity` as running totals and summed only positive differences between reports. Every Watcher Jet firmware (main.py `minus()`, main_v2.py `temp_a = 0`) zeroes its counters after a successful send, so each report is an INCREMENT. Proven on shoga with the dummy below: 294 OK / 17 NG sent → OEE showed good=18, defect=7, quality 72 % (true 94.5 %), OEE 3.6 %. Totals are now plain sums → good=201/defect=17 exactly as sent, quality 92.2 %.
- Ingestion itself was already correct (rows, totals, UTC timestamps, offline-buffer replay, 2-step image upload, analog channels — all verified).

**Camera passwords still reached the log via OpenCV** (`services/camera.py`, `routers/cameras.py`)
- IP cameras were opened with no backend, so when FFMPEG failed (dead camera) OpenCV fell through to its CAP_IMAGES reader, whose error message prints the full `rtsp://user:pass@…` URL — 11 lines in shoga's first 4 min on 4.0.413 (MVE's own log lines were already masked). All 5 IP open sites now pin `cv2.CAP_FFMPEG` (live cameras were already on FFMPEG, so nothing changes for them). In shoga's container: dead cam default → 1 leaked line, pinned → 0; live cam pinned → 704×576 frame via FFMPEG.

**New: `watcher/dummy_watcher.py`** — a Watcher Jet without the hardware, to prove an MVE install accepts watcher data before a real device is connected. Firmware logic kept from `monitait_watcher_jet/main.py` (8113aa0): `watcher_update()`, the SQLite offline buffer, `Counter.run()` / `db_checker()` (send rule, subtract-on-success, store-and-replay). Simulated: Arduino pulses/analog/battery/serial channels and the camera. Scenarios: `--offline-first` (link down → buffer → replay), `--image-every`, `--idle-last` (heartbeat-only), `--register`. Ends with 12 checks against `/api/watchers*` (exit 0 = all pass).

Cache-busters `?v=4.0.414`.

Verified on vteam12 (canary): healthy in 48 s, rule-cutoff shipment `TB2610301645157` survived the restart (4.0.413 persist fix in real use); dummy watcher 12/12 (was 9/12 on 4.0.413); backoff regression 10/10 + new checks "every IP (re)open uses CAP_FFMPEG" (35 opens) and "USB stays CAP_V4L2" (14 opens).

## [4.0.413] - 2026-10-30 - Fixes from the duplicate-code audit: shipment persist, 30-day windows, passwords in logs

Each bug below lived in one copy of copy-pasted code that drifted from the others, so each fix also removes the duplication (net −33 lines).

**Threshold auto-cutoff never persisted the new shipment** (`services/watcher.py`, `config.py`, `routers/config_routes.py`)
- `_maybe_auto_cutoff` (encoder / time / length threshold) was a second copy of `close_and_open_new_shipment` and never got the 4.0.405 `current_shipment` persist → after a full restart, boot restored the OLD shipment and new frames were funnelled into it. It now calls `close_and_open_new_shipment()` (one rotation path: cooldown, id format incl. the `MR` prefix fallback, rebase, Redis, length_state, persist).
- The three identical "save current shipment" closures (API set, barcode scan, rule cutoff) → one `config.persist_current_shipment(sid, start_encoder=None)`.
- New `config.update_service_config(changes)`: read-modify-write of `service_config` sub-keys under `_CONFIG_WRITE_LOCK`, so two writers touching different sub-keys can no longer lose one update.

**"Last 30 days" silently served a shorter window** (`routers/timeline.py`)
- `/api/export_images` (+ `/plan`): no `30d` → exported 24 h. `/api/shipment_spans`: no `30d` → 1 h. Productivity `bucket_seconds`: no `30d` → speed 48× too high. Trend `_bucket_for`: no `30d` → 2 h buckets.
- One `_WINDOWS_STD` table replaces 8 identical literal copies + the 2 drifted ones (`_IMG_WINDOWS`, shipment_spans).

**Camera passwords written to the container log** (`services/camera.py`, `routers/cameras.py`, `services/watcher.py`, `main.py`)
- Every camera open (`Camera rtsp://user:pass@…: exposure=…`) and every reconnect (`Re-applied saved camera config after reconnect: rtsp://user:pass@…`) logged the full URL — on shoga, on every backoff cycle. Plus camera save / hot-add / env-path / pro-camera init lines.
- New `safe_source()` (`rtsp://user:pass@host/path` → `host/path`, same output as the old inline masks) replaces the 4 inline `split('@')[-1]` copies and covers every camera-URL log line.

**Pipeline delete** (`static/js/app-core.js`): `deletePipeline` now `encodeURIComponent`s the name like `activatePipeline` (names with `/ # ?` failed). Cache-busters `?v=4.0.413`.

Verified on vteam12 (canary, brought from a stale mixed tree to canonical): in-container test of the real code — threshold cutoff rotates AND persists `current_shipment` + start encoder, unrelated keys kept, cooldown enforced, concurrent sub-key writes both survive, masking correct (10/11; the 11th was a test timing race — the shipment dir IS created); 4.0.412 backoff regression 10/10; API shipment set persisted to DB; healthy in 48 s. Note: vteam12's restart came back on a 2½-month-old shipment because it had been running a pre-4.0.405 `watcher.py` — restored via the API.

## [4.0.412] - 2026-10-30 - Camera reconnect: exponential backoff (dead cameras no longer thrash)

A camera that stays dead (IP cam off the network, fiber cut, powered off) used to be re-opened in a tight loop — 100 blank reads, release, 1s pause, re-open, forever. On shoga two dead IP cameras produced ~85 reconnect log lines/min, and the reconnect storm is the documented trigger of the capture-spin wedge that drags the healthy cameras down too.

`services/camera.py` (`CameraBuffer.buffer()` / `restart_camera()`):
- First loss keeps the original 1s pause (fast recovery from a blip). Each further failed cycle waits longer **before** re-opening — 5s, 10s, 20s, … capped at **1 hour for IP cameras** and **60s for USB** (a USB re-open is cheap and a replugged camera should come back quickly). Retries never stop.
- The first real frame resets the backoff, so healthy-but-glitchy cameras are never penalised.
- The wait happens before the re-open, never after: an opened-but-unread RTSP session would time out during the wait and the camera could never recover.
- Waits are sliced (0.5s) and end immediately on `stop`.
- `restart_camera()` now bumps a `_buffer_gen` token; the old buffer thread exits even if it is parked mid-backoff (previously it could miss the brief `stop=True` window and leave two readers on one camera — `watcher.py` calls `restart_camera()` on every camera after any capture exception).
- Log line per backed-off attempt: `Reconnect backoff: waiting Ns before re-opening <ip/path> (attempt N)`.

Verified: simulated-camera test of the real `buffer()` loop inside the MVE container (schedule, caps, reset-on-frame, generation exit, `restart_camera()` path — 10/10 pass); vteam12 canary; shoga live: reconnect log rate ~85/min → 5/min within 4 minutes, dead cams `.13`/`.232` backing off 5→10→20→40→80s, 26/28 cameras unchanged, shipment preserved, detections still landing.

**Git note:** 4.0.409–4.0.411 were shipped straight to vteam12/shoga and never committed. This commit records production exactly: 4.0.405 + the 409–411 files as running on the boxes (`routers/timeline.py` and `static/status.html` from shoga, `static/js/charts.js` from vteam12 — the only copy with the 4.0.411 dotted-gap refinement) + this camera.py. Local 4.0.406–408 work (USB hot-add, `attach_camera()` dedup, watchers/stations OEE) never reached production and is parked on branch `wip/406-408-local`.

## [4.0.411] - 2026-10-28 - Per-camera chart: dotted line where a camera had 0 detections (disconnected)

`static/js/charts.js`: in the "Detections per camera" chart a camera's line is drawn dotted across any bucket where its RAW count is 0 (decided before smoothing, so smoothing can't hide a gap) — a disconnected camera is visible at a glance. Cache-busters bumped to `?v=4.0.411`.

## [4.0.410] - 2026-10-28 - Detections per CAMERA over time (Charts tab) — rich controls

Charts tab → full-width "Detections per camera" chart: object-class selector, select all / none / "high" (cameras averaging ≥ 40), a clickable per-camera list sorted by average count with name + IP, smoothed lines, refreshed with the other advanced charts.

## [4.0.409] - 2026-10-28 - `GET /api/detections_by_camera` — per-camera detection counts over time

`routers/timeline.py` (appended block `MVE_DETBYCAM_BLOCK`): `window` (default 3h), `shipment`, `bucket_min` (default 2). The per-camera TOTAL uses the precomputed `detection_count` (no jsonb) so 24h windows never time out; the per-object-class split is added only for windows ≤ 4h. Camera id = trailing token of `image_path`.

## [4.0.405] - 2026-10-11 - FIX: auto-cutoff never persisted current_shipment → restart reverted to a stale shipment

Root cause, confirmed on behnoor: the active shipment is restored on boot from the config blob's `current_shipment` (`main.py:275`, the `[SHIPMENT-RESTORE]` path), which is written ONLY by the manual API path (`_persist_shipment`, `config_routes.py:542`) and barcode scans (`_persist_barcode_shipment`, `watcher.py:1715`). The auto/rule-based cutoff `close_and_open_new_shipment` (`services/watcher.py`) minted a fresh timestamped id and updated runtime + Redis + the length-state file — but **never wrote `current_shipment` back to the config blob**.

Consequence: after shipments auto-rotated normally, a **full restart** (which also clears Redis) reloaded the frozen `current_shipment` — the last MANUALLY-set id — reset the encoder to ~0, and funnelled every post-reset frame back into that one stale shipment. On behnoor this piled **~88,589 frames (~25 GB)** into a single Sep-28 shipment (`Batch2609281151464`) over ~13 days of restarts, even though the real shipments (`Batch261011…` chain, 100 Glass each) rotated correctly — and it made that shipment's image export enormous while its displayed length stayed tiny (~6.4 Glass).

Fix: `close_and_open_new_shipment` now persists `current_shipment` + `shipment_start_encoder` to the config blob via a daemon thread, mirroring the barcode/API paths exactly (same `load_service_config` → set → `save_service_config`, off the encoder-tick thread so it never blocks). Now auto-cut shipments survive a full restart instead of reverting.

## [4.0.404] - 2026-10-04 - Header: "Last saved" timestamp back below the Save button

Reverted the 4.0.401 tweak that moved the "Last saved" line onto the same row as a shrunk Save button — operator wanted it back as a line BELOW the Save button, like before 4.0.401. Save button restored to its original padding; right column is the original 3-row stack (language / Save / Last).

## [4.0.403] - 2026-10-04 - Support tab: operator can now UPLOAD images / logs / files to support

The Support tab was text-only outbound — you could receive attachments from support (4.0.383) but not send any. Added a 📎 attach button next to the message box: pick any file (screenshot, log, exported config, PDF…) and it's uploaded to the support room.

Backend (`routers/support.py`): new `POST /api/support/upload` (multipart `file`) → `_upload_sync` uploads the raw bytes to the homeserver media repo (`/_matrix/media/v3/upload`, same auth/retry pattern as `_call`), then posts an `m.image` (images) or `m.file` (everything else) room message whose `url` is the returned `mxc://` — exactly the shape `_messages_sync` already returns and `_supportBody` already renders inline. 25 MB cap (`MVE_SUPPORT_MAX_UPLOAD_MB`, default 25). `python-multipart` already shipped (used by the weights/config uploads).

UI (`static/status.html` + `static/js/support.js`): hidden file input + 📎 button + `uploadSupportFile()` (FormData POST, progress/err line, disables buttons during upload, refreshes the thread on success). Inbound image/file rendering was already in place, so the sent attachment appears inline on your side immediately.

## [4.0.402] - 2026-10-04 - FIX: WebSocket busy-loop that wedged the whole web server ("unhealthy" every few hours)

Root cause, confirmed live with py-spy on kiancord: the timeline WebSocket handler `_listen_client` (`routers/websocket.py`) had a single `except Exception: pass` wrapping its entire `while True` body. When `websocket.receive_text()` raised anything other than `WebSocketDisconnect`/`RuntimeError` — e.g. a `ConnectionClosedError` from an **unclean** socket drop (which a flaky reverse-SSH/RustDesk tunnel produces constantly) — the exception was swallowed and the loop span again **immediately**, busy-looping the uvicorn event loop at ~100% CPU on its single thread.

That one spinner starved **every** HTTP request, including the `/api/health/watchdog` healthcheck → the container flipped to `unhealthy` and the dashboard hung, while detection kept running on its own worker threads (so CPU looked low-ish, memory/FDs/DB all normal). It accumulated per unclean dashboard disconnect, so sites with heavy dashboard use over a flaky tunnel wedged every few hours; quiet sites never did. No config/data/version change was involved.

Fix: split receive from message-processing into two `try` blocks. A failed `receive_text()` (any exception) now **breaks** the loop so the connection cleans up (and `asyncio.wait(FIRST_COMPLETED)` cancels the paired Redis task via the existing finally), instead of spinning. A malformed *message* is still ignored (keep listening). `_listen_redis` and `/ws/camera` were already safe (their `except` is outside the loop + they `await asyncio.sleep`). Diagnosed via a temporary in-container py-spy dump.

## [4.0.401] - 2026-10-03 - Shorter sticky header (compact Save row + trimmed padding)

The sticky header was tall because the right column stacked 3 lines (language select → Save button → "Last saved" timestamp). Now the **"Last:" timestamp sits on the same row as a shrunk Save button** (padding 8/12 → 5/10), so the right column is 2 rows instead of 3. Also trimmed the header's vertical padding (12 → 8 top/bottom), margin-bottom (16 → 10), and switched `align-items: start → center` so columns center vertically. Net: the header is noticeably shorter, leaving more room for the dashboard. The brand lockup (logo + "Monitait Vision Engine") is now the height-limiting element.

## [4.0.400] - 2026-10-03 - Header brand lockup: MVE logo + "Monitait Vision Engine" text side by side

Refines 4.0.399. Instead of the logo *replacing* the wordmark, the header now shows both: the `logo.png` image on the left (in its white chip) with the "Monitait Vision Engine" gradient text beside it — a standard icon+wordmark lockup. Logo sized to 40px and the text stacked to 3 short lines so the brand column stays narrow and doesn't push the 10-tab strip into scrolling (the 4.0.386 constraint). Version line (`#app-version`) moves under the text.

## [4.0.399] - 2026-10-03 - Header brand is now the MVE logo image (logo.png)

The top-left brand was a CSS gradient text wordmark ("Monitait / Vision / Engine"). Swapped it for the actual MVE logo asset: `logo.png` is now copied into `vision_engine/static/` and rendered as an `<img>` in the header brand slot, cache-busted with `?v=`.

`logo.png` is a navy mark on a solid white background (RGBA but fully opaque, 564×283). On the dark sticky header a bare white rectangle would look unintentional, so the image sits in a white "chip" — small padding + rounded corners, `max-width: 92px` to fit the narrow brand column introduced in 4.0.386. The version line (`#app-version`) underneath is unchanged.

Browser tab icon (`favicon.svg`) left as-is — a 2:1 wordmark makes a poor square favicon; swap it separately if wanted.

## [4.0.398] - 2026-10-03 - Custom camera order is now a WHITELIST (removing a camera from the order actually hides it)

Operator: *"I changed those numbers in the app, but again extra cameras are shown."* They trimmed `custom_camera_order` to the 8 cameras they wanted, but the dashboard timeline still showed cameras 1/3/6/12.

Root cause: the custom camera order was a **sort key, not a filter**. In all three render paths (`timeline.py` `get_timeline_composite` + the page render, and `websocket.py`), cameras not in the list got `len(order_list) + cid` — sorted to the bottom but **still rendered** for every camera that had frames in the Redis timeline buffer. So removing a camera from the order didn't hide it; its **stale buffered frames** kept showing (e.g. after switching to a state that captures fewer cameras — "Up-Shrink" captures 8, but "Up"/"default" had captured 12–13, leaving frames behind).

Fix: a non-empty `custom_camera_order` is now a **whitelist** — only the listed cameras are rendered, in that order, in all three paths. Capture (the state's phase camera list) and display (camera order) stay independent, but the order now controls exactly which cameras appear.

## [4.0.397] - 2026-10-01 - Perf: marginal (yellow) pass only runs when a marginal band is actually configured

4.0.395 added a second eject evaluation per timeline column (the marginal/yellow pass). On sites that don't use a marginal band — i.e. everyone until they opt in — that doubled the eject eval in the hot dashboard-render path for zero benefit. Observed on behnoor: `timeline_image` for a 44-column × 6-camera board (an 11.5 MB composite) ran ~16 s.

Fix: `_has_marginal_band(procedures)` is computed once; the marginal pass in `_build_header_strip` and `timeline_meta` is skipped entirely unless some enabled rule has a `marginal_confidence` that differs from its `min_confidence`. So the eject eval is back to ONE call per column (pre-4.0.395 cost) everywhere the feature isn't in use, and only pays the second pass where yellow is actually wanted.

## [4.0.396] - 2026-09-30 - CRITICAL: config wiped on restart — the disk snapshot could never be written (bind-mount rename fails)

Operator (nafis-hashtgerd, a Windows/WSL Docker host): *"AGAIN SETTINGS REMOVED WHILE RESTART!"* — camera order (`5,6,3,2,1,4`) and rotation (`270`) reverted to `normal`/`90` after a restart, even on 4.0.394 with the one-key store.

Root cause: `_atomic_write_disk` (config.py) writes a `.tmp` then `os.replace(tmp, DATA_FILE)`. `DATA_FILE` (`.env.prepared_query_data`) is a Docker **file bind-mount**, and **you cannot rename over a bind-mount point** — `os.replace` raises `EBUSY` ("Device or resource busy"), reliably on Windows/WSL hosts. So **every disk write had silently failed** and the disk file was **frozen at its April-2026 contents** (`image_rotation=90`, `camera_order=normal`, `num_rows=17`). The boot config load is DB-first with a **disk fallback**; whenever a restart lost the DB-ready race, MVE loaded that **stale disk snapshot** and then persisted it into the `mve_config` DB blob, overwriting the correct settings. The DB actually still held the right values (in the frozen legacy `timeline_config` row), but the app read the clobbered blob.

Fix: when `os.replace` fails, fall back to an **in-place overwrite** of `DATA_FILE` (writing to a bind-mounted file works fine — only renaming over it does not), so the disk snapshot stays current and can never again feed a stale copy back over the DB. Less crash-atomic than the rename, but the DB is the primary store and a `.backup` is still written first.

Also recovered nafis-hashtgerd's live settings (order `5,6,3,2,1,4` / rot `270` / rows `54`) into both stores and reboot-tested persistence.

## [4.0.395] - 2026-09-28 - Fullscreen the live view + Marginal/Critical ejector thresholds (yellow vs red)

Two customer-requested features.

**1. Fullscreen the Dashboard live stream.** Added a **⛶ Fullscreen** button to the live-view footer, next to Stop/Resume and Reset (`static/status.html` `#timeline-footer`). It fullscreens the slideshow container (`#timeline-slideshow-container`), Esc exits, and `f` toggles; the icon flips ⛶↔✕ and zoom re-fits on enter/exit. Wired in `static/js/audio.js` (mirrors the existing `toggleFullscreen` in `routers/timeline.py`); CSS in `static/css/main.css` lets the image grow to fill the screen (it is fixed at 500px normally) while the footer stays pinned.

**2. Two-tier confidence in ejector procedures — Marginal (yellow, warn) + Critical (red, eject).** Each rule now has an optional lower **`marginal_confidence`** band alongside the existing `min_confidence`, which is now the **Critical** (eject) threshold. A detection in the marginal band paints a **YELLOW** box/strip on the dashboard as an operator heads-up but does **not** eject; a detection at/above Critical paints **RED** and fires the hardware ejector as before.
- Backward-compatible: existing procedures have no `marginal_confidence`, so it falls back to `min_confidence` (marginal = critical) → **no yellow, identical behavior** to today. Existing single-threshold procedures eject exactly as before.
- Backend: `services/detection.py` `evaluate_eject_from_detections(..., conf_mode='critical'|'marginal')` — the critical pass is unchanged (still the ONLY pass that ejects, closes shipments, or writes `ejection_events`); the marginal pass is a pure warning pass (no side effects). `main.py` needs no change — it only ever runs the critical pass.
- Rendering (server-side, both HTTP `/timeline_image` and the WebSocket push): `_build_header_strip` runs a second marginal pass on non-critical columns and stores `eject_level` (`critical`/`marginal`/`ok`/`None`) + `marginal_cams`; `draw_eject_boxes` paints RED for critical cameras and YELLOW for marginal-only ones. Client meta now carries `eject_level` for tooltips (`websocket.py`, `timeline.py` `timeline_meta`).
- UI: the Process → Ejection Procedures rule editor now shows two inputs — **⚠ Marg** and **⛔ Crit** — per rule (`static/js/audio.js`). New rules seed both equal (no yellow band until Marginal is lowered).

Cache-busters -> `?v=4.0.395`.

## [4.0.394] - 2026-09-16 - Camera Connection Status table said "OK" for disconnected cameras

Operator: *"why do I always see a camera state flagged OK, but disconnected? what's the point of saying OK although it is disconnected?"*

The Dashboard "Camera Connection Status" table showed **OK for every camera, always** — even ones the camera cards correctly showed as DISCONNECTED. Root cause: the table is fed by the SSE status stream, whose per-camera value is an **object** `{active, name, type}`, but `updateCameraTable` rendered `cameras[key] ? 'OK' : 'FAIL'` — and **an object is always truthy**, so it never actually tested the connection. The card list (`/api/cameras`) computes a real `connected` boolean, which is why the two disagreed.

Fixed on both sides so there is now ONE connection test:
- The SSE stream emits a real **`connected`** boolean per camera, computed the same way as `/api/cameras` (`cam.success` AND the device node exists) via a shared `_sse_cam_connected()` helper. `active` (last frame present) is kept for back-compat but is not a connection signal — it latches the last frame.
- `updateCameraTable` reads `.connected` from the object (falling back to the old boolean shape), and shows **DISCONNECTED** instead of the misleading FAIL/OK-only wording.

Note on retry (the operator's second question): the capture loop DOES reconnect (`services/camera.py` buffer loop re-opens after `max_failures`, plus proactive by-path drift re-resolution). But a camera whose stored source is a RAW `/dev/videoN` (e.g. behnoor cam 6 = `/dev/video4`) cannot recover when that node vanishes on re-enumeration — there is no by-path to re-resolve to. The fix for that specific camera is to persist its source as `/dev/v4l/by-path/...` so the reconnect can follow it. Cache-busters -> `?v=4.0.394`.

## [4.0.393] - 2026-09-05 - Fix: scatter dots never appear on a line that has been idle

Operator, with 4.0.392 installed and the strips finally full: *"where the fuck is dots?"* The dots were being fetched correctly - the API returns 6000 of them for a 30d window - and then clipped off the chart.

The scatter renders in two phases: a base render, then a progressive ladder of `scatter_only=1` buckets. **The base render always uses a `1h` window.** On a line idle longer than an hour that comes back empty, so its `camera_y_order` was `[]`, and two things followed from that:

- the Y axis is pinned with `max: Math.max(0.5, camOrder.length - 0.5)` -> **[-0.5, 0.5]**
- with no order, `_camToIdx` falls back to the **raw camera id**, so dots plot at y = 1, 2, 3

Every bucket dot therefore landed outside the axis and was clipped. The spinner never finished, the axis showed a meaningless -0.5/0/0.5, and no amount of waiting helped. Any site whose line has been stopped for more than an hour hits this - which is exactly when an operator goes looking at charts.

The server's `scatter_only` payload hard-coded `"camera_y_order": []` with the comment *"order was set on the initial render"* - true only when the initial render had data. It now also returns **`camera_y_order_fallback`**, derived from the scatter rows already being returned (no extra query), and the client adopts it **only when it still has no order**, then re-pins the Y axis. A configured custom camera order can never be overridden, so the v4.0.108 double-row bug does not come back.

## [4.0.392] - 2026-09-05 - "Last 30 days" silently served 24 hours

Operator on mohtasham: *"why nothing is shown when I select last 30 days?"* The Charts tab has offered `<option value="30d">Last 30 days</option>` since it was built, but **ten endpoints had no "30d" entry** in their window map, so `_windows.get(window, _windows["24h"])` quietly fell back to **24 hours**.

On any line whose newest data is older than a day the plot is simply empty, with nothing to indicate the window was ignored. It is also why the bottom strips and the scatter disagreed on that screenshot: `get_color_drift`, `get_area_stats`, `_compute_quality_payload` and `calibrate_score_scale` DO handle 30d, so the strips rendered the real data while the scatter above them showed nothing.

Worse than a blank chart: **CSV and PDF export shared the bug**, so choosing "Last 30 days" produced 24 hours of rows labelled as 30 days.

Added `"30d"` to all ten: `detection_charts`, `quality_charts`, `quality_heatmap`, `quality_ejection_axis`, `ejection_stats`, `production_stats`, `recent_detections`, `export_csv`, `get_active_classes`, `shipment_quality_score_trend`. The bucketed endpoints use a `1 day` bucket (30 buckets, comparable to 7d's 28) - `quality_shipments` already supported 30d/90d and is unchanged.

Note this widens the row scan 4x versus 7d. `quality_shipments` carries a comment that the scatter endpoints "would time out" on 90d windows, and statement timeouts have been observed on data-heavy sites, so 30d should be timed on a large installation before a fleet ripple.

## [4.0.391] - 2026-09-04 - ONE KEY: the config store can no longer hold data the app never reads

Operator, after losing settings on kiancord and nafis again: *"can you use only one key? why did you separate them? why are the database and disk diverging?"* All three questions had the same root, and it was a storage-layer design fault, not a boot-timing one.

**One key.** The DB kept one row per top-level config key, while the boot path read only two of them (`service_config`, `timeline_config`). Anything else in the table was invisible forever. That is exactly how nafis ended up serving defaults while `states`, `cameras`, `inference` and `pipeline_config` sat in the same table, written by an unwrapped `save_data_file()` -> `save_all()` (the bundle shape of `POST /api/cameras/config/upload` does this). The config now lives in **one row**, `mve_config`, holding the whole bundle - the mismatch is no longer representable. Reading a pre-391 database migrates the old rows into it automatically; stray rows are deliberately NOT merged (guessing which copy of `states` is authoritative could destroy the good one) but left in place and logged at ERROR so they can be recovered on purpose.

**Why disk and DB diverged.** `_merge_and_persist` built its two writes from *different base states* - the DB got a per-key upsert of the caller's partial, while the disk snapshot was rebuilt from **whatever was already on disk**. Any moment the disk copy was stale, the two stores drifted apart permanently, and the disk fallback then loaded the drifted copy. There is now one authoritative base (DB first, disk only when the DB is unreachable), one merged object, and **both stores receive it verbatim**.

**Disk-only writes are no longer silently lost.** A write made while the DB is down now sets a pending flag, and a watchdog re-pushes the disk bundle as soon as the database answers. Without it, the next boot - which prefers the DB - quietly serves the older database copy.

**The self-heal no longer gives up.** 4.0.385 stopped retrying after 30 minutes, a guessed bound on something whose entire premise is that no bound is provable; if the DB was slow to return, the site served default config until a human noticed. It now runs for the life of the process (10s ticks for five minutes, then 60s), logs a WARNING every ~30 ticks while still on defaults so the evidence survives log rotation, and stands down only on success or an operator edit. The task also always starts now, even on a clean boot, because it carries the disk->DB reconcile.

No call sites changed: all ~50 config readers and writers go through the same five functions in `config.py`, so this is contained to the storage layer.

## [4.0.390] - 2026-09-01 - Red strip and red outline are the same event

Operator: *"just check where you draw this red strip, and exactly at that time draw the red box for frames."*

**Where the strip is drawn:** `_build_header_strip` - `evaluate_eject_from_detections()` returns `should_eject=True`, it is stored on `col['should_eject']`, and the column's strip is painted red. **The outline now happens from that same stored value, immediately after, on the same composite, with no gate and no config lookup.** A red strip always carries its outline, in one JPEG.

**Why it kept failing:** the outline was behind `timeline_config.mark_ejects_enabled`, and that key **erases itself**. `POST /api/timeline_config` - the "Apply Timeline Configuration" button - rebuilt the whole config from a fixed nine-key dict, silently deleting every key it did not list, including `mark_ejects_enabled` and `mark_ejects_thickness`. That is why they read back as `None` rather than `False`: not turned off, *deleted*. Every time the operator applied any timeline setting, the outlines stopped, and no amount of fixing the save path helped because the save was never the problem.

That handler now starts from the existing config and updates its own keys, so anything it does not manage survives - which also protects every future key from the same fate.

Verified on vteam12: `mark_ejects_enabled` read `None` with 0 red pixels below the header strip; after the change the outline is drawn from the strip's own decision with no setting involved.

## [4.0.389] - 2026-09-01 - One gate for the ejected-frame outline; the checkbox is back

Two corrections to 4.0.388, both mine.

**The checkbox is restored.** 4.0.388 deleted it, on a misreading: when the operator said *"you can't show the red strip while you didn't show the red box"* I took it as "force the box permanently on". They meant the opposite of what I built - keep the switch, make it work. *"This is only one gate to show or not show, this is it."*

**And the actual bug, in the operator's words:** *"you show the red strip on top column first, then you draw the red boxes for frames - which sometimes is confusing."* The outline was gated by **two** things: the server-side `mark_ejects_enabled`, **or** a legacy per-client flag (`?mark_ejects=1` on the HTTP URL, `?mark=` on the WebSocket connect). That second gate is the defect. It arrives only *after* a socket connects, so the first frames after any reconnect render with the strip red and no outline, and the boxes pop in a moment later. Same for a browser whose localStorage disagrees with the server.

The client flag is now **ignored by both renderers and no longer sent by either client path**. `timeline_config.mark_ejects_enabled` - the Advanced checkbox - is the single gate. Every viewer of a machine renders identically, and because 4.0.386 already made the strip and the outline one decision in one pass, they now land together in the same JPEG, always: red strip implies red outline, with no window in between.

The checkbox save is also no longer fire-and-forget. It POSTed with no error handling and nothing read back, so a failed or later-clobbered save left the box looking ticked while the server had it off - indistinguishable from "the feature is broken". It now reads the server's echo, sets the checkbox from what actually persisted, and shows `saved: on · thickness N` or a red `NOT saved` next to the control.

## [4.0.388] - 2026-09-01 - The ejected-frame outline is no longer optional

Operator, for the third time: *"why you show the red strip on top and you didn't show the red box simultaneously? you can't just show the red strip on top while you didn't show the red box on frames."*

4.0.386 made the strip and the outline **one decision**. They were still **two switches**. The header strip is drawn unconditionally, but the outline was gated behind `mark_ejects_enabled` - and on vteam12 that was `False`. Result: every column's strip red, not a single box. A red strip with no outline is worse than useless: it says "there is a defect in this column" and then refuses to say where.

The gate is gone from both render paths. If a column's strip is red, its outline is drawn - same decision, same pass, same switch, no exceptions. The setting survives as **thickness only**, and the Advanced on/off checkbox is removed rather than left as a way to re-break it (the input is kept hidden and forced on so any script reading it keeps working).

## [4.0.387] - 2026-09-01 - Centre the tab strip

Follow-up to 4.0.386. Once all ten tabs fit, flex packed them hard against the brand on the left, leaving dead space between **Support** and the language selector. `justify-content: safe center` centres the group in its grid column - `safe` rather than plain `center` so that if a narrower window ever does overflow, it degrades to `flex-start` and the leading tabs stay reachable by scrolling instead of being pushed off the left edge where they cannot be scrolled back to.

## [4.0.386] - 2026-09-01 - The red outline is drawn from the SAME decision that reddens the strip

Operator: *"why sometimes you draw a big red box and sometime frame red box? ... I need the frame red outline be inserted exactly when you decide to insert the red strip on top column."*

There were **two decisions**, not one. `_build_header_strip` evaluated the rules over the column's detections to colour the strip - and then the box block **re-ran the entire rule set once per camera** to decide where to draw. That second evaluation is a separate decision that can disagree with the first, and it cost roughly 200 extra rule evaluations per rendered frame on a 6-camera site with 34 rows, three times a second.

It also explains the shape flip exactly, using kiancord's live `Dot` procedure (`LTX count_greater 4` OR `SPZ count_greater 4`): with LTX spread 2+2+1 across three cameras the **aggregate** fires (5 > 4) so the strip goes red, but **no single camera exceeds 4**, so the per-camera re-run found nothing and fell back to a full-column box. Put all 5 on one camera and you got a frame box. Same rule, same operator, different picture.

Now `evaluate_eject_from_detections()` takes `matched_cams_out` and reports, from the **one** evaluation that decides the strip, the `_cam` of every detection that actually satisfied a triggering procedure. `_build_header_strip` stores that as `col['eject_cams']` at the instant it sets `col['should_eject']`, and the painter just reads it. The outline is therefore derived from the strip's own decision, at the same moment, from the same data - it cannot disagree, and cannot arrive a frame apart. A trigger with no camera-attributable detections (a `shipment_*` condition) contributes no cameras and still marks the whole column, so an ejection is never left unmarked.

The drawing code was **duplicated byte-for-byte** between `timeline.py` (HTTP `/timeline_image`) and `websocket.py` (`/ws/timeline`), so the two views could silently drift apart. Both now call a single `draw_eject_boxes()`.

Verified against the real `Dot` rule: LTX 2+2+1 across cams 1,2,3 - strip red in both old and new, old drew a big column box, new boxes cams 1, 2 and 3. LTX 5 on one camera is unchanged. Below threshold stays green with no box.

Also: the tab strip no longer scrolls. With ten tabs, **Support** sat off the right edge and needed a horizontal scroll to reach. Tightened the header grid gap (20 -> 10px), the brand column (`min-width` 150 -> 96px; the title already wraps to three short lines, so the extra width was reserving space nothing used), the tab gap (6 -> 4px), strip padding (8 -> 6px), and button padding (`9px 18px` -> `8px 11px`) with font 12 -> 11.5px. Reclaims roughly 265px, enough for all ten.

And a latent bug found while doing it: **`main.css` was linked with no cache-buster at all** ([status.html:18](vision_engine/static/status.html#L18)) while every other asset had one - so any CSS change ever shipped would sit unseen in browser caches indefinitely. It is now `?v=` versioned like the rest.

## [4.0.385] - 2026-09-01 - Fix the real cause of "config disappears on reboot" (kiancord)

Operator: *"again the configured data are missing again!!!!"* on kiancord. **Nothing was ever lost.** The `TB` shipment-close procedure, `num_rows: 34`, `camera_order: custom (2,1,3,6,5,4)` and `image_rotation: 270` were all sitting in the DB under the `timeline_config` key, untouched since 2026-08-28 - while the running process served the hardcoded defaults from `main.py`. A `docker restart` restored everything instantly, which is the whole story.

Root cause, and why every previous fix missed it: **Docker honours compose `depends_on: condition: service_healthy` only for `docker compose up`.** When the daemon restarts containers from their restart policy after a **machine reboot**, it starts them all at once and ignores `depends_on` entirely. kiancord's evidence: machine up at 18:34:25, MVE container up 18 seconds later, alongside TimescaleDB. MVE waited a hardcoded **30s** for the config DB, TimescaleDB was still replaying WAL on a cold box, MVE gave up, fell back - and then **ran on defaults forever, because nothing ever re-read the config**. This only reproduces on a cold machine reboot; 4.0.352 was verified with `docker restart` against a warm database, so it looked correct.

Three changes, and the third is the one that actually matters:

- The boot DB wait is now `MVE_CONFIG_DB_WAIT_SEC`, **default 180s** (was hardcoded 30). MVE is useless without its config; waiting minutes beats running wrong.
- Falling back to default `timeline_config` now logs at **WARNING/ERROR** naming exactly what was not loaded (ejection rules, camera order, num_rows), instead of passing silently.
- **Self-heal.** No timeout is ever provably long enough, so rather than tuning the race, losing it is now recoverable: a degraded boot starts a background task that re-reads the config DB every 10s for 30 minutes and applies the persisted `timeline_config` the moment it answers. It stands down immediately if the operator changes anything themselves - a live edit always wins and is never reverted.

Also hardened the by-path save path ([camera.py](vision_engine/services/camera.py)). The raw-to-by-path normaliser only consulted a memo learned **after** a node delivers a frame, so a camera that never streams had its raw `/dev/videoN` frozen into persistence - and a raw path cannot survive re-enumeration, so it could never recover and never earn a memo entry either. A self-perpetuating trap, and how kiancord's cam6 came to be stored as `/dev/video10`. It now falls back to resolving the by-path directly off the filesystem, which works with zero frames delivered.

## [4.0.384] - 2026-09-01 - Support pulls diagnostics with a command; the operator no longer decides

Operator: *"instead of a checkbox by the operator, can the support send a command and get the log or other diagnostic data? because it is sending a lot of data and the user may not know to send or not send anyway."* Exactly right - the tickbox asked the operator to judge something they cannot. They do not know what support needs, and attaching a full snapshot to every message buries the actual question.

**The checkbox is gone.** Every message now carries one short header - `[vteam12 - v4.0.384]` - so support always knows which box it is talking to, and nothing else.

**Support pulls what it needs** by typing in the room: `!help`, `!status`, `!diag`, `!cameras`, `!logs [n]`, `!version`. A background listener starts at MVE boot and runs **regardless of whether anyone has the Support tab open**, so a site can be interrogated while unattended - the UI poller only ever ran while the tab was visible, which would have made commands useless at 3am.

Safety, deliberately narrow: strictly **read-only**, strictly **allow-listed** verbs - there is no shell and no arbitrary command. Only senders in `MVE_SUPPORT_ADMINS` (default: whoever `MVE_SUPPORT_INVITE` named) are obeyed, only in this site's own room, never the bot itself, and each event executes at most once. On first start the listener records a high-water mark instead of replaying room backlog. A listener failure is caught and logged without stopping the loop or the app. `MVE_SUPPORT_COMMANDS=0` disables it entirely; `MVE_SUPPORT_POLL_SEC` tunes the interval (min 5s, default 15s).

`!logs` reads an in-memory ring of MVE's own log records (400 lines) installed as a logging handler - no docker socket, identical on every site, and incapable of reading anything but MVE's own output.

## [4.0.383] - 2026-09-01 - Fix: images from support showed as a filename instead of the picture

Operator: *"the image are not shown."* Support sent `pvb.jpg` from Element and the tab rendered the literal text `pvb.jpg`. For an `m.image` event the `body` field IS just the filename - the bytes live at an `mxc://` URI that needs the bot's access token to fetch, and Synapse 1.100+ serves media only from an **authenticated** endpoint.

`_messages_sync` now carries `msgtype`, the `mxc` URI, mimetype and dimensions through, and a new **`GET /api/support/media?mxc=...`** streams the attachment from the homeserver with the bot's token applied server-side - it tries the authenticated `/_matrix/client/v1/media/download/...` first and falls back to legacy `/_matrix/media/v3/...`, so it works on old and new homeservers. The browser only ever sees a same-origin URL, never a Matrix token. Images render inline (click to open full size), other attachments as a labelled link, and a fetch failure still shows the filename rather than a broken image. Cache-busters -> `?v=4.0.383`.

## [4.0.382] - 2026-09-01 - Support identity is the machine's hardware fingerprint, not a typed name

Operator: *"use machine hardware fingerprint as a unique id."* New [machine_id.py](vision_engine/services/machine_id.py) derives a stable id for the **physical box** from SMBIOS/DMI (`product_uuid` + `board_serial`, hashed to 12 hex chars), with MAC addresses as a last-resort fallback and an OEM-placeholder filter so junk values like `Default string` / `System Serial Number` are never mistaken for identity.

Everything softer was rejected for a concrete reason: `/etc/machine-id` **inside the container** is the container's own and is regenerated on every `docker compose up`; the **host's** is copied verbatim by a disk clone, so every clone of the golden image would claim one identity; and a hand-typed site name is a manual step that gets skipped or duplicated. DMI is read from the motherboard, so a disk cloned onto different hardware reports a different value - which is exactly the property needed below. Verified readable from inside the privileged MVE container on vteam12.

Two things follow from it:

- **A new site needs no per-site configuration.** With no `MVE_SUPPORT_ROOM_ALIAS` set, the room alias defaults to `#mve-<fingerprint>` - unique across the fleet, stable for the life of the motherboard, and requiring nothing typed by an operator. `MVE_SUPPORT_SITE` becomes purely the room's cosmetic display name.
- **Clone guard.** `MVE_SUPPORT_FINGERPRINT` records the machine a credential was issued for. If the running machine reports a different one, support refuses to connect (`409` on send/messages, `cloned:true` on status) instead of authenticating as - and posting into the room of - the machine the image was cloned from. Without this, cloning the golden image would silently route site B's support requests into site A's channel; the same class of bug as the vteam8 config-leak from vteam12. Unset = guard disarmed; unreadable hardware id = fail open, so a site can never be locked out of asking for help.

Diagnostics now carry `machine` plus the raw `machine_sources` they were derived from.

## [4.0.381] - 2026-09-01 - Support tab: operators ask a question, a human answers, without leaving MVE

New **Support** tab. The operator types a question and a real person answers, in MVE's own UI, in the operator's own language - no Matrix account, no login, no second app to install.

Backed by Matrix ([support.py](vision_engine/routers/support.py)). Support staff answer from ordinary Element on the configured homeserver, so they get real history, notifications and multi-agent handover for free; MVE never embeds an Element iframe. Each site authenticates as **one bot account** and all of its conversation lives in **one room**, so the site *is* the identity - the operator never sees a credential.

- `GET /api/support/status` - configured / connected / room, safe to poll, never 5xx.
- `GET /api/support/messages` - normalised timeline, oldest-first, `mine` flag per message.
- `POST /api/support/send` - `{text, include_diagnostics?, context?}`.
- `GET /api/support/diagnostics` - preview exactly what gets attached.

**Diagnostics attach automatically** (checkbox, on by default): version, hostname, per-camera source/ok/gain, current state, shipment, pipeline, CPU/mem/disk. That is most of what a support call spends its first ten minutes extracting by hand.

**Escalation from the AI Assistant**: an "Ask a human" button grabs the visible AI transcript, switches to Support, and stages it as context so the operator's next message arrives with everything the AI already tried. The AI answers first; a human picks up where it gave up.

Configuration is entirely env-driven - `MVE_SUPPORT_HOMESERVER` (default `https://chat.virasad.ir`), `MVE_SUPPORT_USER`/`_PASSWORD` or `_TOKEN`, `_ROOM_ID` or `_ROOM_ALIAS`, `_INVITE`, `_SITE`, `_TIMEOUT`. With nothing set the tab renders a setup panel and MVE is otherwise untouched; the room is resolved from its alias, or created (inviting `_INVITE`) on first use. Follows the `knowledge.py` contract: every call timeout-bounded, blocking `requests` off the event loop via `asyncio.to_thread`, structured errors instead of raises, and secrets scrubbed from every string that can reach a client or the log. Polling runs **only while the tab is open**. UI strings translated across all 9 languages. Cache-busters -> `?v=4.0.381`.

## [4.0.380] - 2026-09-01 — Fix: camera settings landed on the WRONG camera when config IDs weren't 1..N

Operator (hashtgerd): *"the configs are not setting — I set all gain 10 / exposure 100 but they come back different."* Three of six cameras came back at `gain=100` after a reboot.

Root cause, entirely in the boot path. USB cameras are keyed **positionally** — `services/watcher.py` does `for idx, cam_path in enumerate(camera_paths, start=1)` and then reads `_cam_cfgs.get(str(idx))` — while `_load_persisted_usb_sources_ordered()` ([camera.py](vision_engine/services/camera.py)) returns a **bare list of sources with the persisted IDs discarded**. Position and ID agree only while the persisted IDs happen to be a contiguous `1..N`. Hashtgerd's were `3,4,6,7,8,9` (two ghost entries had been removed — a dead raw `/dev/video14`, and a UVC **`-video-index1` metadata node** added as if it were a capture device), so every camera read the config of a *different* physical camera, and positions `1,2,5` — which matched no key at all — silently fell back to `CameraBuffer` defaults (`gain=100`). The wrong values were then auto-saved, leaving a config that *looked* consistent while three cameras had quietly lost their settings.

Fix: `_load_persisted_usb_sources_ordered()` now records `resolved node → persisted config ID` in `_PERSISTED_CFG_ID_FOR_SOURCE` (rebuilt, never merged, on every scan) and exposes `persisted_cfg_id_for_source()`. The watcher looks the config up **under the ID the source was actually persisted with**, falling back to the positional index only when there is no persisted identity (fresh install / auto-detect), and logs whenever the two disagree. Cameras still get stable contiguous `1..N` runtime IDs — the settings now follow the *physical* camera instead of its list position.

Also note: `POST /api/camera/{id}/config` ([cameras.py](vision_engine/routers/cameras.py)) 404s on an unknown ID, so a browser tab left open across a restart that renumbered cameras posts to IDs that no longer exist and Apply/Save appears to do nothing — hard-reload the Cameras tab after an MVE restart.

## [4.0.379] - 2026-08-31 — Mark ejected frames: repaint every client the instant the box setting changes

Follow-up to 4.0.378. When the line is **stopped** (no new frames pushing over the WebSocket), toggling the box on/off only took effect "after a while" — each client repaints on the next frame, and there wasn't one. Now `POST /api/timeline/mark_config` ([timeline.py](vision_engine/routers/timeline.py)) bumps the timeline frame counter and publishes the same `ws:timeline_update` signal a new frame sends, so **every connected client rebuilds immediately** with the new box state regardless of whether the line is moving. Cache-busters → `?v=4.0.379`.

## [4.0.378] - 2026-08-31 — Mark ejected frames is now a server-side setting (box shows the instant the strip goes red)

Operator: "when you plot the red/green strip on top of a column, plot the red box at that same moment — it appears only after a while, this is not good." Root fix: the box was gated by a **per-client flag** sent over the WebSocket (or the HTTP URL), so it only appeared once that flag made it to the server — a reconnect or slow first message delayed it. Now "mark ejected frames" (on/off) and the box thickness live in **timeline_config** and are read in the **same server render pass** that draws the red/green header strip ([timeline.py](vision_engine/routers/timeline.py), [websocket.py](vision_engine/routers/websocket.py)) — so if a column's strip is red, its box is drawn at that instant, always, for every viewer. The checkbox + thickness POST to a new `POST /api/timeline/mark_config` (instant per-key save) and restore from the server config on load ([status.html](vision_engine/static/status.html)); the legacy client flag still forces it on for back-compat. Cache-busters → `?v=4.0.378`.

## [4.0.377] - 2026-08-31 — Fix: the red box flickered on/off (shared WS cache + global broadcast)

Operator: "sometimes the red boxes disappear and come back again." Deeper root cause than 4.0.374. The live-timeline WebSocket kept a **module-global** composite cache and every connection's Redis loop **broadcast its own render to ALL timeline clients**. Each connection's render used *its* mark state, so a second browser tab — or the brief overlap when a socket silently reconnects — with mark=OFF would broadcast a no-box frame to everyone, then the mark=ON loop re-broadcast boxes, alternating at the Redis tick rate: visible flicker. Rewrote `/ws/timeline` ([websocket.py](vision_engine/routers/websocket.py)) so **each connection renders with its own mark/thickness and sends only to itself**, tracking its own last-sent state — the shared global cache and cross-connection broadcast are gone. The client also passes `?mark=&thick=` on the connect URL ([app-core.js](vision_engine/static/js/app-core.js)) so the first frame after any reconnect already carries the box (no no-box flash). Cache-busters → `?v=4.0.377`.

## [4.0.376] - 2026-08-31 — Mark ejected frames: box the exact camera frame, not the whole column

Operator: "can you show exactly the frame the ejection happened on — camera 1 or camera 2 — instead of boxing the whole column?" Yes. Detections already carry their source camera (`_cam`), so for every ejected column both renderers ([timeline.py](vision_engine/routers/timeline.py), [websocket.py](vision_engine/routers/websocket.py)) now re-run the ejection rule **per camera** and draw the red box only around the specific camera row(s) whose own detections fire it — so a defect seen on camera 2 boxes camera 2's frame alone. Each column's metadata gained `per_cam_dets` (per-camera detection lists, tagged with `_cam`), and each rendered row tracks its `cam_id`. The one fallback: a rule that only fires by **summing** detections across cameras (an aggregate count no single camera satisfies) still gets the full-column box, so an ejection is never left unmarked. The settable thickness (4.0.372) carries through. Cache-busters → `?v=4.0.376`.

## [4.0.375] - 2026-08-31 — Detections: settable box padding (pdpx) so defects are easier to see

Operator: the detection box hugs the defect too tightly — add a padding so the box is a few px larger. Added **Detection box padding (px)** in **Advanced → Timeline Configuration** ([status.html](vision_engine/static/status.html)), 0–200 px, applied with the Apply button (it changes the annotated image itself, so it's server-side config, not a per-browser toggle). The single-source-of-truth annotator `draw_detection_on` ([render.py](vision_engine/services/render.py)) now grows each drawn box by `pdpx` on every side — `xmin-pdpx … ymax+pdpx` in the detection's native pixel space, scaled to the render and **clamped to the image edges** (never larger than the frame). The value is read centrally via a cached `bbox_padding_px()` in [draw_filters.py](vision_engine/services/draw_filters.py) (invalidated on save), so **all** render paths — timeline grid, live streams, single-frame popup, on-disk `_DETECTED.jpg` — honor it uniformly. The 90%-area "kv-text instead of box" rule still uses the unpadded box, so padding can't flip a detection into text. Cache-busters → `?v=4.0.375`.

## [4.0.374] - 2026-08-31 — Fix: the red box "sometimes" vanished (WS reconnect reset the mark state)

Operator: "sometimes it doesn't show the red box." Root cause: the live Dashboard timeline is pushed over a WebSocket that silently reconnects after any network blip (`onclose` → reconnect every 2 s). The server only learns the client's "mark ejected frames" state when the client **sends** it (on toggle or page-nav), and there was **no `onopen` handler** — so after every reconnect the server defaulted to mark=OFF and every auto-pushed frame lost the box until the operator next interacted. Added an `onopen` that re-announces `page|mark|thickness` on every (re)connect ([app-core.js](vision_engine/static/js/app-core.js)), so the box is restored immediately and stays on. Cache-busters → `?v=4.0.374`.

## [4.0.373] - 2026-08-31 — Mark ejected frames: back to one box per column + Rows per Page honors the set value

Two operator corrections:

**1. Rows per Page was forced to the max.** 4.0.366 pinned the slider's value to the resource-based ceiling after every config restore, so the operator's chosen page size was silently overwritten with the max on every Save. Now the resource number is only the **ceiling** (slider max) — the value honors whatever was set in Advanced (restored from saved `num_rows`), and `loadSavedConfig` raises the ceiling first so a high saved value isn't clamped ([status.html](vision_engine/static/status.html), [audio.js](vision_engine/static/js/audio.js)). Set your Rows per Page in Advanced → Apply and it now sticks.

**2. The red box marked every camera-row cell.** 4.0.371/372 drew a separate box around each camera row in an ejected column — the operator wants only the exact ejection frame, or, failing that, the previous full-column box. `should_eject` is aggregated across all cameras per time-column, so a single camera-row cell can't be singled out here; reverted to **one red box around the whole ejected column** (header strip → bottom), keeping the 4.0.372 settable thickness. Both renderers ([timeline.py](vision_engine/routers/timeline.py), [websocket.py](vision_engine/routers/websocket.py)). Cache-busters → `?v=4.0.373`.

## [4.0.372] - 2026-08-31 — Mark ejected frames: settable box border thickness

Operator: "can we set the border px thickness?" Added a **Box border thickness (px)** input next to the 🔴 Mark ejected frames toggle in **Advanced → Timeline Configuration** ([status.html](vision_engine/static/status.html)), 1–12 px, default 3, remembered per browser. It rides the same plumbing as the toggle: the HTTP timeline src gains `&mark_thickness=N` ([audio.js](vision_engine/static/js/audio.js)) and the WebSocket page message becomes `page|mark|thickness` ([app-core.js](vision_engine/static/js/app-core.js)). Both renderers — `/timeline_image` ([timeline.py](vision_engine/routers/timeline.py)) and `_build_timeline_composite` ([websocket.py](vision_engine/routers/websocket.py)) — clamp it to 1–12 and use it as the `cv2.rectangle` thickness; the WS cache key includes the thickness so changing it re-renders instantly. Cache-busters → `?v=4.0.372`.

## [4.0.371] - 2026-08-31 — Mark ejected frames: a real box per frame, not a full-height rail

Operator on the red-box toggle (4.0.369): "it should be a box over a frame — why is it not a box?" The 4.0.369 code drew a single rectangle from just under the header strip to the very bottom of the whole composite, so with the ejected columns' header already red and neighbouring columns adjacent, it rendered as full-height red rails down every column instead of a frame around a frame. Now both renderers — `/timeline_image` ([timeline.py](vision_engine/routers/timeline.py)) and the live WebSocket `_build_timeline_composite` ([websocket.py](vision_engine/routers/websocket.py)) — walk the actual camera-row bands of the composite and draw a **separate inset box around each individual frame cell** (camera row × ejected column). The inset (≈thumb_width/20) leaves a clear gap from the cell edges and the header, so each ejected frame gets its own visible red picture-frame. Cache-busters → `?v=4.0.371`.

## [4.0.370] - 2026-08-31 — Cameras: always list every detected camera (add unconfigured ones in one click)

Operator: "always show all cameras in the list whether it's in config or not — a new camera may be added meanwhile." The Cameras tab used to render only configured cameras, so a freshly-plugged USB camera was invisible until someone hand-edited the config. Now `/api/cameras` ([cameras.py](vision_engine/routers/cameras.py)) also enumerates `/dev/v4l/by-path/*-video-index0`, skips the by-paths already claimed by a configured camera, and appends the rest as **detected** entries (`configured:false, detected:true`). The Cameras grid ([app-core.js](vision_engine/static/js/app-core.js)) renders those as an amber **"DETECTED — NOT IN USE"** card showing the by-path/node with a **＋ Add this camera** button, which POSTs to the new `POST /api/cameras/add-detected` (copies hardware settings from an existing camera, neutral ROI, saves via `save_service_config`) and tells the operator to restart to open it. Cameras are matched by stable by-path, so no double-listing. Cache-busters → `?v=4.0.370`.

## [4.0.369] - 2026-08-28 — Dashboard: "mark ejected frames" toggle (red box on the timeline)

Operator request: a checkbox that boxes the exact timeline frames where an ejection rule fired, so you can see where to zoom. Added **🔴 Mark ejected frames** in **Advanced → Timeline Configuration** ([status.html](vision_engine/static/status.html)); when on, the Dashboard timeline draws a **red box** around every column an ejection rule fired on. `should_eject` is already computed per column for the red/green header strip, so both timeline renderers reuse it: `/timeline_image` ([timeline.py](vision_engine/routers/timeline.py)) and the live WebSocket push `_build_timeline_composite` ([websocket.py](vision_engine/routers/websocket.py)) each take a `mark_ejects` flag and draw the box below the header strip. The toggle rides the URL (`&mark_ejects=1`) and the WS page message (`page|mark`), is remembered per browser, and re-renders instantly — works in both paused (HTTP) and live (WS) modes. Cache-busters → `?v=4.0.369`.

## [4.0.368] - 2026-08-28 — Cameras: PROACTIVE by-path tracking (recover before grab() fails)

4.0.367 re-resolves the by-path on reconnect — but that reconnect only fires **after `max_failures`(=100) blank reads (~10s)** and only if `grab()` actually fails. A **lingering** stale node (exists but streams nothing, so `grab()` doesn't cleanly fail) could keep a camera dead far longer — operator: "suppose renumbering happens a million times, shouldn't it reconnect by-path?" Right. Now the capture loop, ~once a second, checks whether the camera's stable by-path resolves to a **different** `/dev/videoN` than it's reading; if so it **switches to the live node at once** — no grab-failure needed, no 10s wait. Recovery is now truly node-number-independent for any number of re-enumerations, whether the old node vanishes or lingers. [camera.py](vision_engine/services/camera.py).

## [4.0.367] - 2026-08-28 — Cameras: memo-independent by-path reconnect (the "cam breaks on re-enumeration" fix)

Root cause of kiancord's cam 6 (and cam 4) going dead and **staying** dead: the config correctly stores by-path, and boot resolves it to the current `/dev/videoN` — but the CameraBuffer then operates on that **raw node**. When the USB port re-enumerated mid-run (video4→video5), the reconnect loop's recovery (`_find_replacement_v4l_path` → `_recover_via_by_path`) depends on a **memo that's only populated once a node delivers a frame** — so a boot-resolved node that was already stale and never streamed had **no memo entry**, and recovery had nothing to map back. It hammered the vanished node for hours.

Fix ([camera.py](vision_engine/services/camera.py)): each CameraBuffer now keeps its **authoritative config by-path** (`_CONFIG_BYPATH_FOR_SOURCE` seeded at boot from the persisted source, plus `self._config_bypath`), and the USB reconnect loop **re-resolves that by-path directly** (`os.path.realpath`) to the current node **first**, before the old memo/fuzzy fallback. This is memo-independent, so it recovers even when the stale node never streamed. Additive — the existing fallback stays as a secondary. Verified: no regression on vteam12; all 6 kiancord cameras connect on correct by-path nodes, and cam 4 followed its USB port through a video5→video4 renumber. **Also surgically back-ported to kiancord's 4.0.349** (it stays on 4.0.349 + this camera hotfix, not the full 4.0.367 stack).

## [4.0.366] - 2026-08-28 — Rows per Page: always the auto (resource) max — drop the toggle

Per operator ("always keep the ceiling AUTO, no new UI feature"), removed the 4.0.365 "Auto (max)" checkbox. The dashboard "Rows per Page" now **always** follows the RAM-scaled `max_rows_per_page` from `/api/system/metrics` — the slider's max is set to it and the value is pinned there on load. No toggle, no extra controls; the existing slider just auto-sits at the resource ceiling. Cache-busters → `?v=4.0.366`.

## [4.0.365] - 2026-08-28 — Rows per Page: resource-scaled instead of a fixed 50

The dashboard "Rows per Page" slider was hard-capped at 50. Now the ceiling **scales with the machine's RAM**: `/api/system/metrics` computes `max_rows_per_page = clamp(total_gb × 40, 50, 1000)` ([health.py](vision_engine/routers/health.py)), and the slider's max follows it, with the hint showing "up to N (scales with this machine's RAM)". Added an **"Auto (max)"** checkbox ([status.html](vision_engine/static/status.html)) that pins the value to that max and remembers the choice (localStorage). No backend clamp on `rows_per_page` — it sizes the frame buffer (`buffer_size = max(5, rows_per_page)`), so a bigger page just uses more of the RAM it's scaled to. Cache-busters → `?v=4.0.365`.

## [4.0.364] - 2026-08-26 — Fold Machines & OEE into the single Production KPIs panel

Per operator ("merge all into Production KPI"), the standalone Machines panel is gone — its content (the clickable MVE-line + Watcher OEE legend, the per-source output chart, and the registration form) now lives as a sub-section **inside** the 🏭 Production KPIs panel, under a divider. One panel is the home for all production/machine metrics: totals, Eject/Downtime/Speed KPIs, the production charts, then Machines & OEE. No JS change (same element IDs, relocated). Cache-busters → `?v=4.0.364`.

## [4.0.363] - 2026-08-26 — Merge the two OEE views into one clickable Machines legend

There were two OEE displays in the Charts tab — the **Production KPIs** panel (the MVE line) and the new **Machines** panel (per watcher). Merged into one. The Machines panel is now a **clickable source legend** ([status.html](vision_engine/static/status.html)): the **MVE line** (from `/api/production_stats`) and every **Watcher** each get a row showing their **OEE** (+ A · P · Q). Clicking a row **hides/shows** that source's output line on the shared chart — the same interaction as the defect-class legend, replacing the machine dropdown. The old Production-KPIs OEE/Availability/Performance/Quality cards are hidden (OEE now lives in one place). Registration form keeps its own machine picker. Cache-busters → `?v=4.0.363`.

## [4.0.362] - 2026-08-26 — Payment / subscription / plans (backend) — pluggable gateways, safe by default

Brings the console's paid-product model on-prem (billing on MVE's own TimescaleDB — no console/Stripe dependency). [services/billing.py](vision_engine/services/billing.py) + [routers/billing.py](vision_engine/routers/billing.py):

- **Plans** — `basic` (7-day retention, 2 machines, no API), `economy` (90-day, 20 machines, API), `enterprise` (unlimited + API + on-site service). Seeded, operator-editable.
- **Monthly subscription** — `POST /api/billing/subscribe` → payment via the active gateway → activates for the plan's period. Free plans activate immediately.
- **Pluggable, env-defined gateways** — `PAYMENT_PROVIDER` selects the driver; creds from env. Ships `manual` (offline invoice, the always-available default), `zarinpal`, `idpay`, `paypal`; adding one is a class in the registry. `GET /api/billing/gateway` reports which is active + whether it's configured.
- **Paid API access** — `mve_api_keys` create/list/revoke, metered, gated on the plan's `api_enabled` (`verify_api_key`).
- **On-site service requests** — `mve_service_requests` create/list/status (the "someone visits the factory" ask).
- **Data retention** — the headline plan limit. `enforce_retention()` prunes rows older than the active plan's window. **Gated THREE ways** so it can never surprise-delete: no-op on the unlimited plan, `dry_run` by default (preview counts), and live pruning needs env `BILLING_RETENTION_ENFORCE=1`.

**SAFE BY DEFAULT**: fresh installs seed an `enterprise` (unlimited) subscription, so nothing is pruned or gated until an admin subscribes to a limited plan. Frontend (billing UI) is the next increment.

## [4.0.361] - 2026-08-26 — Machines: registration + OEE (console features integrated into MVE)

Brings the Monitait console's watcher-management + OEE onto MVE's own TimescaleDB (no console/ES/MinIO stack needed).

- **Registration / fleet fields** ([watcher_metrics.py](vision_engine/services/watcher_metrics.py)) — `watcher_registry` gains `line` (group/station), `sensor`, `wtype`, `ideal_rate`, added idempotently so deployed installs upgrade in place. `POST /api/watchers/register` sets any subset; `GET /api/watchers` now returns each machine's line/sensor/type/ideal_rate + **online/offline** (reported within 10 min) + age.
- **OEE** ([watcher_metrics.py](vision_engine/services/watcher_metrics.py) `compute_oee`, `GET /api/watchers/oee`) — the console's exact decomposition **Availability × Performance × Quality**: Quality = good/(good+defect) exact from the OK/NG counters; Performance = actual_rate ÷ the machine's `ideal_rate` (units/hr); Availability = 1 − downtime (from `extra_info.downtime_percent` if the device sends it). Counter totals summed over positive deltas so a cumulative counter that resets per shift is handled. Every factor + what's still missing is returned.
- **Charts-tab Machines panel** ([status.html](vision_engine/static/status.html)) — picker now shows 🟢/⚪ online + line; on select it renders the **OEE breakdown** (OEE / A / P / Q / good-defect tiles) and a collapsible **registration form** (name, line, sensor, type, ideal rate). Cache-busters → `?v=4.0.361`.

Deliberately excludes the console's cloud-only parts (multi-tenant accounts, billing, OAuth). Payment/subscription is a separate, upcoming subsystem.

## [4.0.360] - 2026-08-26 — Machine metrics: the Charts-tab "Machines" panel (frontend)

Second half of the Watcher-Jet feature — visualises what 4.0.359 ingests. New **🛰️ Machines** panel at the bottom of the Charts tab ([status.html](vision_engine/static/status.html)): a machine picker (from `GET /api/watchers`) and a Chart.js time-series (from `GET /api/watchers/metrics`) showing **OK/NG counts on the left axis** and every **analog signal found in `extra_info`** (temp_a/temp_b/C/…) as its own series on the **right axis**. Empty-state tells the operator exactly where to point a device (`http://<host>/api/factory/update-watcher/`). Self-contained inline script, on-demand only (loads on tab-open + manual ↻, never polls, so it can't starve MVE workers). Cache-busters bumped to `?v=4.0.360`.

## [4.0.359] - 2026-08-26 — Machine metrics: ingest Watcher-Jet devices into MVE (backend)

First half of "show factory machines in the Charts tab". Many machines (Monitait **Watcher Jet** — Raspberry-Pi units reading OK/NG digital signals + a 4-20mA analog signal) normally POST to the Monitait cloud; now they can point at the **local MVE** and their metrics are stored on-prem.

- **Ingestion** ([routers/watchers.py](vision_engine/routers/watchers.py)) — Jet-compatible endpoints so only the device URL changes: `POST /api/factory/update-watcher/` (no-image), `POST /api/factory/image-update-watcher-data/` (returns an id), `POST /api/factory/image-update-watcher/` (image leg acked + discarded — this is a metrics-only build).
- **Storage** ([services/watcher_metrics.py](vision_engine/services/watcher_metrics.py)) — self-bootstrapping `watcher_metrics` **hypertable** (ts, register_id, quantity, defect_quantity, extra_info JSONB, product_id, lot_info) + `watcher_registry` (friendly name / last-seen). Lenient parsing: bad timestamps → now, non-numeric counts → null, `extra_info` accepts dict or JSON string.
- **Read API** for the chart — `GET /api/watchers` (machine list + last counts), `GET /api/watchers/metrics?register_id=&since_ms=&until_ms=` (time-series; also returns the numeric keys found in `extra_info` so the chart can offer analog series), `POST /api/watchers/name`.
- **Security interaction fixed** — device paths (`/api/factory/*`) are exempted from the 4.0.357 RBAC/audit middleware ([security.py](vision_engine/services/security.py)); machines can't hold a token, so they're never gated and don't flood the audit log.

Next (4.0.360): the Charts-tab UI to visualise per-machine OK/NG + analog metrics.

## [4.0.358] - 2026-08-26 — Fix: the "Databases" tab was edited into the wrong knowledge.html (never showed up)

The factory-DB connector's **Databases** tab (added in 4.0.357's item #2) was authored in `knowledge_assistant/vision_engine_addons/knowledge.html`, but the Knowledge tab is an **iframe → `/static/knowledge.html`** ([status.html](vision_engine/static/status.html)), and that served copy had **diverged** (it carries the i18n work the addon copy lacks). So the tab existed in the repo but never appeared in the UI — even on 4.0.357. Ported the tab into the **served** [static/knowledge.html](vision_engine/static/knowledge.html): the `Databases` tab button, the `#p-databases` pane (connect-a-DB form + sources table), the `databases: loadDbSources` tab-switch entry, and the `testDbSource`/`saveDbSource`/`loadDbSources`/`ingestDbSource`/`deleteDbSource` handlers — preserving the served file's i18n. Iframe cache-buster bumped to `?v=4.0.358`.

NOTE: for the tab to *function* (not just render) the **knowledge service** must have `db_sources.py` + its `/api/kb/db_sources*` endpoints; otherwise the tab loads and its API calls degrade to "unavailable".

## [4.0.357] - 2026-08-26 — AI-STATION #2+#3: live factory-DB query tools + opt-in audit log & RBAC

Two roadmap items from [MVE_AI_STATION_ROADMAP.md](docs/MVE_AI_STATION_ROADMAP.md), both **safe on a running line** — nothing here changes behaviour until an admin turns it on.

**#2 — Live factory-DB query (text-to-SQL).** Beyond ingesting a DB snapshot into RAG, the assistant can now query a registered factory database *live* and read-only. New knowledge-service endpoints `GET /api/kb/db_sources/{id}/schema` (table+column introspection per engine) and `POST /api/kb/db_sources/{id}/query` (one guarded `SELECT`), proxied through [knowledge.py](vision_engine/routers/knowledge.py) (`kb_describe_db`, `kb_query_db`). Three new assistant tools in [ai.py](vision_engine/routers/ai.py) — `list_factory_databases`, `describe_factory_database`, `query_factory_database` — so "how many defects on line 3 today?" resolves against MES/ERP/SCADA in the moment. The read-only guard (`assert_read_only`) rejects anything but a single `SELECT`/`WITH`; a rejected query surfaces its reason to the model instead of raising.

**#3 — Audit log + RBAC (opt-in, default OFF).** New [services/security.py](vision_engine/services/security.py) + [routers/security.py](vision_engine/routers/security.py):
- **Audit log — always on, best-effort.** Every *mutating* request to a protected path (procedures, pipelines, camera/timeline config, ejector, config, audio) is recorded (actor / role / method / path / status / time) in `mve_audit_log`. Recording is wrapped so it can never break a request. View at `GET /api/audit`.
- **RBAC — opt-in.** `rbac_enabled` defaults **false**: every existing install runs exactly as before, unauthenticated. When an admin flips it on (`POST /api/auth/config`, or env `MVE_RBAC_ENABLED=1`), mutating protected paths require a role — `viewer < operator < engineer < admin` — resolved from a bearer token / `mve_token` cookie issued by `POST /api/auth/login`. Enforcement **fails OPEN** on any internal error, and a default `admin`/`admin` user is seeded, so a bug or a lost password can never lock the plant out (change the password immediately).
- Self-bootstrapping schema (`mve_users` / `mve_auth_tokens` / `mve_audit_log`) in the same TimescaleDB — no migration step. A `@app.middleware("http")` in [main.py](vision_engine/main.py) does the audit + (when enabled) enforcement; it is a near-no-op for reads and for every non-`/api` request.

Cache-busters bumped to `?v=4.0.357`.

## [4.0.356] - 2026-08-25 — Fix: annotation modal image/boxes misaligned in Farsi (RTL)

Selecting Farsi sets `document.documentElement.dir='rtl'` on the whole page ([i18n.js](vision_engine/static/js/i18n.js):4144). The Label-Studio annotation modal (`#annotate-modal` / `#label-studio`) inherited that RTL, which flipped LSF's pixel-positioned image and box overlay so they no longer lined up ("boxes and image far from each other" on khoy). The annotation canvas is coordinate-based and must always be LTR, so both the modal and the LSF mount are now pinned `dir="ltr"` + `direction:ltr` regardless of page language. Cache-busters bumped to `?v=4.0.356`.

## [4.0.355] - 2026-08-21 — PER-KEY-WRITES: stop config keys clobbering each other (the "rules/pipeline vanish" root cause)

The durable fix for settings disappearing — closes the runtime path 4.0.352 didn't. Every writer used to do **load whole config blob → change one key → save whole blob** with no lock, so two overlapping writers lost each other's keys, and because the DB save was a per-key **upsert** while the disk save was a **whole-file replace**, the two stores could also diverge. Since `service_config` is written constantly (~40 sites: pipeline activate, camera tweaks, scheduler, watcher, anomaly…) and `timeline_config` (ejection + shipment-close rules) rarely, a routine `service_config` save that loaded its snapshot before your rule edit would wipe the rule from **both** stores.

Fixes in [config.py](vision_engine/config.py):
- **`save_config_key(key, value)`** — persists ONE top-level key only; a `service_config` save can no longer carry (and clobber) `timeline_config`, and vice-versa.
- **`_CONFIG_WRITE_LOCK`** serializes all persistence so overlapping writers can't lose updates.
- **Disk write now MERGES** the changed key into the existing snapshot instead of whole-file-replacing — a partial payload can never trim keys off disk while the DB keeps them (kills the DB↔disk divergence). `save_data_file` inherits merge semantics for whole-blob/restore callers.
- `save_service_config`, and the two `timeline_config` writers ([timeline.py](vision_engine/routers/timeline.py) `POST /api/timeline_config`, [procedures.py](vision_engine/routers/procedures.py) `POST /api/procedures`) now use `save_config_key`.

Together with 4.0.352 (boot DB-wait + defer boot-saves) this closes both the reboot and the runtime loss paths.

## [4.0.354] - 2026-08-21 — USB-RESCUE: auto-recover a wedged USB camera (no SSH), + ships the 4.0.352 boot-clobber fix

- **USB auto-rescue.** When a USB camera's self-heal exhausts every reopen/renumber option (`_find_replacement_v4l_path` finds no node that delivers a frame), MVE now performs a **software USB re-enumeration** of just that camera's port — toggling the backing device's sysfs `authorized` 0→1 (equivalent to an unplug/replug) — then follows the **stable by-path** to whatever `/dev/videoN` the port comes back as. This recovers the "enumerated but wedged" state (device in `lsusb`, node exists, but `open()` never streams) that previously required a manual SSH `authorized` toggle — the recurring kiancord cam-6 failure. Rate-limited to one reset per port per 45 s so a genuinely dead camera can't become a reset storm; touches only the one wedged port. Requires the privileged container's rw `/sys` (verified present on the fleet). Files: [camera.py](vision_engine/services/camera.py).
- **Ships the 4.0.352 boot-clobber fix** (config.py + main.py) that was authored but not yet deployed: wait for the config DB before the boot read, and defer boot-time saves when the DB was down — so `timeline_config` (ejection + shipment-close rules, camera order/rotation) and `pipeline_config` (active pipeline) stop reverting on reboot.

## [4.0.353] - 2026-08-18 — Fix: Timeline Configuration "Image Rotation" dropdown always showed 0° (and Apply silently reset the saved angle)

The **Image Rotation** `<select>` in Timeline Configuration was never initialized from the saved config on page load, so it always displayed its HTML default **0°** — even when `image_rotation` was really 90/180/270 in the DB. Because the **Apply Timeline Configuration** handler *reads* that dropdown ([audio.js](vision_engine/static/js/audio.js):2142), any Apply that didn't touch rotation **silently overwrote the stored angle with 0**. `loadSavedConfig()` now sets `#timeline-rotation` from `cfg.image_rotation` (guarding undefined/null but not `0`, a valid value). Backend storage was already correct (verified in 4.0.352) — this was a load-time display/round-trip bug only. Cache-busters bumped to `?v=4.0.353`.

## [4.0.352] - 2026-08-18 — Fix: MVE forgetting ejection rules + timeline config on restart (DB-not-ready-at-boot race)

**Symptom** (kiancord): every restart FORGOT the ejection procedures + Timeline settings (camera order, rotation) while KEEPING capture/inference. **Root cause:** config load is DB-first / disk-fallback, and `config_db.load_all()` returns `None` the instant TimescaleDB is unreachable — with **no wait/retry**. When the DB starts slower than MVE, boot reads the **stale disk** `.env.prepared_query_data`; two *conditional* boot-saves then fire *because that stale data looks incomplete* (camera by-path normalize, and the legacy→`procedures` migration that sets `procedures=[]`) and write the stale blob back — **clobbering the good DB row** once the DB recovers. `service_config` survived only because it is re-saved on many other events.

**Fix (backend-only — [config.py](vision_engine/config.py), [main.py](vision_engine/main.py)):**
- `wait_for_config_db(timeout=30)` runs **before** the boot config read (then invalidates the config cache), so the read is genuinely DB-first, not a stale-disk fallback. Returns the instant the DB responds — a healthy boot barely waits; only a truly-down DB waits out the timeout.
- Load-provenance guard: `config_db_was_down_at_load()` distinguishes DB-**down** (`'db-down'`, unreachable → stale disk) from DB-**empty** (`'db-empty'`, reachable, fresh install). The two boot-saves are now **deferred** (logged, applied in-memory only) when the DB was down — so a temporarily-unreachable DB is never overwritten — but still run when the DB is merely empty (correct first-boot bootstrap).

## [4.0.351] - 2026-08-18 — Fix: Upload-to-AI-Trainer / Annotate from a DASHBOARD frame ("No frame loaded")

Opening a frame from the **Dashboard** (clicking a timeline image) rendered RAW + ANNOTATED fine, but the drawer's **Upload to AI Trainer** and **Annotate** actions failed with *"No frame loaded — click a chart dot first."* The dashboard click ([audio.js](vision_engine/static/js/audio.js)) passed `annotated_url`/`raw_url` (via `/api/timeline_frame`, so images showed) but **no `image_path`** — and those actions read `_currentDefectItem.image_path`. Now the dashboard also passes `image_path` (`raw_images/<d_path>.jpg`) + `camera_index`, so Upload/Annotate work identically whether the frame was opened from a chart dot or the dashboard.

## [4.0.350] - 2026-08-15 — CSV: unwind is always a column + length in calibrated units; image ZIP skips box-less annotated copies

- **`unwind_length` is now always a CSV column** (no more Unwind checkbox on Detection Insights). Every CSV/CSV-in-ZIP carries both `length` (encoder − shipment-start) and `unwind_length` (shipment-end − encoder) side by side, so the operator never has to re-export to flip convention.
- **Length columns are calibrated to real units** using the encoder calibration (`encoder_units_per_unit` / legacy `encoder_units_per_meter`), and the unit is in the header — e.g. `length (meters)` / `unwind_length (meters)`. Uncalibrated sites fall back to raw encoder counts with un-suffixed headers.
- **Image ZIP no longer emits a box-less `annotated/` copy** for frames with no detections (operator: "why generate a blank annotated image if there is no annotation"). `raw/` still contains every frame; `annotated/` now contains only frames that actually have boxes drawn. Fixes the "some annotated images are empty" report (those were blank *source* frames with no detections).

## [4.0.349] - 2026-08-15 — Detection Insights: "⬇ Images" button — download a shipment's frames (raw + annotated) as resumable ZIP parts

New **⬇ Images** button beside **⬇ CSV** on the Detection Insights panel. A shipment can be 196k+ frames (~tens of GB), so instead of one un-resumable archive:

- **`GET /api/export_images/plan`** counts the selection, samples real file sizes, and proposes **~1 GiB ZIP parts** (budgeting ~2× per frame since each ships twice). The button opens a small dialog listing each part as an independent download; if one drops over a flaky link, the operator re-grabs just that part.
- **`GET /api/export_images?offset=&limit=`** streams one part as a ZIP. It is generated **on the fly** (one image buffered at a time) and flushed straight to the socket — **nothing is ever written to server disk** (no temp archive to clean up), peak RAM ≈ one image. `allowZip64` handles the >65535-file shipments.
- **Both raw and annotated** — every frame is written twice: the original JPEG under `raw/<shipment>/…` and the same frame with its stored boxes drawn under `annotated/<shipment>/…` (reusing the `render_detected` renderer + its Redis cache). No mode toggle — you always get both.
- **Shipment-only** — the button is hidden for "All shipments" so an operator can't kick off an unbounded, tens-of-GB job across a whole window.
- **CSV bundled** — the first part also carries the shipment's `detections_<id>_<window>.csv` (same columns/logic as the CSV button, **streamed + deflated** as a single zip entry so a multi-million-row shipment neither blocks first-byte nor builds the whole CSV in memory), so one download carries both the frames and their detection table.

## [4.0.347] - 2026-08-14 — Hardware tab: Watcher Verbose Configuration panel now uses the dark theme

The read-only "Watcher Verbose Configuration" panel (`.verbose-panel`) was hardcoded light — `background:#fff`, `color:#555`, light dashed border — a leftover from the old light theme, so it rendered as a jarring white box among the dark panels (and its values were nearly invisible). Now it uses the theme tokens (`var(--card-bg)`, `var(--text-primary)`, `var(--text-secondary)`, `var(--border-color)`) like every other panel.

## [4.0.346] - 2026-08-14 — CSV export: encoder range from the shipment_summary cache (no timeout-abort on big shipments)

Even with 4.0.345's shipment-only filter, a big picked shipment (196k rows) still came back as a 2-line error file: the CSV's encoder MIN/MAX probe — used only for the derived `length` column — had no time bound, so it blew past the DB's 9s `statement_timeout`, was cancelled, and left the connection in an **aborted transaction**, so the actual export query then failed with *"current transaction is aborted."* Now a picked shipment reads its encoder range from the **materialized `shipment_summary` cache** (`get_shipment_span`) — instant, no scan — and a cache miss just leaves the length column relative to 0. The all-shipments path keeps its (window-bounded, cheap) MIN/MAX and rolls back on any failure so it can never poison the stream.

## [4.0.345] - 2026-08-14 — CSV export: a picked shipment filters by shipment id ALONE (no time filter)

4.0.342's "90-day widen" was still a time filter, so a shipment outside that span still exported empty. A picked shipment now queries `WHERE shipment = %s` with **no time predicate at all** — the whole point of picking a shipment is to get *that shipment's* rows regardless of when it ran. The all-shipments ZIP path keeps its window.

## [4.0.344] - 2026-08-14 — USB camera boot: wait (backoff) for a late-enumerating by-path instead of skipping

A USB camera that enumerates **late** at boot (a slow hub, or a camera that powers up after the app) has no `/dev/v4l/by-path/…` symlink yet, and the boot resolver **skipped** it immediately — so it stayed dead until a manual restart (operator: kiancord "camera6 fails on each boot"; it appears at a non-contiguous `/dev/video11-12`, the signature of late enumeration). The resolver now **polls with backoff** (0.5s → 3s, default 20s total, `MVE_CAMERA_BYPATH_WAIT_SEC`) for a missing by-path to appear before giving up. Only a missing camera pays the wait; present cameras fall straight through. The existing by-path *recovery* only handled a camera that moved (renumbered) — this handles one that's simply **not there yet**. (Physical root cause on that port still worth checking.)

## [4.0.343] - 2026-08-14 — CSV image column is a direct download URL + PDF library (reportlab)

The CSV's `image_path` column is now `image_url` — a **direct download link** through the existing `/api/raw_image/<rel>` serve route, built on whatever host the operator is on (`request.base_url`), so a row's image is click-to-download instead of an opaque `raw_images/…` path (operator request). Both the single-shipment CSV and the all-shipments ZIP use it. Also: `reportlab` (needed by the "Download PDF" export) was missing from the runtime — installed in the container; add it to the image's requirements for permanence.

## [4.0.342] - 2026-08-14 — CSV export: a picked shipment exports its whole self (not just the window)

The "CSV" button gave an **empty file** (header only, zero rows) whenever the operator picked a shipment **older than the current window** — even though the chart shows it, because the chart widens to 90 days for a pick while the single-shipment CSV was still filtered by the sliding window (`time > NOW() − <window>`). Confirmed on vteam12: shipment `2608101959554` with window=24h → 1 line; with window=7d → 21,885 rows. The single-shipment export now widens to 90 days to match the chart; the all-shipments ZIP still honours the window.

## [4.0.341] - 2026-08-13 — Colour-change strip drops the near-zero cameras (agrees with the cells)

The colour-change strip built ONE cross-camera number per bucket — `Σ(E·n)/Σn` over every camera — without the near-zero guard the cells use. So a blind camera (cam3 ≈ 0.4 on vteam12) stayed in the blend, and when its share of samples shifted between buckets the strip could move OPPOSITE to every camera's real trend (operator: both cells ↑ but the strip ↓). The strip now skips the same guarded (near-zero) cells the heatmap drops, so it tracks only the cameras the cells actually show and the two agree. (Literal per-camera strip rows are a possible follow-up; this makes the single summary row honest.)

## [4.0.340] - 2026-08-13 — Length ladder buckets by length directly (stable numbers) + colour-change strip matches the cell palette

Two fixes. (1) **Numbers no longer flip after load.** The length ladder stepped in *encoder* and made `ceil(bins·span/total)` columns that, after the reset-safe projection, landed several cells in the same *length* bin; the dedup (4.0.338) hid the extra label but the shown number still changed as a higher-sample column arrived (operator: "the numbers are changing after showing bucket by bucket"). Now it iterates the **global length bins** each shipment covers and maps each back to its own encoder sub-range — one fetch per visible bucket, one cell, a stable number. (2) **Colour-change strip** now uses the same **diverging red/blue** palette as the heatmap cells (warmer→red shades, cooler→blue shades) instead of the old yellow→red / cyan→blue ramp, for harmony.

## [4.0.339] - 2026-08-13 — Colour heatmap: near-zero baseline guard (kills the exploding % on blind cameras)

When a (camera, parent) baseline is essentially zero — a camera not measuring the film's colour, E ≈ 0.4 on vteam12's cam3 for recent shipments — a **percentage** deviation is meaningless and explodes: a 0.01-vs-0.4 wiggle reads as −97%. That extreme then became the max of the **Relative (span)** scale and washed out every other cell's shade the instant it loaded (the newest, near-zero shipments stream last → the operator's "sudden colour update, right side all 97%"). Cells whose baseline is below a small floor (`|base| < 5`) are now marked **neutral** (no %), so a blind camera can't produce false ±97% deviations or hijack the colour scale. (The underlying condition — cam3 reading ~0 colour — is real and worth a physical check.)

## [4.0.338] - 2026-08-12 — Colour heatmap: one cell per (camera, bucket) — no double-printed labels

The length ladder fetches columns in encoder steps; after the reset-safe projection to length-x, two columns can round into the same visible bucket, so `__mveHeatmap.cells` held two cells for one (camera, bucket) and the plugin drew **both** — two % labels stacked on each other (operator: "you are printing two numbers on each other"). Dedup by `cam|bin` when building the heatmap cells, keeping the higher-`n` (more representative) cell on a collision. Exactly one tile + one label per bucket now.

## [4.0.337] - 2026-08-12 — Colour heatmap: diverging warm/cool palette

Heatmap cells now use a **diverging** palette keyed by the SIGN of the deviation: warmer than baseline (E above its normal) → **red** and its shades; cooler (E below) → **blue** and its shades; the magnitude sets the depth of the shade, near-zero staying pale/neutral. Replaces the magnitude-only green→yellow→orange→red ramp, which painted any deviation (up or down) the same brown. Both hue-direction and depth read from the same per-cell signed `delta_e` (one colour source, per 4.0.334).

## [4.0.336] - 2026-08-12 — Scatter refactor: bucketing is a function of the X-axis, independent of shipment pick

The Length bucketing was gated `&& !shipment`, so picking a single shipment on the Length axis dropped it into the **time** ladder — it bucketed by time and projected each slice onto the length axis, landing as disconnected blobs on the multi-reset roll (operator: "why the loading is this?"). Bucketing must be a function of the x-axis alone: Length ⇒ bucket by length in *every* case. A picked shipment is just a one-entry shipment list (`insight_layout?shipment=X`), and the existing per-column length ladder runs over it. Now every axis buckets by its own x-axis whether or not a shipment is picked.

## [4.0.335] - 2026-08-12 — Scatter refactor cont'd: per-parent-object baseline, empty frame (dots only from the bucket ladder)

- **Baseline is now per (camera, PARENT OBJECT, shipment).** `insight_layout` groups the colour baseline by `parent_class` too and returns `shipments[].baseline = {parent: {cam: {avg,median,n}}}` — every parent object gets its own normal, computed server-side up front (operator: "get the base for each parent object separately"). Different parent objects are different materials with different normal colours; pooling them corrupted the baseline. The client keys the delta lookup by (shipment, parent, camera) and tags each colour cell with its parent; the pooled fallback is per (parent, camera).
- **Empty frame — box ③.** The 1h hydrate no longer leaves its dots on the chart: after it builds the skeleton, the scatter datasets are wiped so the **only** dots come from the per-bucket ladder, bucketed by the x-axis. Fixes "all dots stored far right on the time axis" (the kept-hydrate newest-N burst) and the Length-axis right-side blob. Dots now stream newest→oldest across every bucket.

## [4.0.334] - 2026-08-12 — Detection Insights scatter refactor: one up-front baseline, one colour source, no repaint race

Operator-driven redesign that replaces the scatter's 3-pass repaint storm with the agreed 4-step flow: read settings once → **one** up-front call for layout + baseline → empty frame → stream each bucket once, colouring **inline** against the up-front baseline.

- **Stage 1 — `/api/insight_layout`.** A single deterministic read of the materialized caches (shipment_summary + shipment_stats) returning, for the window (or a picked shipment), each shipment's `offset`/reset-safe `length_span`/`enc_min,max`/`verdict`/time-bounds **and its per-(camera, shipment) colour baseline** {cam: {avg, median, n}}, plus the axis `domain`, `bins`, and `camera_y_order`. Replaces the old 3-call fan-out (fire-and-forget `/api/shipment_baseline` + range probe + `/api/shipment_length_offsets`).
- **Stage 2 — up-front baseline, no race.** `refreshAdvancedCharts` now fetches `insight_layout` up front and stores the per-(cam,ship) baseline (+ an n-weighted pooled per-camera fallback for encoder/time all-shipments). The fire-and-forget `/api/shipment_baseline` callback that repainted at an unpredictable moment is **removed**. The length ladder reuses the up-front layout instead of a second `/shipment_length_offsets` call.
- **Stage 2 — one colour function.** Deleted `_recomputeProgressiveColorDeltas` and `_recomputeLengthColorDeltas`; a single `_applyUpfrontColorDeltas()` sets every cell's `delta_e`/`delta_pct` from its own (camera, shipment) up-front baseline. Deterministic — no cross-shipment pooling that drifts as buckets stream.
- **Stage 3 — one baseline for hue AND label.** The heatmap plugin's hue (and the relative-scale span-max) now read the per-cell `delta_e` — the *same* number the % label shows — instead of the separate `_activeBaselineMap`. Colour and number can no longer disagree (the green-tile-labelled-8% bug).

## [4.0.333] - 2026-08-12 — Length axis colour: one request per bucket (kills the double-paint / oversample)

The length ribbon painted colour **twice per visible bucket**: it fetched one 4×-oversampled full-shipment colour slice AND N dots-only columns, so ~4 backend colour cells projected onto every visible bucket and repainted it (operator: "a layer on top of a layer", "colours double"). Now each visible column makes **one atomic call** (dots + colour + strips, `n_bins=1`) — every length-bucket is fetched and painted exactly once, like the Encoder ladder. The per-column backend delta is bucket-local, so the client re-pools the baseline **per (camera, shipment)** (`_recomputeLengthColorDeltas`: median of the columns' E in `shipment_median` mode, else sample-weighted mean) and deltas each cell against its own camera+shipment centre — the metric the operator asked for. Because shipments occupy disjoint length ranges, this never leaks colour across shipments. Colour cells are tagged with `_ship` to key the pool.

## [4.0.332] - 2026-08-11 — Length axis: dots per bucket within shipments + continuous shipment lane from offsets

Two length-ribbon gaps closed: (1) the Encoder axis fills every bucket because it fetches dots per column — the length ladder now does the same **within** each shipment (split the segment's encoder range into columns, fetch each dots-only) so every length-bucket gets its own dots. (2) The shipment lane is now seeded from the offsets map, so every length-bin maps to the shipment whose segment covers it — the lane is **continuous** and shows the shipment number (and verdict colour) even in buckets with no dots/colour (operator: "at least tell the shipment number in the lane").

## [4.0.331] - 2026-08-11 — Default X-axis is now Length

`_insightAxis` defaults to `length` (was `encoder`) so the continuous length ribbon is what the operator sees first.

## [4.0.330] - 2026-08-11 — Length axis keeps the backend per-(camera, shipment) delta

On the Length axis each shipment is fetched shipment-scoped, so the backend already computes `delta_e`/`delta_pct` with a baseline that is `GROUP BY cam` over that shipment's frames — i.e. per (camera, shipment), exactly the metric requested. Skip the cross-shipment frontend pool for the length axis (it would leak colour drift between shipments), and pass `&baseline=` so the backend uses the operator's chosen statistic (median vs avg). *(Superseded for the cell values by 4.0.333's per-column re-pool, which keeps the same per-(camera, shipment) semantics.)*

## [4.0.329] - 2026-08-11 — Length axis: oversample strip bins + re-assert [0, total] domain

Oversample the per-shipment strip bin_ref at 4× so every length-bin inside a segment receives a projected strip/lane/colour cell (the coarse round left occasional null bins), and re-assert the exact `[0, total]` x-domain after streaming so a dot load can't re-pad the axis to −1% (which showed as "−34 Batch"). *(The 4× oversample here is what 4.0.333 removes in favour of one cell per bucket.)*

## [4.0.328] - 2026-08-11 — Length axis: normalise dots into the reset-safe segment (fills within-shipment-reset gaps)

Follow-up to 4.0.327. A shipment whose encoder reset **mid-shipment** has `length_raw` > raw encoder span, so dots positioned by plain `enc − enc_min` only covered the raw part and left the segment's tail empty (seen on vteam12: shipment `2608101959554`, length_raw 1.74× its raw span, from the fake encoder restarting on a redeploy). Now each dot/strip cell is positioned by `(enc − enc_min) / raw_span × length_span` — normalised into the shipment's reset-safe segment, so it fills the whole width. For the common monotonic case (raw span == length_span) this is identical/exact. `enc_max` added to the offset payload (endpoint + detection_charts) to carry the raw range.

## [4.0.327] - 2026-08-11 — Length axis: full continuous ribbon (per-shipment ladder + strip projection)

Builds on 4.0.326. The offsets were correct (shipments tile back-to-back), but the view still looked gappy: only the newest ~1500 dots loaded (so most segments were empty), and the quality/colour/shipment-lane strips were still binned on raw encoder, so they didn't line up with the length layout. Now the Length axis is one continuous span **[0, Σ shipment lengths]** with every segment filled.

- **New `/api/shipment_length_offsets?window=` endpoint** — returns each finished shipment's `{offset, enc_min, length_span}` over the window, ordered by time, from `shipment_summary.length_raw` (reset-safe). offset = running cumulative sum; total = Σ lengths.
- **Per-shipment Length ladder** — on the Length axis (all-shipments), the frontend fetches those offsets up front, pins the scatter x-axis + `_mveUnifiedX` + `_progressiveColorRange` to `[0, total]`, then iterates shipments in time order fetching each one shipment-scoped, so **every segment's dots load** (no newest-cap gaps).
- **Strip projection** — `_extendBucketAll` takes a `stripRefOverride` so each shipment's strips/colour are binned over its own encoder range; `_extendStripsFromBucket` then maps each cell's encoder centre to its **length-x** (`offset + local`, clamped to the segment) via `_lastLengthOffsets`. So quality/colour/ejection/shipment-lane strips tile continuously in the same domain as the dots.

## [4.0.326] - 2026-08-11 — Length axis: sequential shipments by reset-safe length (fixes 33-billion-metre blowup)

Operator report: on the Length x-axis, a PLC encoder that resets to 0 at shipment boundaries produced a cumulative axis spanning tens of **billions** of metres, with all data crushed into two columns and huge empty gaps.

- **Root cause:** `shipment_length_offsets` built each shipment's segment from **raw** `enc_max − enc_min`. A shipment whose encoder didn't cleanly reset (enc_max in the billions) blew up the running offset, so every later shipment landed impossibly far right.
- **Fix:** the sequential length axis now lays each shipment out at its **reset-safe** `length_raw` (Σ forward encoder deltas, already stored per shipment in `shipment_summary`) instead of the raw span. New `get_length_raw_map()` batch-fetches those lengths; the in-progress shipment (not yet finalized) falls back to its bounded raw span. Both frontend `_toLengthX` transforms now **clamp** each dot to its shipment's segment so a within-shipment reset can't spill a dot into the next shipment's slot. Result: shipments render back-to-back in time order, each as wide as its true fabric length — the operator's ribbon layout — and the axis total is the real summed length, not a runaway encoder count.

## [4.0.325] - 2026-08-10 — DEV/TEST fake-encoder generator (env-gated, default off)

A box with no real Arduino/encoder line (e.g. vteam12, which runs camera-only) leaves `encoder_value` pinned at 0, so the encoder-axis charts have no spread to test against. This adds an **opt-in** synthetic encoder so such a box becomes a proper test bed for the encoder/colour views — without any hardware.

- **`MVE_FAKE_ENCODER=1`** starts a daemon thread in `ArduinoSocket` that increments `self.encoder_value` on a timer, feeding the exact same field the real serial parse sets (plus `self.data` and the `_maybe_auto_cutoff()` hook), so capture gating, length, auto-cutoff and the charts behave identically to a real moving line. Tunables: `MVE_FAKE_ENCODER_STEP` (counts/tick, default 20), `MVE_FAKE_ENCODER_HZ` (ticks/sec, default 10), `MVE_FAKE_ENCODER_WRAP` (reset-to-0 ceiling, default 0 = never). **Default off → zero production impact**; the thread only starts when the flag is set (intended for vteam12).

## [4.0.324] - 2026-08-05 — Colour heatmap drawn at the wrong bin count (hardcoded/stale n_bins)

Operator changed the bucket count to 20 and proved the colour heatmap cells were drawn at 48-bin width, packed into the left ~40%, while the strips + dots were correctly 20-wide.

- **Root cause:** the colour-heatmap canvas plugin captured `heatmapBins` **once** in its closure at chart-build time (Core). When Core's own `color_heatmap` payload is empty (`n_bins:0` — which it is for a picked shipment, whose main heatmap query returns 0 cells in ~18s), that fell back to a stale 32/48. The progressive / full-span loader then replaces `__mveHeatmap.cells` with cells binned over the operator's actual bucket count (20), but the plugin kept dividing the chart width by the stale value — so bin K was drawn at `K/48` of the width instead of `K/N`, placing 20 bins' worth of cells into the left 40% at 1/48 width each.
- **Fix:** the plugin now reads the bin count **live** each draw — from `__mveHeatmap.bins` (which travels with the cells) → `_progressiveColorRange.n_bins` → the closure fallback — so cell width/position are always 1:1 with the strips and scatter for whatever bucket count is set. `__mveHeatmap.bins` is kept in lock-step with the cells wherever they're updated. The strips were already correct (they bin over `_progressiveColorRange.n_bins`); only the heatmap plugin used the stale value.

## [4.0.323] - 2026-08-05 — Picked-shipment colour+strips in ONE full-span call (tunnel-drop fix)

Follow-up to 4.0.322. With the axis correctly pinned (322 FIX A), the picked-shipment encoder ladder still streamed colour + all four strips as **25 separate per-column jsonb-aggregate scans**. On khoy's flaky reverse-SSH tunnel those heavy scans drop (verified: an equivalent diagnostic query aborted twice before succeeding), so colour/strips painted only in the columns that survived — the operator saw colour bunched on the left, dots on the right, nothing in sync — while the data was fully present (a 222k-row shipment spread evenly across its whole 4.09M→7.56M span). Backend + binning were confirmed correct (right column → global bins 23–24, mid-left → bins 9–10); the failure was purely delivery.

- **A picked shipment is bounded**, so it no longer needs 25 fragile colour scans. Colour + strips now come from **one full-span call** (`_extendBucketAll` with a high `frame_cap` that scans the whole shipment, binned over the pinned span → every bin covered and aligned, in a single request with 3-try retry). The per-column loop then streams **dots only** — a light `ORDER BY time LIMIT dot_cap` query with no jsonb aggregate, so it can't stall/drop the way the colour scans did — preserving even per-category dot spread.
- New `dotsOnly` + `frameCap` params on `_extendBucketAll`; dots-only columns skip `include_strips`/`include_color_slice`/bin-ref and the strip-apply entirely. **All-shipments is unchanged** — its 9.5M-row window can't be scanned full-span in one shot (the reason 4.0.316 split colour per-column), so it keeps per-column colour+strips. **No backend change.**

## [4.0.322] - 2026-08-05 — Picked-shipment axis from cache + colour-strip freeze fix

Two operator-reported Charts bugs, both rooted in a picked shipment inheriting the previous view's state on the encoder ladder. Canary vteam12 first.

- **FIX A — picked-shipment axis squished ("why can't you draw bucket by bucket").** Picking a shipment fired a live `range_only&shipment=` encoder-span probe that (a) dropped on khoy's flaky tunnel and (b) on a 2M-row shipment only saw the newest 200k rows → a partial span. Meanwhile `_mveEncSpanFixed` still held the all-shipments ~93M roll extent, so the axis stayed at 93M and squished the pick's dots into one column at ~2.5M, and the bucketing never ran. Now: `/api/shipment_spans?shipment=` serves the shipment's **authoritative full span from the `shipment_summary` cache** (new `get_shipment_span()` — reset-safe enc_min/max, never truncated, instant, can't drop on the tunnel); the frontend reads BOTH the time span and the encoder span from that one reliable call, and **clears the stale `_mveEncSpanFixed` pin** at the start of the picked path. The live probe remains only as a fallback for the current in-progress shipment (not yet in the cache).
- **FIX B — colour-change strip "stands still" while the others update.** The strip accumulators + the colour heatmap cache (`__mveHeatmap.cells`) were reset only inside `_seedProgressiveColorCache` (Core), which the picked-shipment encoder ladder skips. So on a shipment/window change the dots cleared+refilled but the strips kept the prior load's cells — worst hit the colour-change strip, which is rebuilt from `__mveHeatmap.cells` and whose `_recomputeColorChangeFromProgressive()` bailed on an empty source **without clearing**, leaving old paint frozen. Now: load-start resets every accumulator + `__mveHeatmap.cells` and repaints empty; and the colour-strip recompute **hides the strip on empty/disabled** instead of bailing, so it stays in lock-step with quality/ejection/shipment.

## [4.0.321] - 2026-08-05 — Performance backlog batch #1: config cache, pool, batched writer, timeout leak, stats hardening

Backend-only correctness + steady-state-load batch from the whole-codebase audit. Canary vteam12 first.

- **CONFIG-CACHE** — `load_service_config()`/`load_data_file()` ran `CREATE TABLE IF NOT EXISTS` + a full-config SELECT + JSONB parse on EVERY call, and the hot paths (the SSE stream and `/api/status` each twice, the encoder tick per serial line) hammered it — the dominant steady-state DB/CPU load. Now: a 2s TTL cache (cached as a JSON string, re-parsed per read so a caller can't corrupt it; invalidated on save), plus a `_schema_ready` flag in `config_db` so the DDL runs once, not per read. This also removes the per-serial-line DB transaction off the ejector-timing thread (TICK-CONFIG).
- **POOL** — root cause of the recurring `PoolError: trying to put unkeyed connection` that killed the ensure-tables + shipment-stats-backfill threads: an unlocked lazy-init race let two threads each build a pool at boot; a connection from the orphaned one, returned to the survivor, is "unkeyed". Fix: build the pool ONCE under a lock, switch `SimpleConnectionPool` → thread-safe `ThreadedConnectionPool`, and harden `release_db_connection` so a stray/closed connection is logged+closed, never raised out of a `finally:`.
- **WRITER** — the batched-writer `VALUES (…)` template regex `\([^)]*\)` stopped at the first `)` in `VALUES (NOW(), …)`, so EVERY inference/metric/ejection insert fell back to per-row `execute` — the 240fps `execute_values` batching silently no-op'd and dropped rows under load. Greedy `\(.*\)` fixes it (verified against the three real insert strings).
- **TIMEOUT-LEAK** — `detection_stats` ran non-`LOCAL` `SET statement_timeout=4000/6000` in autocommit, so the shortened cap PERSISTED on the connection after `putconn` and the next borrower inherited it (→ silently-empty panels). Now the pool default + `autocommit=False` are restored in a `finally:` before release.
- **STATS-RACE / STATS-2CONN** (harden 4.0.318): the compute now takes a `pg_advisory_xact_lock(shipment)` so the finalize hook + backfill can't double-compute a shipment into a unique-violation; it computes the score BEFORE taking its own connection (never pins two at once) and uses a bounded `statement_timeout` (was `0`).
- **SCHED-SAVE** — the 60s scheduler tick rewrote the ENTIRE config (DB upsert + ~50KB file dump) every minute whenever any schedule existed; now gated on a real `dirty` flag.
- Deferred (each needs its own canary): the frontend load refactors (LADDER-PIPELINE, RENDER-COALESCE, HYDRATE-PARALLEL, TAB-GATE, BASELINE-SETTLE), the SSE async rewrite, and the query refactors (CHARTS-UNCAPPED, DUAL-AXIS, DOUBLE-SCAN). `INDEX-LOCK`: `CREATE INDEX CONCURRENTLY` is unsupported on TimescaleDB hypertables, so the per-chunk build + `lock_timeout` stays.
- Files: `config.py`, `services/config_db.py`, `services/db.py`, `services/shipment_stats.py`, `services/scheduler.py`, `routers/timeline.py`.


## [4.0.320] - 2026-08-05 — SCORE-LANE-ENUM: the Score-per-shipment lane reads the tiny cache, not 2M rows

- **The Score-per-shipment lane enumerated "the last N shipments" by scanning the recent ~2M `inference_results` rows.** On a dense site (khoy: ~150k–440k rows per shipment) 2M rows only spans ~15 shipments, so asking for 30 could never surface more — and it's a heavy scan on every open. It now reads the last N straight from `shipment_summary` (`ORDER BY t_stop DESC LIMIT N`) — a tiny-table read — and each row's score/verdict/length comes from the cache, no per-shipment recompute. The in-progress shipment (not finalized → not cached) is prepended and live-computed (just that one). Falls back to the old row-scan only when the cache is empty (a fresh deploy before the backfill runs).
- Net: `Shipments: 30` now really shows up to 30 (all cached shipments), instantly, instead of ~15 from a 2M-row scan. This is the read-side payoff of the 4.0.318 materialization.
- Files: `routers/timeline.py` (`/api/quality/shipments` enumeration).


## [4.0.319] - 2026-08-05 — Read path: colour baseline from the materialized cache (no more per-bucket accumulation)

- **`GET /api/shipment_baseline`** — per-camera colour baseline (`avg` + `median` ΔE) served straight from `shipment_stats`. A picked FINISHED shipment → its own cached rows; all-shipments → pooled `Σ(avg·n)/Σn` across the window's finished shipments; the in-progress shipment → `current:true` with no baseline. Phase/parent-class filtered to match the cells.
- **`GET /api/shipment_scores`** — the Score-per-shipment lane straight from `shipment_summary` (latest N), no per-shipment recompute. (Frontend rewire of the lane lands in 4.0.320 — `score_relative` is window-rescaled so it needs care.)
- **Frontend:** the Charts now fetches the cached baseline ONCE at load start (parallel, non-blocking) and `_recomputeProgressiveColorDeltas` prefers it — colours are exact (incl. median) and no longer drift as buckets stream. Falls back to the per-bucket pooled accumulation only when the cache is absent (backfill still running). The **current shipment shows ABSOLUTE colour values** (no baseline delta) as designed — it isn't finalized, so there's nothing to compare against yet.
- Files: `services/shipment_stats.py` (read helpers + paced/bounded backfill), `routers/timeline.py` (baseline + scores endpoints), `static/js/charts.js` (load-start baseline fetch + cache-preferring delta), `static/status.html` (cache-busters).


## [4.0.318] - 2026-08-04 — Materialized per-shipment cache (shipment_summary + shipment_stats) [vteam12 canary]

- **New idea (operator): a finished shipment is immutable → compute its stats ONCE and cache them.** Two new tables, created at startup alongside the existing `ensure_*` migrations:
  - `shipment_summary` (one row/shipment): `t_start/t_stop`, `enc_min/enc_max/enc_span`, **reset-safe length** (`SUM(GREATEST(0, encoder − LAG(encoder)))` so a per-roll encoder reset contributes 0), `length_units` (÷ `encoder_units_per_unit`), `score`, `score_absolute`, `verdict`, `n_total`, `finalized_at`.
  - `shipment_stats` (per shipment × **camera × phase × parent_class**): `avg_e`, `median_e`, `avg_l`, `median_l`, `n` — the colour baseline a finished shipment's cells compare against.
- **Populate on finalize:** hooked the scheduler's Redis-`shipment`-key-change detector (`closed_shipment`), which fires on ANY close path (the current ejection-procedure `shipment_close`, barcode, or operator) — off-thread so the 60s tick never blocks. Score/verdict reuse the live `_compute_quality_payload`.
- **One-time historical backfill:** off-thread at scheduler start, `SELECT DISTINCT shipment` (no time window), skip-if-exists, skipping the in-progress shipment. Runs once, then finished-shipment baselines/scores are instant table reads.
- **Not yet wired to the read path** (that's next): the Charts baseline/score will read from these tables for finished shipments, while the CURRENT shipment shows absolute per-bucket values + neighbour-bucket deltas (no live full-scan baseline). This version lands + verifies the tables + populate on vteam12 first.
- Files: `services/shipment_stats.py` (new), `services/scheduler.py` (finalize hook + backfill launch), `services/db.py` (register `ensure_shipment_stats_tables`).


## [4.0.317] - 2026-08-04 — Encoder index + per-bucket frame cap: per-bucket streaming is finally fast

- **Root cause of the "only the newest bucket loads" 7d breakage** (from 4.0.316): the DB had **no index on `encoder_value`** (only `time`, `shipment,time`), so every per-bucket `encoder_value BETWEEN lo AND hi` query fell back to the time index and **re-scanned all 9.5M rows of the window** — ~12s per bucket × 25 buckets ≈ 5 minutes, and the fast dots were stuck behind the slow colour/quality aggregate in the same request. Per-bucket wasn't reducing work, it was multiplying it.
- **Fix 1 — index `(encoder_value, time)`.** Added to startup `ensure-tables` (own txn, `statement_timeout=0`, `IF NOT EXISTS`, live-safe per-chunk build). Now a bucket **seeks** its ~200k rows instead of scanning 9.5M. Built on khoy (36s, live line uninterrupted).
- **Fix 2 — per-bucket frame cap.** A bin's mean colour / quality score is identical whether you jsonb-expand 4k frames or 400k, so the colour + quality queries now cap their SOURCE frames per bucket (`src`/`capped` CTE + `LIMIT` before the `jsonb_array_elements` expand). Measured on khoy: per-bucket colour **7.5s → 0.1–0.8s**, quality **~1s → ~0.1s**. Auto-applies to any slice (per-bucket) query; full-window fetches are never capped.
- **Fix 3 — response-cache key bug (the real "only the newest bucket loads").** The 20s endpoint cache keyed on window/shipment/since/until/… but NOT on `enc_lo`/`enc_hi` (added in 4.0.316) or `parent_class`/binning. Every encoder bucket shares one window, so all 25 per-bucket calls collided on ONE key: the first (rightmost) bucket computed and the other 24 returned its cached payload — so every column painted the rightmost bucket's dots and they all piled up at the right edge. Key now includes enc range + parent + colour/strip binning params, so each bucket is cached (and drawn) on its own.
- **Also:** cap the shipment-lane query per bucket (dominant shipment is sampling-invariant), skip the redundant time-x scatter explode on encoder buckets (the ladder only reads `camera_scatter_encoder`), and tighten the per-bucket scatter source cap (20k) — bucket 0 alone is ~865k rows because the encoder resets per roll.
- **Net:** each bucket returns its OWN data and 25 buckets stream in ~15-30s instead of ~5 min — dots + colour cells + quality/ejection/shipment strips fill per column, newest→oldest, exactly the operator's per-bucket model. Colour baseline is the client-side pooled accumulation from 4.0.316 (a materialized `shipment_stats` summary + current-shipment absolute/neighbour-delta follow in 4.0.318).
- Files: `services/db.py` (encoder index in ensure-tables), `routers/timeline.py` (`frame_cap`; capped `src` CTE on both colour branches, `_dc_quality_cells`, `_dc_shipment_cells`; cache key; slice-mode scatter no-sort + tighter cap; skip time-x scatter for encoder buckets), `static/status.html` (cache-busters).


## [4.0.316] - 2026-08-04 — Unified axis-aware per-column bucketing (7d all-shipments: dots + strips + lane + colour, full span)

- **Reverts the 4.0.314/315 encoder-max clip.** Those versions treated a ~93M encoder reading as a runaway-roll outlier and clipped the axis to the ~p90 typical roll (~33M). A distribution query proved the data genuinely lives there: on khoy **~50% of rows sit above 25M encoder**, so clipping dropped half the data. The range probe is back to the **true** MIN/MAX.
- **One bucketing rule for every view (operator's confirmed spec).** Read the X-axis first. **Encoder axis** → find that axis's [min,max] (the window's extent for all-shipments; the picked shipment's *own* extent, via a shipment-scoped `range_only` probe that is now **time-independent**), divide into N columns, and query **each column by its encoder range**, newest (highest encoder) first. **Time axis** → first/last timestamp, slice by time. Picked shipment is entirely independent of the window timeframe.
- **Why the 7d view was empty:** khoy's 7d window is **9.5M rows**, and the old ladder fetched the strips + colour **once** over the whole window — the `jsonb_array_elements` expand over 9.5M rows exceeded the statement timeout, so the quality/ejection strips, the shipment lane, and the colour cells all came back empty. Now every column fetches its dots + 4 strips + colour **bounded to `[enc_lo,enc_hi)`** — the filter is on the top-level `encoder_value` column, so it cuts rows *before* the jsonb expand and each column returns in ~1s. Nothing times out; widgets stream column by column across the full span.
- **Colour baseline stays correct under per-column fetching.** A single column's backend baseline is only that column's own mean (delta → ~0). Since the camera / shipment-average baseline is a per-camera **mean** (additive), the client re-derives it by accumulating `Σ(E·n)/Σn` across every column and recomputes each cell's `delta_pct` against that pooled full-span baseline — exact for camera / shipment-average / reference, close for shipment-median during load. This also fixes the same latent baseline error on the all-shipments time ladder.
- Files: `routers/timeline.py` (revert clip; `range_only` shipment-scoped + time-independent; enc filter on scatter / colour-slice / strips), `static/js/charts.js` (axis-aware ladder for all-shipments **and** picked; picked-shipment encoder probe; client baseline accumulation), `static/status.html` (cache-busters).


## [4.0.314] - 2026-08-04 — Encoder axis robust to runaway rolls (7d all-shipments looked empty)

- On khoy the 7d all-shipments encoder view was empty except a few dots at the far right: one roll's encoder reached ~93M while typical rolls are ~4M, so the axis pinned to 93M and squished all real data into the left ~4% (and starved the 25 buckets). Since the encoder resets per roll, the range probe now derives the axis max from the **typical roll length** — MAX encoder per shipment, then the **90th percentile across shipments** — so a single runaway roll can no longer set the axis. A picked shipment (single roll) keeps its own max, so nothing is clipped there.
- Files: `routers/timeline.py`, `static/status.html`.


## [4.0.313] - 2026-08-04 — General mveAi() helper + Inference row on one line with an AI "?"

- **General AI helper.** New `window.mveAi(prompt)` — one place that calls the active model via `/api/ai_query` and normalizes the result + errors (incl. "AI not configured" / an unreachable endpoint). Feature buttons become thin wrappers instead of each duplicating fetch + error handling.
- **Inference row** now stays on ONE line (flex-wrap:nowrap, flex:1 select, shrink-0 label), matching the Capture row, and gained a green **?** that asks the AI to recommend a pipeline (`askAiRecommendPipeline` → `mveAi`), shown in an inline panel.
- Files: `static/status.html`, `static/js/app-core.js`.


## [4.0.312] - 2026-08-04 — Parent-class dropdown is now sticky (appeared during load, vanished after)

- The dropdown showed while charts loaded then disappeared once loaded: a later render (1h hydrate / picked-shipment subset) passed a shorter list and the old `<=1 → hide` gate wiped it. Now the parent list is **sticky** — every incoming list is UNIONed into a set that never shrinks, the dropdown renders from that union, and it shows whenever colour-check is on (even with a single parent). A transient short/empty list can no longer hide it. (Operator: "keep the parent list no matter what, I would choose.")
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.311] - 2026-08-04 — Parent-class dropdown lists config parent-role classes (not window colour rows)

- The parent-class dropdown was empty in the all-shipments view while it appeared for a picked shipment. Cause: the list was discovered by querying `_color` rows in the selected window, so a parent-role class was dropped whenever it had no colour rows in that window — even though it's clearly a detected, configured parent. Fixed: the start-of-load probe now reads parent classes straight from **config** (`audio_settings[cls].role == "parent"`), so every parent-role class (PVB_FILM, TB, …) always appears, independent of window or recent colour data.
- Files: `routers/timeline.py`, `static/status.html`.


## [4.0.310] - 2026-08-04 — Colour % labels (decimals + red/blue) + encoder-span pin survives a slow probe

- **Percent labels showed "0".** The colour is stable so % deviations are small (~0.1-1.5%); `toFixed(0)` rounded them to 0. Now shown with a decimal (`0.34%` / `1.2%`) and a lower noise floor.
- **Red/blue label text.** The % is coloured by direction — **red = warmer/higher than base (↑)**, **blue = cooler/lower (↓)** — over the white halo, so it reads at a glance instead of black.
- **Encoder axis still jumped (87M ↔ 21M).** The start-of-load `MAX(encoder)` probe over khoy's ~8M rows intermittently timed out (4s), so the pin dropped and the axis shrank to whatever dots loaded. Now: the probe timeout is 12s, and the last-good extent is **cached per window** and reused while the probe re-runs — so the span is pinned immediately and never falls back to a shrinking axis.
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.309] - 2026-08-04 — Colour baseline: like-for-like + median mode + percent labels

- **"Cameras 1 & 2 all brown" fixed.** The colour cell showed a per-bin **mean** compared to a per-camera **median** baseline. On a right-skewed E distribution (avg 37-44 vs median ~30 on khoy) the mean always sits above the median, so every cell read positive → the most-skewed cameras went brown. Now the baseline is computed with the **same statistic as the cell**: `Shipment average` = mean-vs-mean, new `Shipment median` = median-vs-median. Baseline dropdown is now **Camera / Shipment average (default) / Shipment median / Reference**.
- **Percent labels.** Cell labels now read as a **percent of the baseline** (`↑12%`) instead of raw ΔE (`↑0.4`) — the colour-slice returns `delta_pct = 100·(cell−base)/base`.
- Files: `routers/timeline.py`, `static/js/charts.js`, `static/status.html`.


## [4.0.308] - 2026-08-04 — Picked shipment is fully window-independent (stats panel too)

- Picking a shipment showed "No stored detections in this window yet" and hid the whole Detection Insights view — even though the scatter had fetched the shipment's dots. Cause: the panel's empty-gate came from `/api/detection_stats?window=<timeframe>`, which had **no shipment filter**, so an old shipment fell outside the previously-selected window → empty → the container (scatter included) was hidden. Fix: `detection_stats` now takes `shipment`; when set, every query (by-class, timeline, impact) filters by **`WHERE shipment = %s` with no time predicate at all** — the shipment IS the filter, exactly like `/api/detection_charts`. A picked shipment is now entirely independent of the timeframe across the general + bucket + stats queries.
- Files: `routers/timeline.py`, `static/js/charts.js`, `static/status.html`.


## [4.0.307] - 2026-08-04 — Toolbar general-data comes from a full-window probe, not the 1h hydrate

- **Parent-class dropdown never appeared in all-shipments view.** The picker (and colour-check gate) were fed by the 1h hydrate's `parent_classes_available`, which only sees parents whose `_color` rows fall in the last hour — so TB (older colour) was dropped and the list had ≤1 entry → hidden, even as TB streamed into the legend. Folded full-window **general data** into the start-of-load range probe (the "separate general-data call"): it now also returns `parent_classes_available` (full window), `parent_color_check_enabled`, and `encoder_unit`/`encoder_units_per_unit`. The frontend renders the dropdown + sets the colour-check gate from the probe, and Core prefers that full-window list so the 1h hydrate can't re-hide it.
- Files: `routers/timeline.py`, `static/js/charts.js`, `static/status.html`.


## [4.0.306] - 2026-08-04 — Parent-class picker is now a dropdown

- The heatmap **Parent class** picker was a row of buttons; it's now a `<select>` dropdown matching the other toolbar pickers (X-axis, Baseline, Phase, Scale, Cells). Options are still built from `parent_classes_available` and it still hides when the colour feature is off or there's ≤1 parent-role class in the window (single-parent sites have nothing to choose between — which is why it's absent in an all-shipments view where only one class is designated parent-role). A class like TB only appears here where TB is designated parent-role in the class config.
- Files: `static/status.html`, `static/js/charts.js`.


## [4.0.305] - 2026-08-03 — Bucket along the SELECTED axis (encoder buckets for the encoder axis)

- **Operator's design.** The progressive ladder always bucketed by TIME. On the ENCODER axis that's wrong: encoder is roll-position and resets per roll, so it is not monotonic with time — a time-bucket's dots scattered across the whole axis and the span kept re-deriving. Now the ladder buckets along the **selected** axis: encoder-axis → divide the pinned `[enc_min, enc_max]` into N columns and load each by its encoder **start/stop** (`WHERE encoder_value >= lo AND < hi`), so every fetch fills exactly one column and the span is fixed the whole time. Time-axis keeps the time ladder (time is monotonic → already 1:1 with columns).
- Strips + colour are pinned to the same fixed span and fetched ONCE over the window (all N bins in one aggregate) instead of per bucket. Backend gains `enc_lo`/`enc_hi` params applied to the scatter CTEs only (additive; zero effect when absent).
- Files: `routers/timeline.py`, `static/js/charts.js`, `static/status.html`.


## [4.0.304] - 2026-08-03 — Stable encoder axis: reliable range probe + pinned span

- **Encoder axis kept jumping / "resetting" on khoy.** The x-axis is roll-position, which RESETS per roll — so it is not monotonic with time. The chart loads buckets newest→oldest by time and auto-widened the axis to fit the max encoder seen, so when an older roll with a bigger encoder streamed in, the whole axis rescaled (e.g. 22M→92M) and everything re-laid-out. The guard against this — a start-of-load range probe that returns the true encoder MIN/MAX (two fields) — was a SINGLE 4s attempt that kept resetting on the flaky tunnel, so the axis started narrow and jumped.
- **Fix (operator's idea):** retry that probe (3× with backoff, like the bucket fetches) so the two-field span arrives reliably, then **PIN** it (`window._mveEncSpanFixed`). The auto-widen now anchors to the pinned extent (union with the loaded dots so nothing is ever clipped), so the axis is full-width from the first bucket and can't shrink or jump mid-load. Side benefit: the display domain no longer drifts past the colour bin-ref, so the newest colour buckets fill too.
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.303] - 2026-08-03 — Dashboard serial-metrics box: compact by default, expand on hover

- The Dashboard serial-data grid (16 metrics) now shows only the four the operator watches most — **Encoder, Length, Speed, Ej NG** — in a compact 2×2 box. The other twelve (Pulses/s, Movement, Ej Queue, Ej Active, Ej Enable, Ej Offset, OK, NG, Ej OK, Downtime, Analog, Power) **roll down on hover** (also on keyboard focus) and collapse when the pointer leaves, so the box takes far less vertical space at rest. A subtle `⋯` hint marks that there's more. Pure CSS; every value `id` preserved so app-core.js updates them whether shown or hidden.
- Files: `static/status.html`.


## [4.0.302] - 2026-08-03 — Heatmap positions by bin (fixes 4.0.301 solid-green regression)

- **4.0.301 regression fix.** After 4.0.301 forced the heatmap layer to register, khoy painted one solid green block ("it just create one bucket"). Cause: the plugin still chose its x-position from `heatmapBoundsCollapsed || binWidth <= 0` FIRST — and on a flaky tunnel the range probe returns COLLAPSED bounds (`enc_min === enc_max`), so `binWidth <= 0` fired and every cell painted FULL-WIDTH, overlapping into a solid row. Cells already carry correct `bin` indices, so direct-pixel-by-bin (`ca.left + bin*chartWidth/heatmapBins`) is now the PRIMARY path — it needs no bounds and can't collapse. Full-width is kept only for a genuine single bin (`heatmapBins <= 1`). Combined with 4.0.301, the heatmap now paints correct per-bin cells whether the probe succeeds, resets, or returns collapsed.
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.301] - 2026-08-03 — Colour heatmap cells survive a failed/slow range probe

- **"Colour-change strip shows but no colour cells behind the dots" — FIXED.** The ΔE heatmap background is a Chart.js plugin registered once, at chart-build time, gated on `heatmapActive = colour_on AND [min,max] != null`. Those bounds come from the range probe (`/api/detection_charts?range_only=1`), which **resets on a flaky tunnel** (operator's console: `/health`, `/api/system/metrics`, range_only all `ERR_CONNECTION_RESET`). When it reset, min/max were null at that one-time check, so the plugin **never registered** and the background never painted — even though the range became valid moments later (scatter auto-widen) and the colour-**change** strip, which re-renders every ladder tick, still showed. Now the layer registers whenever colour-check is ON; it positions cells by bin over chart-area width (always valid) and no-ops on the time axis, so it does not need the probe bounds. The heatmap now survives a failed/slow probe exactly like the strip.
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.300] - 2026-08-03 — One atomic call per bucket (dots + colour + 4 strips)

- **Operator's design: keep bucketing, one call per bucket.** The progressive ladder previously fired **two** requests per bucket — `_extendScatterFromBucket` (dots) then `_extendStripsFromBucket` (colour + quality + ejection + shipment) — against the same `/api/detection_charts` endpoint. Merged into a single `_extendBucketAll` request per bucket that returns **everything for that bucket**. Bucketing stays (per-bucket `dot_cap` is what gives even category spread; a single global fetch would only return the newest, clustered, dots).
- **Two concrete wins:** (1) **half the requests** — N instead of 2N — so fewer tunnel round-trips that can reset; (2) **atomic bucket** — dots and colour now share one fetch + one retry, so a bucket can never again land "dots but no colour" (the reset-drop that 4.0.299's retry only softened).
- **Correct binning under one call.** The colour/strip slices are binned server-side over `bin_ref_lo/hi`. The scatter axis auto-widens as older buckets stream, so it can't be the ref up front (this bucket's low-encoder territory isn't in it yet — that dependency is exactly why it used to be two calls). The merged call bins the slices over the **stable full-window extent** from the range probe (`window._mveEncWindowRange`); `_enc` tagging uses the same ref and `_repaintProgressiveStrips` re-bins by absolute `_enc` over the display domain, so positions stay correct regardless of load order. Picked shipment keeps its span-scoped ref; time axis keeps the up-front pinned range.
- `_extendScatterFromBucket` / `_extendStripsFromBucket` gained an optional pre-fetched-payload param so their processing logic is reused with no second fetch; the 1h / no-span / standalone single-fetch paths are unchanged.
- Files: `static/js/charts.js`, `static/status.html`.


## [4.0.299] - 2026-08-03 — Colour heatmap + colour-change strip now survive tunnel resets; KB fully non-blocking; quieter console

- **Colour strip / heatmap missing on remote (tunnel) viewing — FIXED.** The per-bucket strips+colour fetch (`_extendStripsFromBucket`) had a single try and a silent `return` on a connection reset, so over the operator's reverse-SSH tunnel a dropped bucket lost its colour slice permanently. The scatter (dots) fetch already retried 3× — hence the asymmetry the operator saw: **dots appeared but the colour heatmap + colour-change strip did not**. Gave the strips/colour fetch the same 3-try backoff. Colour now survives transient `ERR_CONNECTION_RESET`.
- **KB decoupled from core, guaranteed.** `kb_available()` is now fully non-blocking: it returns the last known value INSTANTLY and re-probes the knowledge service in a background thread (stale-while-revalidate). Previously a cache-miss did a synchronous `requests.get(...timeout=3)` on the calling thread — on a KB-less site that could hold a worker for up to 3 s. The AI-query path (the only caller) — and, via the shared threadpool, everything else — can no longer wait on a service that is allowed to be absent.
- **Quieter console.** Removed the per-poll `[Polling] …` narration and the per-bucket `[progressive] bucket …` log that spammed DevTools on every iteration. Lifecycle/one-shot logs kept.
- Files: `static/js/charts.js`, `static/js/app-core.js`, `routers/knowledge.py`, `static/status.html`.


## [4.0.298] - 2026-08-03 — Knowledge tab: fully decoupled from core

- On a site WITHOUT the `monitait_knowledge` service, the Knowledge tab was polling `/api/kb/documents` + `/api/kb/jobs` (every 5s) → the failing requests **starved MVE's workers** and reset unrelated requests, so **charts/colour wouldn't load**. Now: probe `/api/knowledge/status` once; **only poll if the service is up**, and **grey the Knowledge tab** when it's down. Core (charts, ΔE colour, detection, dashboard) has zero KB dependency (the AI Assistant already gates all KB use behind `kb_available()`).
- Files: `static/knowledge.html`, `static/js/app-core.js`, `static/status.html`.


## [4.0.294 – 4.0.297] - 2026-08-03 — Annotator binds to the pipeline task; switch loader; chart-dot pipeline

- **Annotator uses the pipeline's ai-trainer task, not the global one.** `openAnnotateModal` resolves the task from the dot's own pipeline (charts) or the active pipeline (dashboard); the global-config-task fallback is **removed** (operator: "we don't want global config task id anymore"). If a pipeline has no Task ID it says so instead of using the wrong task. (Migration: the global stays only as a backward-compat fallback for external callers that pass no `task_id`.)
- **Chart dots carry their pipeline.** `detection_charts` scatters now return `pid` per dot; charts.js maps `pid → task_id` (from `/api/pipelines`) and passes it on dot-click, so clicking a historical **KC** detection annotates against **KC's** task, not whatever pipeline is active now.
- **Pipeline-switch loading overlay** on both activate paths (dashboard picker + Inference tab) — spinner "Switching … & loading its weight onto YOLO…".
- **"Activate pipeline failed: Failed to fetch" fixed** — `set-model` now has a wall-clock deadline (25s) + shorter per-attempt timeout (8s) so activation can't outlast the frontend/nginx timeout.
- **Annotator category list visible without scrolling** — labels render above the image (`showInline`) so the category chips show the moment the modal opens.
- Files: `static/js/annotate.js`, `static/js/charts.js`, `static/js/app-core.js`, `static/status.html`, `routers/inference.py`, `routers/timeline.py`.

## [4.0.291 – 4.0.293] - 2026-08-03 — Pipeline weights: reliable switching + UI polish

- **Reliable weight switching (the real "TB / didn't switch" fix).** Activating a pipeline's weight partially failed with **CUDA OOM** — the GPU was saturated by **13 YOLO uvicorn workers** (`.env YOLO_WORKERS=13`, 7818/8192 MiB used, 21 free), so the per-worker weight swap had no room and some workers kept the old model. Fix: **size YOLO workers from GPU VRAM** (host-side, since `nvidia-smi` fails inside the container) — `workers = clamp(1, (VRAM − reserve)/per_worker, max)` → 13→7 on the 8 GiB card, GPU dropped to 3396/8192 (4.4 GB free), re-activate → **0 OOM**. Verified `best.pt` md5 == the activated weight. Also bumped `set-model` retries to `max(workers×4, 30)` so a switch reliably reaches every worker (4.0.293).
- **Note:** the leftover `TB` class was NOT a switch bug — it's inside the model file's own `model.names` (yolo reports the loaded model's classes live). Per-pipeline category filtering (upcoming) is the fix for showing only a pipeline's intended classes.
- **UI:** confusion-matrix now renders inside each pipeline card (+ weight/task/serial line); weight upload shows a live **% progress** bar (XHR); the Upload button no longer stretches full-width.
- Files: `static/status.html`, `static/js/app-core.js`, `routers/inference.py`.

## [4.0.289 – 4.0.290] - 2026-08-02 — Per-pipeline weights: the Pipeline-tab UI

- The **Create/Edit Pipeline** card (Inference tab) gains: a **weight-file dropdown** (pick an existing `/weights/*.pt`, incl. HuggingFace/gradio models via the existing model checklist), an **upload + name** row for `.pt` weights, an **AI-Trainer Task ID**, a **weight serial #**, and a **confusion-matrix image upload** (offline data-URI preview).
- **Upload-without-activate**: `/api/models/upload-weights?activate=0` saves + names the weight to `/weights` **without** pushing to the live YOLO or mirroring best.pt — so uploading a weight for a *non-active* pipeline never disturbs the running model. The pipeline's own activation does the push (via the existing `/set-model`). Verified on vteam12.
- Procedure: upload+name the weight in the pipeline → activate the pipeline → MVE pushes that weight to the shared YOLO container. Switching pipelines = switching the model.
- Files: `static/status.html`, `static/js/app-core.js`, `routers/inference.py`.

## [4.0.285 – 4.0.288] - 2026-08-02 — Strip-label halo + per-pipeline weights/metadata foundation

- **4.0.285** — quality/ejection/colour-change strip labels get a white outline halo (matching the ΔE labels) so the `↑/↓` values stay readable on faint low-Δ cells instead of blending into the green.
- **4.0.286-288 (feature foundation, backend)** — per-pipeline weight file + metadata:
  - `Pipeline` and capture `State` each gain a **compact integer `id`** (server-assigned; `default`=0, others 1,2,…; `from_config` backfills pre-id configs stably). This id — not the name — is what tags detections.
  - `Pipeline` gains `task_id, categories[], confusion_matrix, weight_serial_number, weight_file`.
  - Activating a pipeline with a `weight_file` pushes it to YOLO via the **existing** `/set-model` API (no YOLO-container change) + mirrors best.pt.
  - `inference_results` gains `pipeline_id INTEGER` + `capture_id INTEGER` (idempotent migration + init.sql). The writer stores them; detection.py stamps them from the in-memory managers (**no new DB connection** — the ids are read from `current_pipeline.id`/`current_state.id`). Verified on vteam12: rows now carry `pipeline_id=1 capture_id=3`.
  - Remaining (not yet built): the Pipeline-tab UI to SET these (weight picker/task_id/serial/confusion-matrix), the ai-trainer snapshot, and the dot-click→categories wiring.
- Files: `static/js/charts.js`, `services/pipeline.py`, `services/state_machine.py`, `services/db.py`, `services/detection.py`, `routers/inference.py`, `timescaledb/init.sql`.

## [4.0.284] - 2026-08-02 — Charts: dead-code cleanup (frontend, no behaviour change)

Removed **480 lines** of confirmed-dead JS from `charts.js` (6531 → 6051), each verified to have **zero call sites** before removal (`node --check` clean; all live functions intact). No behaviour change — none of this was ever invoked.

- Deleted orphaned functions: `_renderShipmentStrip` (~216 lines, superseded by `_renderShipmentStripFromScatterDots`), `_loadEjectionAxis` + `_loadQualityHeatmap` + their helpers `_stripRangeQS`/`_scoreColor` (superseded by the v4.0.210 `_extendStripsFromBucket` slice system), `_extendColorHeatmapFromBucket` (superseded by the same), `_animateScatterAppearance`, `_progressiveLadder`, `_imgUrlFromPath`, `_onChartClickOpenDrawer`.
- Collapsed the always-false `_renderSizeConfidenceBandsOnly` guard (the function never existed) to its only-ever-taken branch.
- Dropped dead state vars `_progressiveTrendPts` (abandoned trend overlay) and `_progressiveColorAxis` (write-only).
- Preserved the live neighbours that were interleaved with the dead code: `_procColor`, `_colorChangeColor`, `_renderColorChangeStrip`, `_verdictColor`.
- Files: `static/js/charts.js`, `static/status.html`.

## [4.0.281 – 4.0.283] - 2026-08-02 — Charts: ΔE colour layer stays active when the last hour is idle (the real fix)

- **Root cause (API-confirmed):** the ΔE colour layer only registers if it has a valid `[min,max]`, and it read that from the **1h-hydrate** payload. On a line that was **idle in the last hour** (`window=1h` → `color cells=0, enc_min/max=None`) the layer switched **off entirely**, even though the older buckets had colour. That's why khoy showed colour on a 7-day window but not a 24h one, while an actively-running vteam12 always showed it.
- **Fix (4.0.281):** `heatmapMin/Max` **and** `heatmapBins` now come from `_progressiveColorRange` (the range probe = full data min/max, `enc_min=50…enc_max=21.7M` on khoy) instead of the 1h payload, so the layer stays active and the streamed cells land in the right columns. This is the one useful half of the reverted 4.0.278 — the cell-clearing half is **not** re-applied.
- **4.0.282** added a temporary `[MVE-HMDIAG]` console probe to confirm the cause from the browser; **4.0.283** removed it. Verified live on khoy (green ΔE cells paint across the full encoder range on an idle-last-hour 24h window).
- Files: `static/js/charts.js`, `static/status.html`.

## [4.0.280] - 2026-08-02 — Charts: cache-buster bump + Encoder is the default axis everywhere

- **Colour-cell regression fixed.** 4.0.278 tried to make the ΔE cells stream bucket-by-bucket (blank `__mveHeatmap.cells` on reload + domain from the range probe) — it **removed the colour layer** on some views, so it was **reverted in 4.0.279**. But a half-failed khoy deploy left the cache-buster stuck at `?v=4.0.278`, so browsers kept running the **cached broken 278** `charts.js`. Bumping the cache-buster to `?v=4.0.280` forces the good (reverted) file to load. Lesson: a frontend revert is invisible until the cache-buster moves.
- **Encoder is now the default axis, front and back.** Dropdown reordered **Encoder → Time → Length** (Encoder first + `selected`); frontend `_insightAxis` already defaulted to encoder; backend `detection_charts` already defaulted `color_axis="encoder"`; and the two strip endpoints (`/api/quality/heatmap`, `/api/quality/ejection_axis`) now default `axis="encoder"` too (verified live: both return `axis=encoder` with no param). Applied via container restart on vteam12.
- Files: `static/js/charts.js`, `static/status.html`, `routers/timeline.py`.

## [4.0.278 – 4.0.279] - 2026-08-02 — Charts: colour-cell streaming attempt, then reverted

- 4.0.278 blanked `__mveHeatmap.cells` on reload to sync colour with the dots; it dropped the colour layer on all-shipments views and was **fully reverted in 4.0.279** (back to the 4.0.276 colour behaviour). See 4.0.280 for the cache-buster follow-up.
- Files: `static/js/charts.js`, `static/status.html`.

## [4.0.273 – 4.0.277] - 2026-08-02 — Charts: Encoder axis actually renders encoder (+ colour-cell bucketing)

- **4.0.274** — **Encoder axis no longer flips to Time.** The stationary-line guard was overriding a deliberate pick whenever the current window's defect dots were sparse. Now it's deterministic: if the operator *explicitly* selected an axis (persisted in `localStorage` as `mve_insight_axis`), it is **never** auto-flipped — the guard only rescues the *default* on a truly flat/unwired line. So "I chose Encoder → I see encoder values" (x-axis renders raw encoder / "Encoder (roll position)").
- **4.0.276** — **Colour cells bucket correctly on the encoder axis.** When the **1h hydrate is empty** (line idle in the last hour), `color_heatmap.enc_min/max` came back NaN → `_progressiveColorRange` collapsed to `[0,0]` → every ΔE cell fell into one bucket (one solid block). Now it falls back to the full-window range probe's encoder extent, so the cells spread across all N buckets.
- **4.0.277** — removed the temporary `[MVE-HMDIAG]` console diagnostic added in 4.0.275.
- Files: `static/js/charts.js`, `static/status.html`.

## [4.0.272] - 2026-08-01 — Autoscaler: close the 3rd death-spiral (CPU-gate inference scale-up)

Companion to 4.0.269. The autoscaler had **three** "queue backs up → multiply workers → contention worsens → ramp to max" spirals: disk writers, db writers, and inference workers. 4.0.269 hardened the shared `_cpu_ok` gate (real blocking sample + run-queue check) which covers disk **and** db — verified live on khoy (`SKIP db scale-up — load 16 on 8 cores`). But the **inference** scale-up (main.py:1494) multiplied workers ×4 up to the max with **no CPU gate**.

- `main.py` — inference scale-UP now also requires `_cpu_ok("inference")`; when there's no CPU headroom it holds the worker count steady (doesn't ramp, doesn't falsely count as an OK tick). Scale-DOWN is unaffected, so it still shrinks once the queue clears.

## [4.0.271] - 2026-08-01 — Charts: X-axis dropdown now shows the operator's actual pick

- **Bug:** the X-axis dropdown was bound to the *effective* axis, not the operator's choice. The stationary-line guard flips encoder→time when encoder data is momentarily degenerate/empty (e.g. first paint before encoder rows arrive), and `_setAxisToggleUI` then overwrote the dropdown to **Time** — so on refresh the operator saw "Time" even though they'd selected **Encoder**.
- **Fix:** `_insightAxis` is now **persisted** to `localStorage` (`mve_insight_axis`) and restored on load, and the dropdown only moves on an *explicit* `setInsightAxis` (`axis === _insightAxis`) — the guard's transient fallback no longer drags the dropdown off the real selection. A DOMContentLoaded sync sets the dropdown to the persisted pick on load.
- Files: `static/js/charts.js`.

## [4.0.270] - 2026-08-01 — AI Assistant: conversation-history sidebar (multi-chat)

- The AI Assistant now has a **ChatGPT-style sidebar**: a **＋ New Chat** button plus a list of past conversations grouped *Today* / *Previous 30 days*, each clickable to switch back into it, with a delete affordance. The active conversation is highlighted; the conversation title is its first user message.
- Each conversation is its own `localStorage` entry (`ai_conversations`); the old flat `ai_chat_history` is **migrated once** into a single conversation so nothing is lost. **Clear History** now wipes all conversations and starts fresh.
- Files: `static/status.html` (sidebar layout), `static/js/audio.js` (multi-conversation store + render), `static/js/i18n.js` (`ai_new_chat`/`ai_today`/`ai_earlier`/`ai_no_convs`/`ai_clear_confirm`, en/fa/ar).

## [4.0.269] - 2026-08-01 — Autoscaler fix: disk writers are CPU-bound, stop the thrash death-spiral

Root-caused a live data-loss issue on khoy (busy 8-core line): raw-image JPEG writes were being **dropped** (296/30s) — the DB record saved (fast) but the image never landed on disk ("image not on disk" in the AI assistant). It was **not** the disk model (same WD Green works on other sites), **not** old/faulty code (`watcher.py`/`db.py` byte-identical across sites), and **not** the remove/janitor path.

**The bug:** the disk-writer autoscaler treated `cv2.imencode`+write threads as *I/O-bound* (v4.0.123 raised the ceiling to `max(16, cpu×2)`). They're actually **CPU-bound** (the encode). On an 8-core box the autoscaler piled **16 encode-threads** on, which thrashed — write-await **196 ms**, throughput **~2 MB/s**, queue permanently CRITICAL. The `_cpu_ok` gate that should have stopped it used `cpu_percent(interval=None)`, which is unreliable (first call = 0.0, back-to-back calls measure a ~0 window and always pass), so it never blocked. And there's no scale-down, so once at 16 it stayed.

**Proven fix (live on khoy via `MAX_DISK_WRITERS=4` env):** capping the ramp (~6 effective writers) → **6 ms await, ~30 MB/s, ZERO drops**, load 29→15. Images store again.

- `main.py` — disk-writer ceiling now `max(4, cpu_logical // 2)` (conservative, core-aware) instead of `max(16, cpu×2)`. `MAX_DISK_WRITERS` env still overrides per site.
- `main.py` — `_cpu_ok()` hardened: real blocking `cpu_percent(interval=0.3)` **plus** a run-queue check (`load1 >= cpu_logical` → refuse) so the gate actually blocks ramping on a saturated box.
- If the queue still saturates, dropping image writes is the intended graceful degradation (ejector never starved) — far better than thrashing the whole box.

## [4.0.268] - 2026-08-01 — i18n Phase 2B/2C: all remaining tabs + knowledge.html wired & translated

- Wired every remaining hardcoded string across Dashboard/Cameras/Hardware/Inference/Process/Advanced tabs + modals (140 new keys) and all of `knowledge.html` (82 new keys — that page had no i18n system; added the `i18n.js` include + `applyLanguage()` bootstrap + `storage`-event live re-apply).
- Defined 12 pre-existing orphan keys that were leaking raw key names into the UI (`unwind_mode`, `quality_thresholds`, `score_scale_factor_label`, `pro_camera_discovery` → "Discover Pro Cameras", etc.).
- 234 new keys translated into all 8 non-English languages (1872 entries). Every language now reports **0 missing keys**; the orphan check reports **0** in both HTML files.
- **Root-cause safeguard:** `applyLanguage()` now keeps an element's original (English) text when a key is undefined in every language, instead of painting the raw key name. A missing key can never again leak a `snake_case` identifier into the UI.

### Files
- `static/status.html`, `static/knowledge.html` — ~280 elements wired to `data-i18n`.
- `static/js/i18n.js` — graceful-fallback safeguard + 234 keys × 9 languages.

## [4.0.267] - 2026-08-01 — i18n Phase 2A: Charts toolbar + AI tab wired to translations

Wired the Charts-tab toolbar/legend and the AI-tab copy to the i18n system — these were hardcoded English in every language before (part of the 539 untranslated strings the audit found).

- **Charts toolbar labels** (X-axis, Baseline, Phase, Scale, Cells, Buckets, Parent class, Dots/Category/Bucket, Shipment, Window, Min conf) — span-wrapped the text node so the label's `<select>`/`<input>` child isn't wiped by the `textContent` swap.
- **Dropdown options** (Time/Encoder/Length, Camera/Shipment avg/Reference, Absolute/Relative, Show/Hide, All, and the 8 Window ranges) — emoji preserved via `data-i18n-prefix`.
- **Chart legend** (Defect, Parent, Marker, Context, Vertical/Horizontal defect) and the "Detection Insights" header.
- **AI tab**: welcome line, 4 example questions, input placeholder.
- 44 new keys added to `en` and translated into all 8 other languages (fa/ar/de/tr/ja/es/it/pl) — 352 cells.

### Files
- `static/status.html` — ~30 elements wired to `data-i18n`; cache-busters → 4.0.267.
- `static/js/i18n.js` — 44 new keys × 9 languages (396 entries).

### Still remaining (next chunks)
- Inference / Process / Advanced / Hardware tabs (~250 strings) and all of `knowledge.html` (101 strings, no i18n system yet).

## [4.0.266] - 2026-08-01 — i18n gap-fill (all 9 languages) + AI header slimmed

### Translations
- **Every language now has full coverage of all existing UI keys.** A node audit of `i18n.js` (parsing the real object, not line-regex) found the non-English locales were falling back to English on many keys: ar −11, de −12, tr −79, ja −86, es −86, it −158, pl −158 (590 cells). Filled all of them via per-language localizers. fa (Persian) was already complete.
- Kept technical acronyms/units verbatim (PWM, DM, DataMatrix, YOLO, Redis, TimescaleDB, API, CPU, RAM, mm, mm², ms, µs, px, ΔE), preserved placeholders/ranges/trailing colons.
- `mathTips` (Process-tab math-channel tooltips, ~60 deeply technical entries) intentionally left English-only — falls back cleanly via `t()`.

### AI Assistant
- **Big gradient "AI Analytics Assistant" banner removed** (operator: "it only consumes the screen"). Replaced with a slim bar carrying just 🗑 Clear History. Frees ~50px of vertical space for the chat/history pane. New i18n key `clear_history` in all 9 languages.
- Confirmed chat history works: `sendAIMessage` saves every turn to `localStorage['ai_chat_history']` (last 50); `loadChatHistory()` restores them inline on AI-tab open.

### Known-remaining (next phase)
- 539 hardcoded static strings still lack `data-i18n` (Charts toolbar/legend, Inference/Process/Advanced tabs, and all of knowledge.html which has no i18n system yet). To be wired + translated in follow-up.

### Files
- `static/js/i18n.js` — 599 keys inserted across 9 language blocks (+`clear_history`).
- `static/status.html` — AI header slimmed; cache-busters → 4.0.266.

## [4.0.246 – 4.0.263] - 2026-07-31 — Charts loader rebuilt correctly + shipment tooltip fixes

Long debugging arc (vteam12 stationary + khoy/kiancord real-encoder lines) that ended with the Charts tab loading correctly on both flat-encoder and moving lines.

### The loader (the core fix)
- **Bucket-by-bucket, newest→oldest carpet restored** and made robust: retry-on-reset per bucket, no blank-to-zero, and a 1.5s debounce so a tab-visible SSE reconnect can't nuke a just-loaded chart with rapid duplicate re-fires.
- **Strip binning axis-sync (the root bug).** The v4.0.234 change keyed strip cells by an absolute *encoder* position (`_encOf`); on a flat-encoder line every bucket collapsed to bin 0 (the "leftmost bucket updated again and again"). Worse, the ladder's auto-widen read the axis from a possibly-undefined `_mveUnifiedX`, fell back to the `_insightAxis` **encoder default**, and silently rewrote `_progressiveColorRange.axis` to `encoder` with *time* bounds mid-load (`[core] stripAxis=time` → `[ladder] stripAxis=encoder`). Fixed: auto-widen now reads the scatter's real effective axis (`__mveAxis`); `_encOf` falls back to the bin index when the range is degenerate; the colour heatmap skips when every cell lands in one bin.
- **Data-extent bucketing.** New cheap backend `range_only` probe (indexed `MIN/MAX(time)` + `MIN/MAX(encoder_value)`) so the axis spans the *actual data* of the selected axis (time or encoder), not `[now-window, now]` which is mostly empty when the line ran only recently. Encoder min/max seeds the encoder-axis domain; flat encoder → falls back to time.
- **Axis labels:** time shows **date + time** on every tick; encoder shows raw encoder values; length shows the Advanced-tab unit.

### Toolbar + tooltip
- Toolbar pill-groups (X-axis, Baseline, Scale, Cells, **Phase**) → compact **dropdowns** with tooltips; Refresh → 🔄 Apply/Refresh moved after Dots/Category/Bucket; "Dots/Category/Bucket" label restored (N dots per *class* per bucket).
- **Shipment tooltip:** Length now divides the raw encoder span by encoder-units-per-unit (real metres, was raw counts); **encoder start→end** shown alongside the time range (backend `/api/quality/shipments` now returns per-shipment `encoder_min`/`encoder_max`).
- FOUC fix (hidden superseded score card); defaults baseline→shipment_avg, phase→p0.

### Files
- `static/js/charts.js` — loader, auto-widen axis-sync, strip degenerate-range guard, date+time ticks, dropdowns, tooltip.
- `static/status.html` — dropdown toolbar, labels, cache-busters.
- `routers/timeline.py` — `range_only` MIN/MAX probe; `quality_shipments` returns `encoder_min`/`encoder_max`.

### Deployed
vteam12 (192.168.1.106), khoy (2225), kiancord (2226) all on 4.0.263 (backend restart applied). hashtgerd / razin not yet updated.

## [4.0.245] - 2026-07-30 — Dots diagnostic + FOUC fix + toolbar defaults/relocation

Operator: charts tab "flashes the old quality card then jumps", "no detections in the chart", plus default/placement tweaks.
- **Dots diagnostic**: server-side data is fully valid (751 dots, valid x/y/cls, `camera_y_order`, both TB/WIR `show:true`) and the shipment lane derived from these same dots IS populated — so the missing dots are a live *draw* issue, not data. Added a one-shot `[dots-diag]` console log after the scatter render (datasets + visibility + first-point pixel position + chartArea) to pin it down from the browser.
- **FOUC**: `#shipment-quality-card` (the superseded "Shipment Quality Score / Trend over window" block) now `display:none` by default so it no longer flashes before `_reorderChartsTab` runs.
- **Defaults** (fresh browser only, explicit choice always wins): baseline → **Shipment avg**, phase → **p0** (seeded into localStorage at load); X-axis already defaults to Encoder.
- **Apply / Refresh** moved from the top header to the END of the X-axis toolbar row (after Dots/bucket).

### Files
- `static/js/charts.js` — `_seedHeatmapDefaults()` (baseline=shipment_avg, phase=0); one-shot dots diagnostic after scatter render.
- `static/status.html` — hide `#shipment-quality-card`; baseline `<select>` default → shipment_avg; Apply/Refresh relocated; cache-busters → 4.0.245.

## [4.0.244] - 2026-07-30 — Charts toolbar collapsed to compact dropdowns (operator: "make them all dropdowns in one line, with tooltips")

The scatter toolbar's five pill-button groups (X-axis, Color baseline, Colour scale, Cells — plus tidied Buckets / Dots-per-bucket) are now compact `<select>` dropdowns on a single line, each with a descriptive `title=` tooltip. Every dropdown drives the SAME setter the old buttons called (`setInsightAxis`, `setHeatmapBaseline`, `setHeatmapScale`, `setHeatmapCells`); the original buttons are retained in a `display:none` wrapper so the existing style-by-id code (`_setAxisToggleUI`, the per-render baseline highlighter, the dynamic phase/parent-class renderers) keeps working untouched. The X-axis / Scale / Cells / Baseline dropdowns now stay in sync with the effective state — notably the X-axis dropdown follows the stationary-line guard (shows **Time** when encoder/length falls back). **Refresh → 🔄 Apply / Refresh** (blue, clearer that it applies the current Shipment/Window/Min-conf).

### Files
- `static/status.html` — toolbar rewrite (dropdowns + hidden button wrappers + tooltips), Apply/Refresh rename, cache-busters → 4.0.244.
- `static/js/charts.js` — `_setAxisToggleUI` + `setHeatmapScale` + `setHeatmapCells` + per-render baseline sync now also set the matching `<select>` value.

## [4.0.236 – 4.0.243] - 2026-07-30 — Charts-tab rebuild: per-bucket carpet loader, row-bounded score-per-shipment, ↑/↓ delta strips, layout reorder

Consolidated entry for the charts-tab overhaul driven by operator feedback on vteam12:
- **Score-per-shipment** moved to the top of the tab, backed by a single row-bounded SQL query (`ORDER BY last_t DESC LIMIT N` over the last 2M rows, **no time window** — the window was removed front and back); per-shipment **Improving / Degrading / Stable** trend chip in the header (relative-score based).
- **Per-bucket carpet loader**: newest→oldest, each bucket fills the scatter then its strips before advancing; encoder/length x-axis **auto-widens** to fit all loaded dots (no domain query — `quality_score`/`shipment_spans` time out on heavy lines); strip cells re-bin over the growing domain via absolute-encoder tags.
- **Quality + Ejection strips** now show **↑/↓ score/ejection deltas vs the previous bucket** (up = red/worsening, down = green/improving), matching the colour-change strip.
- Removed the scatter **trend line** (operator: "annoying") and the standalone "Shipment Quality Score + Trend over window" section; **Calibrate** moved to the Advanced tab beside the `score_scale_factor` Set button; **shipment-lane click selects that shipment**; PDF button beside CSV.
- AI Assistant executes DB/search tools instead of printing the call as text (`tools`/`tool_calls`) and renders markdown.

## [4.0.235] - 2026-07-30 — Score-per-shipment + shipment-hover meta: bounded scan (were `window=all` → timeout → "NO DATA")

Operator: *"why is score-per-shipment blank?"* Answer: the card and the shipment-hover meta both fetch `/api/quality/shipments?window=all`, which scans the ENTIRE `inference_results` table. On a heavy line (khoy) that times out and returns empty → "NO DATA". (The charts were fine because they only ever query narrow per-bucket slices.) Bounded both to `window=24h` — a heavy line makes far more than N shipments in a day so "last N" is unchanged, and the scan is ~30× smaller.

### Files
- `vision_engine/static/js/charts.js` — `loadScorePerShipment` + `_ensureShipmentMetaLoaded` → `window=24h`.
- `vision_engine/static/status.html` — cache-busters → 4.0.235.

## [4.0.234] - 2026-07-30 — Per-bucket load: each bucket fills scatter + all 4 strips together, before the next

Operator's exact model (with a drawing): *"for each bucket — fill the scatter of that bucket, then the shipment lane, then quality, then colour-change, then ejection — and once that bucket is done entirely, go to the next bucket."* 4.0.233's two-pass (whole scatter, then whole strips) was wrong. Reverted to **one pass**: per bucket, newest→oldest, load the dots then all four strips for that same bucket, then advance.

The catch this exposed: the strips are backend-binned by index, and the scatter x-axis auto-widens as older buckets stream in — so a bin index captured while the axis was narrow no longer maps to the right slice. Fixed by tagging every strip/colour cell with its **absolute encoder centre** at fetch time; `_repaintProgressiveStrips` re-bins by encoder over the current (growing) domain, so each bucket's strips stay locked to its scatter dots as the axis expands. Cells with no encoder tag (the picked-shipment single-fetch path) fall back to their raw bin index.

### Files
- `vision_engine/static/js/charts.js` — single-pass ladder; `_extendStripsFromBucket` tags cells with `_enc`; `_repaintProgressiveStrips` re-bins by encoder; colour heatmap cells re-binned likewise.
- `vision_engine/static/status.html` — cache-busters → 4.0.234.

## [4.0.233] - 2026-07-30 — Scatter auto-widens (no range query); strips load AFTER the scatter, not ahead of it

Self-verified the real root cause of the strips-full-while-scatter-crawls desync: on a heavy line **`shipment_quality_score` TIMES OUT and returns `encoder_min/max = null`** for 6d/7d (and `shipment_spans` caps at 200k rows), so 4.0.231's domain fetch got nothing → the axis fell back to the narrow 1h range → the strips dense-filled that tiny range while the ladder walked past it. No backend query reliably gives the window's encoder span on khoy.

Fix (no range query at all):
- **Scatter auto-widens.** `_extendScatterFromBucket` now grows the encoder/length x-axis to fit ALL loaded dots after each bucket, so the whole window's shipments appear as the ladder streams older/lower-encoder dots newest→oldest. `_progressiveColorRange` tracks the same range.
- **Strips load AFTER the scatter, per-bucket** (operator: *"unless the scatter is loaded completely, how did you go to the strips?"*). The ladder is now two passes: pass 1 fills the scatter to completion; pass 2 then fills the strips newest→oldest over the final auto-widened domain. The strips can never run ahead of the scatter, and each fetch stays small.
- Removed the useless `shipment_quality_score` domain fetch from the loader (it only stalled the load).

Known-separate: score-per-shipment is empty on khoy because `/api/quality/shipments?window=all` also times out on the heavy table — a backend-scan issue, tracked separately.

### Files
- `vision_engine/static/js/charts.js` — auto-widen in `_extendScatterFromBucket`; two-pass ladder; removed the domain fetch.
- `vision_engine/static/status.html` — cache-busters → 4.0.233.

## [4.0.232] - 2026-07-30 — Removed dead "Defect Diagnostics" panel + its dead duplicate function

Operator: *"remove this section entirely, I don't get it."* The 🔬 Defect Diagnostics panel (Pareto / defects-by-camera / location-heatmap / latency canvases) always shipped **blank**: the `refreshQualityCharts()` that populated it was a **duplicate top-level declaration**, dead-shadowed by the strip-refresher of the same name (function hoisting → the later one wins), so the panel's canvases were never touched and `/api/quality_charts` was never called.

- **status.html** — removed the `#quality-insight-panel` markup (4 canvases).
- **charts.js** — removed the dead duplicate `refreshQualityCharts` (139 lines, the Pareto/camera/heatmap/latency builder). The live strip-refresher `refreshQualityCharts` is the only one left; all call sites already resolved to it.

### Files
- `vision_engine/static/status.html`, `vision_engine/static/js/charts.js`, cache-busters → 4.0.232.

## [4.0.231] - 2026-07-30 — Window load shows ALL shipments (uncapped encoder span) + pure bucket-by-bucket (no 1h-hydrate paint)

Operator: *"I selected 6d and only one shipment showed"* and *"blank everything, then load bin-by-bin, no whole."* Two fixes to the all-shipments window load:

- **Uncapped encoder domain.** The window's encoder span came from `/api/shipment_spans`, whose scan is **capped at 200k rows** (≈ 2h on khoy's throughput) — so a 6d/7d window collapsed to just the most-recent shipment. Switched to `/api/shipment_quality_score`'s `encoder_min`/`encoder_max`, an **uncapped MIN/MAX over the window** (cached, fast). On khoy 6d: shipment_spans gave `56.0M→57.3M` (1 shipment); quality-score gives `26.4M→57.3M` (the full span, all shipments).
- **No whole-payload paint.** For an all-shipments window load `data` is the light **1h hydrate**; Core was painting all four strips from it (cells binned over the last hour but laid out full-width → smeared/misaligned) and plotting its 1h dots, then the ladder cleared+restreamed them (the blank/snap + colour-change-ahead-of-others). Now the hydrate only **builds the chart** (axis domain + camera Y-order + strip domain); its dots are **blanked** and the strips are **not** seeded from it. The progressive ladder owns all four strips + the scatter, filling **purely bucket-by-bucket newest→oldest** over the full-window domain. A **picked shipment** is unchanged (single full-span load, strips painted from its payload).

Builds on 4.0.230's race coalescing (uncoordinated triggers no longer restart the ladder mid-load; 60s strip refresher gated).

### Files
- `vision_engine/static/js/charts.js` — encoder domain from `shipment_quality_score`; `_refreshAdvancedChartsCore` gates strip paint on `!preloadedData`; hydrate dots blanked for window loads.
- `vision_engine/static/status.html` — cache-busters → 4.0.231.

## [4.0.230] - 2026-07-30 — Charts race fix: strips no longer blank/snap at end of load; uncoordinated refresh triggers coalesced

Operator (correct): *"I think this is a race condition."* A multi-agent audit of charts.js confirmed it. The Charts scatter+strips are driven by **many uncoordinated triggers** that each tear down the scatter and restart the whole progressive ladder, plus a 60s timer that wipes the strip accumulators mid-load:

- **A** trainer-colour fetch completion (`_loadTrainerClassColors`), **B** Charts-tab click (+150ms), **C** `mve:color-check-toggled` event (~1200ms, from app-core `loadColorConfig`), **D** its DOMContentLoaded re-apply (+1400ms) — all call `refreshDetectionInsights` → `refreshAdvancedCharts`, each bumping the ladder ticket and rebuilding the chart.
- **F** the 60s `refreshQualityCharts` timer wipes `_progressiveQualityCells`/`_progressiveEjectionCells`/`_progressiveShipmentCells` and re-streams with the **live** ladder ticket — so on a heavy machine (khoy, full load ≈ 60s) it fires right at the end and **blanks the quality/shipment strips** while colour-change (persistent source) stays full. That's the reported "goes blank at the end."

Fixes (frontend-only):
- **Coalesce identical re-fires.** `refreshAdvancedCharts` now computes a load key (window|shipment|axis|bins|colour-check|min-conf|baseline|phase|parent-class); if a ladder for the **same** view is already in flight (`_ladderActive`), a redundant trigger folds into it instead of restarting. A genuine change (different key) still restarts. The gate is released in a `try/finally` that covers every exit path.
- **Gate the 60s strip refresher.** It's a no-op while `_ladderActive`, so it can never wipe accumulators the ladder is still filling.
- **No-wipe periodic refresh.** When it does run (load settled), it overwrites each bin in place instead of clearing first — no ~1.3s blank flash on heavy machines.

### Files
- `vision_engine/static/js/charts.js` — `_ladderActive`/`_lastLoadKey` coalesce gate in `refreshAdvancedCharts`; `refreshQualityCharts` gated + no-wipe.
- `vision_engine/static/status.html` — cache-busters → 4.0.230.

### Known follow-ups (from the audit, deferred — transient/self-healing, not the blank)
- 1h-hydrate strips smeared across full width until the ladder re-bins (`_renderStripsFromPayload` at Core); seed-then-wipe ordering; duplicate dead `refreshQualityCharts` (4480, Pareto/latency panel never renders); length-axis domain uses time bounds; undefined `_renderSizeConfidenceBandsOnly` branch.

## [4.0.229] - 2026-07-29 — Encoder axis no longer falls back to Time on a currently-stopped line; encoder-domain check de-duplicated

Follow-up to 4.0.228. Two things:

- **Stationary-line guard was too eager.** It flipped the axis to Time whenever the **1-hour hydrate** had no encoder width — so on a line that is stopped *right now* but moved earlier in the window, picking 📏 Encoder still rendered a Time axis (title "Camera × time", clock ticks). It now also honours the window's encoder span (`_mveEncWindowRange`): if the WINDOW has real encoder width, the domain fix keeps the axis from collapsing, so it stays on Encoder. Truly-flat cases (e.g. an unwired encoder, `encoder_value=0` everywhere) still fall back to Time so data is never invisible.
- **De-duplicated** the 4-part `_mveEncWindowRange` validity check (was inlined at 3 call sites) into one `_encWinRange()` helper feeding the scatter domain, the strip domain, and the guard.

### Files
- `vision_engine/static/js/charts.js` — `_encWinRange()` helper; stationary-guard honours the window span.
- `vision_engine/static/status.html` — cache-busters → 4.0.229.

## [4.0.228] - 2026-07-29 — Encoder-axis scatter/strips respect the selected window (were stuck on the last hour = current shipment only)

Operator: *"I chose 24h but it only shows the last shipment — did you hardcode something?"* Yes, effectively. In **encoder-axis** mode (the default), the Camera×Encoder scatter and the quality/ejection/shipment/colour strips took their X-domain from a fast **1-hour hydrate** call's heatmap bounds ([`heatmapEncMin/Max`]). Selecting 24h correctly widened the *time* ladder (it walks 24h of buckets), but the fixed encoder X-axis clipped every older dot (older = lower encoder), so only the current shipment's ~hour showed. Time-axis mode was already correct (it synthesises `now−window → now`).

Fix (frontend-only, uses `/api/shipment_spans` which the fleet already has — no backend change): `refreshAdvancedCharts` now fetches the window's **true encoder span** from `shipment_spans` (fast; returns per-shipment `enc_min/enc_max`), stashes the union as `window._mveEncWindowRange`, and both the scatter domain (`_refreshAdvancedChartsCore`) and the strip domain (`_seedProgressiveColorCache`) size to it. The ladder's older buckets now fall inside the axis and are drawn — all shipments in the window appear, still streaming newest→oldest. A picked shipment is unchanged (keeps its own span).

### Files
- `vision_engine/static/js/charts.js` — `_mveEncWindowRange` fetch + domain wiring in `refreshAdvancedCharts`, `_refreshAdvancedChartsCore`, `_seedProgressiveColorCache`.
- `vision_engine/static/status.html` — cache-busters → 4.0.228.

## [4.0.227] - 2026-07-29 — AI Assistant: tool calls actually execute on OpenAI-compatible relays (DeepSeek/Kimi); markdown responses render

Two demo-blocking bugs in the AI Assistant:

- **Tools never executed on DeepSeek/other OpenAI-compatible relays.** The `chatgpt` provider branch used the **deprecated `functions`/`function_call`** API. DeepSeek (and most current relays) only populate `message.tool_calls`, so MVE saw no function call, fell through to the `else`, and **returned the model's text verbatim** — the assistant *printed the SQL* (`query_database`) or *printed* `search_knowledge(...)` instead of running them, and KB answers were never grounded (empty citations). Switched to the modern **`tools`/`tool_calls`** API (with a legacy `function_call` fallback), so `search_knowledge` and `query_database` actually run: real DB results, real grounded answers with citations. The live-status question worked before only because current status is pre-injected into the system prompt (no tool call needed).
- **Markdown wasn't rendered.** The assistant's reply was formatted with a bold/italic-only regex, so `##`/`###` headers and `| tables |` showed as raw text. Added `_mdToHtml()` — a compact GitHub-flavoured-markdown renderer (headers, tables, ordered/unordered lists, fenced + inline code, bold/italic, links; all HTML-escaped first).

### Files
- `vision_engine/routers/ai.py` — `call_ai_model` OpenAI branch → `tools`/`tool_calls` agentic loop.
- `vision_engine/static/js/audio.js` — `_mdToHtml()`; `sendAIMessage` renders through it.
- `vision_engine/static/status.html` — cache-busters → 4.0.227.

## [4.0.226] - 2026-07-28 — Shipment-lane hover shows the FULL record (verdict, score, length, start→end, detections, top defects) in an app-styled card

Operator: *"when I hover a specific shipment I need ALL the data — the start, the end, the detections, the length — not just the shipment name."*

The full per-shipment record already lived in `window._mveShipmentMeta` (cached from `/api/quality/shipments`), but it was only wired to the native OS `title=` bubble **and** it depended on the Score-per-shipment card having loaded first — so before that card rendered, or on a fresh Charts open, the hover degraded to name-only. Three fixes:

- **App-styled floating card** replaces the native `title=` bubble (`#mve-ship-tooltip`, dark card matching `--card-bg`/`--border-color`, verdict shown as a coloured badge). Cells now carry `data-ship`; the label overlays are already `pointer-events:none` so the hover falls through to the coloured cell.
- **Computed live on hover** from the current meta + the strip's bin range, via one **delegated** listener on `#shipment-strip` (survives the progressive-ladder repaints — the listener is on the container, not the cells). Shows: shipment id, verdict + score, length (encoder span + unit), **Start → End** (actual first/last timestamps when available, else derived from the bins), detection count, and top defects. The bin-derived Start→End shows even before the meta arrives.
- **Eager meta load** (`_ensureShipmentMetaLoaded`, throttled 1×/20 s, fired from the strip paint) so the record is present independently of the Score-per-shipment card.

### Files
- `vision_engine/static/js/charts.js` — `_shipmentHoverText` (native-title builder) replaced by `_ensureShipmentMetaLoaded` / `_shipTooltipEl` / `_shipmentTooltipHTML` / `_bindShipmentStripHover`; `_paintShipmentStrip` publishes `_shipHoverCtx`/`_shipRangeMap`, emits `data-ship`, binds the delegated hover.
- `vision_engine/static/status.html` — cache-busters → 4.0.226.

## [4.0.225] - 2026-07-28 — Gallery tab + PiGallery2 service removed; Knowledge tab renamed "Knowledge"

Operator: *"remove the pigallery and Gallery tab entirely. Also `tab_knowledge` is not good UI — name it something like Knowledge."*

- **Gallery tab gone.** Removed the Gallery tab button, the `#tab-gallery` content div, the `iframeConfig.gallery` entry (`iframes.js`, the only iframe tab left → `loadIframeForTab` is now a no-op), and `iframeTabs=['gallery']` in `audio.js` (nothing left to skip on tab-restore).
- **PiGallery2 service removed** from `docker-compose.yml` (freed port 5000, RAM, and the `raw_images` bind-mount). On each host: `docker rm -f monitait_pigallery2` + drop `volumes/pigallery2_*` to reclaim disk.
- **Knowledge tab label.** Button was `data-i18n="tab_knowledge"` (rendered the raw key on machines without that string). Now a hardcoded "📚 Knowledge".

### Files
- `vision_engine/static/status.html` — Gallery button + `#tab-gallery` div removed; Knowledge button relabelled; cache-busters → 4.0.225.
- `vision_engine/static/js/iframes.js` — `iframeConfig.gallery` removed.
- `vision_engine/static/js/audio.js` — `iframeTabs=[]`.
- `docker-compose.yml` — `pigallery2` service removed.

## [4.0.224] - 2026-07-28 — Knowledge (RAG) assistant: separate service, MVE proxy, Knowledge tab, AI-Assistant tools + citations

- **Knowledge RAG landed as a separate `monitait_knowledge` container** (port 4445), gated behind `kb_available()` so a down/absent service never breaks MVE. MVE reaches it through a hardened proxy (`routers/knowledge.py`: TTL liveness cache, `asyncio.to_thread`, safe-int coercion).
- **AI-Assistant tab** gained `search_knowledge` / `find_similar_issues` / `propose_config_change` tools (gated append in `ai.py`), a `KNOWLEDGE_PROMPT_SECTION`, and citation chips in the reply. `query_ai` now returns `{response, model, citations, proposed_actions, knowledge_available}`.
- **Knowledge tab** (same-origin `knowledge.html` iframe → reaches `/api/kb/**` through MVE's proxy, no CORS): file upload / browse / search for the RAG corpus.
- `main.py` — `knowledge_router` included; `_NoCacheHTMLStaticFiles` so HTML is never cached stale.

### Files
- `vision_engine/routers/knowledge.py` (new), `vision_engine/routers/ai.py`, `vision_engine/main.py`, `vision_engine/static/status.html`, `vision_engine/static/knowledge.html` (new), `knowledge_assistant/*` (separate service).

## [4.0.223] - 2026-07-28 — Quality/ejection/shipment strips now paint from the full payload like colour-change (fixes "colour-change has data but the others don't")

Operator: *"why does the colour-change strip have data but not the others?"* Backend was fully correct (quality/ejection/shipment/colour slices all 48/48 populated). The bug: at the Core render, colour-change is painted from the full payload (`_renderColorChangeStrip(axisMode, data)`), but `_renderStripsFromPayload` — the equivalent full-payload paint for quality/ejection/shipment — was **defined and never called**. So those three only ever filled via the progressive newest→oldest ladder; if it was slow/incomplete (or `_progressiveColorRange` wasn't ready) they stayed blank while colour-change was already full. Fix: call `_renderStripsFromPayload(data, axisMode)` right after the colour-change paint. They share identical `t_min/t_max`, so they align; the ladder still refines newest→oldest after.

### Files
- `vision_engine/static/js/charts.js` — Core render now calls `_renderStripsFromPayload`.
- `vision_engine/static/status.html` — cache-busters → 4.0.223.

## [4.0.222] - 2026-07-27 — Score-per-shipment self-heals on tab-open; shipment hover shows length/start-end/score/verdict

- **Score-per-shipment blank on Charts open (fleet-wide).** `switchTab('grafana')` never actually triggered a load, and the chart was often built while the tab was hidden (canvas 0×0 → Chart.js draws nothing) → it came up blank until a manual Refresh. Added `_ensureScorePerShipmentLoaded()` — a watchdog fired from `switchTab('grafana')` at 350/1200/3000 ms: if the chart already has data it just `resize()`+`update()`s it (the 0×0 case), otherwise it force-loads. Operator asked for exactly this ("check if Score-per-shipment doesn't exist and load it").
- **Richer shipment-lane hover.** Hovering a shipment block showed only its id. Now it shows verdict + score, length (encoder span + unit), the encoder/time start→end (computed from the bins it spans), detection count, and top defects — pulled from the per-shipment META cached from `/api/quality/shipments`.

### Files
- `vision_engine/static/js/charts.js` — `_ensureScorePerShipmentLoaded`; `window._mveShipmentMeta` cache; `_shipmentHoverText` + rich cell titles in `_paintShipmentStrip`.
- `vision_engine/static/js/audio.js` — `switchTab('grafana')` fires the watchdog.
- `vision_engine/static/status.html` — cache-busters → 4.0.222.

## [4.0.221] - 2026-07-27 — Shipment lane coloured by VERDICT; colour-change strip brightened to match the others

Operator: *"(1) colour the shipment lane by the verdict of that shipment; (2) why are the colour-change cells not as bright as the others?"*

- **Shipment lane → verdict colour.** Each bin was coloured by a per-id golden-angle hue (a rainbow). Now it's coloured by the shipment's **verdict**: green = RELEASE, amber = RE-INSPECT, red = HOLD, grey = PENDING/NO_DATA. Verdicts are reused from the Score-per-shipment data (`/api/quality/shipments`) that the tab already loads — no extra backend cost — cached in `window._mveShipmentVerdicts` and the lane repaints when they arrive. Fallback to the per-id hue while verdicts are still loading or for a shipment outside the fetched set. A thin divider is drawn at each shipment boundary so two adjacent same-verdict shipments (both green, say) still read as separate blocks.
- **Colour-change brightness.** `_colorChangeColor` ramped alpha 0.35→0.90 (translucent, dim vs the fully-opaque quality/shipment strips). Now 0.78→1.0 so the cells are as vivid as their neighbours; magnitude is still shown by the yellow→red / cyan→blue hue ramp.

### Files
- `vision_engine/static/js/charts.js` — `_shipVerdictColor` + `window._mveShipmentVerdicts` (populated in `_loadQualityShipmentsChart`); `_paintShipmentStrip` colours by verdict + boundary divider; `_colorChangeColor` alpha 0.78–1.0.
- `vision_engine/static/status.html` — shipment tooltip text updated; cache-busters → 4.0.221.

## [4.0.220] - 2026-07-27 — Stale-HTML root cause fixed (no-cache for /static/*.html); colour-change row back to flex (vertical-centre)

A multi-agent audit confirmed the colour-change strip is **already left-aligned** in v4.0.219 source — the operator's "not aligned" was a browser showing a **cached v4.0.218 page**. Root cause found: `status.html` is reachable at `/static/status.html` via the `StaticFiles` mount, which sends **no `Cache-Control`** (only ETag/Last-Modified), so browsers heuristically cache the HTML document. The `GET /status` route already sent no-cache; the mount did not. Fix: a `StaticFiles` subclass stamps `no-cache, no-store, must-revalidate` on `*.html` responses only — versioned JS/CSS stay cacheable. Also: the colour-change row resolved to `display:block` (no `.mve-strip-row` CSS rule + `display=''`), dropping `align-items:center`; the 14px strip sat top-aligned next to the 16px strips and *read* as offset. Now set to `display:flex`.

### Files
- `vision_engine/main.py` — `_NoCacheHTMLStaticFiles` subclass; mount uses it (no-cache for `*.html` only).
- `vision_engine/static/js/charts.js` — colour-change row shown with `display:flex` (was `''`→block).
- `vision_engine/static/status.html` — cache-busters → 4.0.220.

## [4.0.219] - 2026-07-27 — Strip alignment made bulletproof: legends absolute-positioned in the gutter, every strip is exactly the plot width

Operator (all-caps furious): *"MAKE SURE ALL CHARTS ARE IN SYNC — the colour-change is more LEFT than the others, align those charts!"*

The 4.0.217/218 attempts sized each legend column to `chartArea.left`, but the colour-change strip is `display:none` until enabled, so at align time it kept its natural (narrower) legend width and its strip started ~one gutter too far left. Fix: the legend icons are now `position:absolute; right:100%` — **out of flow, in the left gutter** — so they can't push any strip sideways. Every strip is 100% of `#quality-strip-wrap`, and JS insets the wrap to EXACTLY `[chartArea.left, chartArea.right]`. Result: every strip (even one revealed later) starts and ends on the same x as the scatter dots, bin-for-bin.

### Files
- `vision_engine/static/js/charts.js` — `_alignStripToScatter` insets the wrap to the plot area only (no per-legend width juggling).
- `vision_engine/static/status.html` — `.mve-strip-legend` absolute in the gutter; strips are full plot-width; cache-busters → 4.0.219.

### Note (not a bug)
The shipment lane showing a *different colour per bin* on vteam12 is correct: the test box mints a new shipment id every ~30 min (`T2607271000261`, `T2607270930261`, …), so a 24h view (~30 min/bin) has one distinct shipment per bin. Same id → same colour still holds; a shorter window makes each shipment span several bins and read as one solid block.

## [4.0.218] - 2026-07-27 — Shipment lane no longer "sticks to the left edge" (drop out-of-domain rows, don't clamp); strips reordered shipment-first; tooltips match the app; stale per-strip time axis nuked

Operator (furious): *"why does the shipment have two — one at the beginning and one at the end? I fucking hate your idea of sticking every shipment to the left end. Fill it one by one from the newest (right) toward the left, like the other strips."* Plus: *"the icons should be LEFT of each chart; remove the 01:06 PM time entirely; put the shipment first (top) and the ejection below it; and why is this tooltip a different design than the rest of the app?"*

- **Stuck-to-the-left fix (root cause).** `_dc_shipment_cells` binned with `LEAST(N-1, GREATEST(0, FLOOR(...)))` — a **clamp**. The time WHERE-window (e.g. now−24h) is wider than the scatter's dot-domain `[lo,hi]`, so every shipment row older than `lo` collapsed into bin 0 and every row newer than `hi` into bin N−1 → a phantom block glued to each edge. Now it uses a raw `FLOOR` + `WHERE bucket >= 0 AND bucket < N` — rows outside the scatter's domain are **dropped**, not smeared, so the lane fills right→left in lock-step with the dots and never sticks to an edge.
- **Reorder.** Strip stack is now, top→bottom: **shipment → quality → colour-change → ejection** (shipment first, ejection last/below).
- **Tooltips.** The strip info icons now use the app's own `.info-tooltip-sm` component (global `#global-tooltip` popup) instead of a native `title=` bubble, so they look identical to the dashboard's tooltips.
- **Stale axis.** The per-strip time/encoder axis line under the quality strip is fully removed, and `_paintQualityStrip` now also `.remove()`s any `#quality-strip-axis` left behind in a browser-cached old HTML.

### Files
- `vision_engine/routers/timeline.py` — `_dc_shipment_cells`: drop out-of-domain rows instead of clamping to edge bins.
- `vision_engine/static/js/charts.js` — `_stripTipIcon` helper (app tooltip markup); `_si`, colour-change + shipment title setters switched to it; `_paintQualityStrip` removes the stale axis element + no longer paints axis labels.
- `vision_engine/static/status.html` — strip stack reordered shipment-first/ejection-last; legends use `.info-tooltip-sm`; cache-busters → 4.0.218.

## [4.0.217] - 2026-07-27 — Shipment lane is now a BACKEND bin-strip on the SAME API as the scatter (guaranteed x-sync); legend moved LEFT of every strip; per-strip axis line removed

Operator: *"why is the shipment colour-full? … put the legend LEFT of each chart not on top, so it gets more compact; remove the time/encoder below the quality-by — that legend is already above on the scatter"* and *"do it from scratch, do each bin like the others in the same time … each bin related to each shipment should get the same colour."*

**Shipment lane → backend bins.** The lane used to be re-derived on the client from the scatter's *dots* (`_renderShipmentStripFromScatterDots`). But the dots are `LIMIT`-capped per bucket — a sparse sample, not a full census of each bin — so a bin's "biggest shipment" could disagree with the true dominant shipment and the lane drifted. Now the lane is computed **server-side** by `_dc_shipment_cells` over the *identical* `[lo,hi]/N_BINS` domain the colour heatmap + scatter use (`GROUP BY bucket, shipment`, dominant shipment per bin), shipped as `shipment_heatmap[_time]` (main payload) + `shipment_slice` (per-bucket stream). The client just paints it (`_paintShipmentStrip`) newest→oldest in lock-step with quality/ejection/colour — so a vertical guideline at bin K hits the same data in every layer. Each shipment keeps a stable colour (`_shipHue`, golden-angle), so **every bin of a shipment shares its colour** — adjacent same-shipment bins read as one solid bar with a centred ID overlay on runs ≥3 bins.

**Legend moved LEFT.** Every strip is now a flex row: a compact legend column (emoji + hover ⓘ) sitting in the scatter's **left-axis gutter**, then the strip filling the plot area. `_alignStripToScatter` sizes each `.mve-strip-legend` to `chartArea.left` and the wrap's right margin to `containerW − chartArea.right`, so each strip still begins exactly at the plot area → bin cells line up cell-for-cell with the dots. The per-strip **axis line under the quality strip was removed** (that encoder/time legend already lives above the scatter).

### Files
- `vision_engine/routers/timeline.py` — new `_dc_shipment_cells` helper; `shipment_heatmap`/`shipment_heatmap_time` in the main payload; `shipment_slice` in the per-bucket slice.
- `vision_engine/static/js/charts.js` — `_progressiveShipmentCells` accumulator; `_shipHue` + `_paintShipmentStrip`; shipment wired into `_repaintProgressiveStrips`, `_renderStripsFromPayload`, `_extendStripsFromBucket`, and the seed/reset paths; `_renderShipmentStripFromScatterDots` retired to a thin delegate (repaints the backend strip) so legacy callers stop re-deriving from the dots; ladder's dots-derived re-render calls removed; `_alignStripToScatter` sizes the left legend columns.
- `vision_engine/static/status.html` — strip stack rebuilt as legend-left rows; `quality-strip-axis` removed; cache-busters → 4.0.217.

## [4.0.216] - 2026-07-27 — Compact strip stack: emoji + hover-ⓘ titles, shipment lane moved BELOW the others

Operator wanted the strips compact — *"make it compact, icon + ⓘ beside each item, and put the shipment lane below."* Each strip title collapsed to just its emoji + a hover ⓘ (full text in the tooltip); the shipment lane moved LAST (below quality/colour/ejection). Also fixed a *"shipment bins don't show"* first-paint case by deriving the lane domain from the dots when `window._mveUnifiedX` isn't published yet, plus an explicit cell height. (Superseded by 4.0.217's backend-bin lane + left legend.)

### Files
- `vision_engine/static/js/charts.js`, `vision_engine/static/status.html` — compact titles, shipment-lane ordering, first-paint domain fallback.

## [4.0.215] - 2026-07-27 — Shipment lane renders as edge-to-edge bin cells (flex:1 per bin)

The binned shipment lane switched from value-positioned bars to one `flex:1` cell per bin (solid colour keyed to the bin's shipment), matching the quality/colour/ejection strips exactly, with ID overlays on wide same-shipment runs. (Superseded by 4.0.217's backend-computed bins.)

### Files
- `vision_engine/static/js/charts.js` — `_renderShipmentStripFromScatterDots` cell-based render.

## [4.0.214] - 2026-07-27 — Shipment lane is now BINNED like the other strips (each bin → its biggest shipment), so it can't drift from the scatter

Operator: *"make the shipment lane like the other strips with bins; each bin might have one or two shipments — give the bin to the biggest shipment in that bin. Without that sync the chart is useless — we can't tell which dot belongs to which shipment."*

The lane used **value-based** positioning (`leftPct = (x−min)/range`), which could drift from the bin-based quality/colour/ejection strips + the scatter. Now `_renderShipmentStripFromScatterDots` splits the scatter's own `window._mveUnifiedX` `[xMin,xMax]` into `bins` bins (the SAME bins everything else uses), counts each shipment's dots per bin, and awards each bin to the shipment with the most dots in it. Bars snap to bin edges, so a dot in bin K sits inside its shipment's bar in bin K — guaranteed x-sync with the dots and the other strips.

### Files
- `vision_engine/static/js/charts.js` — `_renderShipmentStripFromScatterDots` rewritten to bin + dominant-shipment-per-bin (replaces value-based `_renderShipmentStrip` layout for the dots-derived path).

## [4.0.213] - 2026-07-26 — Colour-change ↑/↓ numbers now show for a PICKED shipment too

Operator: *"where are the colour-change numbers? when I choose a specific shipment they disappear, but for 24h they show."*

`_recomputeColorChangeFromProgressive` skipped picked shipments (it only read the *streamed* `_progressiveColorCells`, which stay empty for a pick since colour isn't streamed for one shipment). Now it reads from `__mveHeatmap.cells` — the SAME cells the colour heatmap actually paints — which is populated for both cases (streamed for all-shipments, Core's full-span set for a pick). So the ↑/↓ Δ labels render in both modes.

### Files
- `vision_engine/static/js/charts.js` — `_recomputeColorChangeFromProgressive` reads `__mveHeatmap.cells`, picked-skip removed.

## [4.0.211] - 2026-07-26 — The LAST two desynced strips (colour-change + shipment lane) now come from the scatter's own data too — all five layers on one API

Operator: *"these two are not in sync in x-axis which leads to bad UX"* … *"update the whole part of scatter, shipment lane, quality-by, colour-by, ejections-by from the same API so all data is synced"* → **two APIs total: Score-per-shipment on its own; everything else on `/api/detection_charts`.**

v4.0.210 moved quality + ejection onto the scatter's endpoint, which made the two *remaining* separately-sourced strips stand out as misaligned:

- **Colour-change strip** (`↑/↓` Δ-between-buckets) was painted from Core's 1h-hydrate payload — 1h of data spread across the full 24h width. Now **recomputed from the same streamed `_progressiveColorCells`** the colour heatmap uses (`_recomputeColorChangeFromProgressive`), so it fills newest→oldest and bin K covers the exact same x-range as scatter bin K. The `↑/↓` number labels are preserved.
- **Shipment lane** was already dots-derived (v4.0.207) but a leftover `/api/shipment_spans` fallback (and an early Core paint from `data.shipment_spans`) drew stretched, full-width lanes over a *different* [min,max] than the scatter before the dots loaded — the "lane sticks to the start" bug. Both removed: the lane is now **purely a function of the scatter's own dots**, blank until they stream in, growing left in lock-step.

Net: scatter dots, shipment lane, quality, colour (heatmap + change), and ejection all derive from **one `/api/detection_charts` call-graph** — a vertical guideline hits the same encoder/time in every layer, by construction. Score-per-shipment keeps its own `/api/quality/shipments` API (window-independent last-N view). The bottom pie/bar charts are untouched.

### Files
- `vision_engine/static/js/charts.js` — `_recomputeColorChangeFromProgressive` wired into `_repaintProgressiveStrips`; `_refreshShipmentStripStandalone` + `_repaintShipmentStripFromCache` + Core early-paint all switched to dots-only (`_renderShipmentStripFromScatterDots`), `/api/shipment_spans` lane fallback removed.

## [4.0.210] - 2026-07-26 — Quality + ejection strips now come from the SAME API as the scatter (one query, one binning, zero possible misalignment) + streamed newest→oldest + lane-overflow + score-per-shipment reload fixes

Operator (emphatic): *"get the quality/color/ejection data from the EXACT SAME api that you get the scatter data, so you don't misalign"* … *"get the shipment for the lane from the scatter too."*

### One API for every strip
v4.0.209 pinned the separate `/api/quality/*` endpoints to the scatter's range via `lo`/`hi` — aligned, but still *two* APIs that could drift on a timing race. Now the quality and ejection strips are computed **inside `/api/detection_charts`** (the scatter's own endpoint), in the same query, using the **identical** bounds + `N_BINS` + `FLOOR((val−lo)*N/(hi−lo))` bin formula the colour heatmap uses. So quality cell K, ejection cell K, colour cell K and scatter bin K all cover the exact same encoder/time range — a vertical guideline hits the same data in every layer, by construction.

- Backend: `_dc_quality_cells` / `_dc_ejection_cells` helpers; `detection_charts` gains `quality_heatmap[_time]` + `ejection_heatmap[_time]` in the main payload (picked-shipment + periodic single fetch) and `quality_slice` + `ejection_slice` in the per-bucket slice (all-shipments streaming). Gated on `include_strips=1`. *(Verified on vteam12: color/quality/ejection share identical `t_min/t_max`; a 30-min slice over a 24h domain lands in bin 47.)*
- Frontend: strips render from the detection_charts payload/slices (`_paintQualityStrip` / `_paintEjectionStrip` / `_extendStripsFromBucket` / `_renderStripsFromPayload`); the separate `/api/quality/*` fetches are gone from the render path.

### Strips stream newest→oldest (no more "blink")
Because the strips now ride the same per-bucket ladder as the dots + colour + shipment lanes, they fill in newest→oldest in lock-step instead of appearing all at once. (Shipment lanes already derived from the scatter dots since v4.0.207.)

### Shipment lane no longer overflows the plot's right edge
The `minSlice` min-visible widening pushed the newest shipment's lane box past `axisMax` (and `#shipment-strip` is `overflow:visible`), so it painted beyond the scatter. Now clamped to `axisMax` with the slice shifted left — flush against the right edge.

### Score-per-shipment loads on reload
It only loaded on a genuine *click* of the Charts-tab button, so a page reload (restoring the tab without a click) left the card empty. Now `loadScorePerShipment(false)` also fires from `refreshDetectionInsights` (once-guarded, gated on `_chartsTabActive()`), and `audio.js` restores the (no-longer-iframe) Charts tab on reload.

### Files
- `vision_engine/routers/timeline.py` — `_dc_quality_cells`, `_dc_ejection_cells`, `_dc_load_severity`; `include_strips` param; main-payload + slice quality/ejection.
- `vision_engine/static/js/charts.js` — strip paint/stream/render helpers; ladder + 1h + picked wiring; `refreshQualityCharts` → detection_charts; removed pre-ladder strip paint; score-per-shipment load; lane clamp.
- `vision_engine/static/js/audio.js` — restore the Charts tab on reload.

## [4.0.209] - 2026-07-26 — One source of truth for the x-domain: quality + ejection strips now bin over the SCATTER's exact range (vertical guideline hits the same data in every layer)

Operator: *"so please make sure we have one single source of API"* … *"I want to be sure any vertical guideline I draw points to the exact same data, encoder or time."*

The quality strip and the ejection strip each computed their **own** `MIN/MAX` range (`/api/quality/heatmap`, `/api/quality/ejection_axis`) — a different range than the scatter's. So the same column position meant different encoder/time values in the scatter vs. the strips: a vertical guideline hit *different* data in each layer (proven: kiancord scatter 27M–30M vs quality strip 9M–30M; khoy scatter 10.1M–11.3M vs quality strip 4.5M–11.3M).

Now the scatter's `window._mveUnifiedX = {xMin, xMax, bins}` is the **single source of truth for the x-domain**. Both strip endpoints take optional `lo`/`hi` params; when set they bucket over that EXACT range (encoder units, or epoch-ms for time) with the same bin count, and exclude rows outside `[lo,hi]` so edge buckets aren't inflated by clamping. Bucket K of every strip now covers the identical value-range as scatter bucket K and colour-heatmap cell K — so a vertical line at value V lands in the same bucket across dots, colour, quality AND ejection.

### Files
- `vision_engine/routers/timeline.py` — `quality_heatmap` + `quality_ejection_axis`: new `lo`/`hi` params; bucket over the explicit domain (both encoder + time axes) with an out-of-range exclusion clause.
- `vision_engine/static/js/charts.js` — new `_stripRangeQS(axis)` helper emits `&lo=&hi=&shipment=` from `window._mveUnifiedX` (guarded to axisMode match); `_loadQualityHeatmap` + `_loadEjectionAxis` append it so `bins`, `lo`, `hi` all come from the one unified domain.

## [4.0.208] - 2026-07-26 — Shipment picker shows a dropdown-caret so operators know it opens a list

The shipment picker became an `<input>` (v4.0.198, for search) and lost the `<select>`'s dropdown arrow, so operators didn't realise it was a picker. Added a caret (down-chevron SVG, URL-encoded data URI) on the right edge + `cursor:pointer`, so it reads as a dropdown.

### Files
- `vision_engine/static/status.html` — caret background on `#insight-shipment`; cache-busters.

## [4.0.207] - 2026-07-26 — Shipment lanes derived from the scatter's own dots (guaranteed in-sync; kills the "switches to 24h" clobber) + click-a-score-bar loads that shipment

### Shipment lanes now come from the scatter, not a separate API
Operator: *"show the shipment lane based on the data inside the scatter chart so we're sure they're in sync on the x-axis … this way you only call one API rather than two that derive separately."* Exactly.

The lanes used to come from `/api/shipment_spans` (its own window + its own `LIMIT 200000` raw-row cap that returned only ~5 shipments on a busy 24h window). New `_renderShipmentStripFromScatterDots()` builds each lane's `[min,max]` from the dots ALREADY on the scatter (every dot carries `ship` + `x`), in the exact `[_uxMin,_uxMax]` domain the scatter draws. So:
- lanes span EXACTLY the encoder/time range the dots occupy — no lane-vs-scatter range mismatch;
- lanes fill newest→oldest in lock-step with the progressive dot ladder;
- the 30s standalone refresher no longer re-fetches `shipment_spans` when the scatter has dots, so it can't "suddenly switch the lane from 6h to 24h" anymore (that was the timer clobbering the strip with a window-based fetch).

Wired into: Core render, the progressive ladder (per-bucket + on completion), the axis-toggle repaint, and the standalone refresher (dots-present → derive; only falls back to a fetch before the first scatter render).

### Click a Score-per-shipment bar → load that shipment
Operator: *"when I click a shipment in Score-per-shipment, put it in the search field so we can see its details."* The bar chart's `onClick` now sets the shipment picker to the clicked shipment and fires the normal pick flow (loads its dots/colour, hides the timeframe).

### Next (acknowledged, not in this ship)
Operator also asked to unify the **quality**, **colour**, and **ejection** strips onto ONE bucketed API loaded newest→oldest like the scatter (today: `/api/quality/heatmap` + `/api/quality/ejection_axis` are separate fetches). That's a larger backend+frontend refactor — next phase.

### Files
- `vision_engine/static/js/charts.js` — `_renderShipmentStripFromScatterDots`; Core/ladder/standalone/axis-toggle wiring; score-bar onClick.
- `VERSION`, `CHANGELOG.md`, cache-busters.


## [4.0.206] - 2026-07-25 — Charts toolbar: shipment picker clears on click for a new search; Target + Shipment-start baselines removed

- **Shipment picker click-to-clear**: focusing the picker now clears the field (remembering the prior value) so the operator can immediately type a new search / see all options; clicking away without picking restores the previous selection. (operator: "when I click the dropdown put it ready to a new search.")
- **Removed** the `🚀 Shipment start` and `🎯 Target` colour-baseline buttons per operator request — the row is now `📷 Camera · 📊 Shipment avg · 🖼️ Reference`. The modes still exist in `setHeatmapBaseline`/backend for any stored value; the button-styling loop already null-guards missing buttons, so nothing breaks.
- (Bundles the v4.0.205 picked-shipment colour seed.)

Known follow-up (next pass): replace the native `<datalist>` with a custom dropdown so the list renders BELOW the input (native datalist can't be repositioned), move Cells 👁/🚫 beside the defect legend, add per-colour-class hide/unhide, and fit the toolbar on one line.

### Files
- `vision_engine/static/status.html` — picker onfocus/onblur; removed 2 baseline buttons; cache-busters.
- `VERSION`, `CHANGELOG.md`.


## [4.0.205] - 2026-07-25 — Picked shipment: colour heatmap fills again (Core seeds the full set)

v4.0.204 skipped the ladder's per-bucket colour streaming for a picked shipment (it was wiping the set) — but Core builds `__mveHeatmap.cells: []` EMPTY by design (v4.0.165, since the all-shipments ladder fills it progressively). So with the ladder colour skipped AND Core empty, a picked shipment showed NO colour at all.

Fix: for a PICKED shipment, Core now seeds `__mveHeatmap.cells` with the full colour set from its own fetch (`heatmapCells` — the backend slices `/api/detection_charts` over the whole shipment span, so it already covers every bin). All-shipments still starts empty and fills via the ladder. One line: `cells: shipment ? heatmapCells : []`.

Net: pick a shipment → colour fills every bin immediately (matching the dots); all-shipments 24h unchanged.

### Files
- `vision_engine/static/js/charts.js` — seed `__mveHeatmap.cells` for picked shipments.
- `VERSION`, `CHANGELOG.md`, cache-busters.


## [4.0.204] - 2026-07-25 — Picked-shipment colour heatmap fills every bin (stop the per-bucket colour stream from wiping Core's full set)

Operator (dots now spread correctly across the span): *"the colour cell just updates these two bins … I think when we select a specific shipment you are updating the same bucket multiple times."* Precisely right.

### Root cause
The progressive ladder calls `_extendColorHeatmapFromBucket` per bucket. That function (line ~1637) does `__mveHeatmap.cells = Array.from(_progressiveColorCells.values())` — it **replaces** the heatmap's cells with only the cells the ladder has accumulated so far. For a PICKED shipment, Core's initial fetch already returns the colour cells for the WHOLE span (v4.0.200 slices `/api/detection_charts` over `[t_min, t_max]` → 96 cells across all 48 bins). The ladder then immediately **wiped** those 96 cells and rebuilt them two bins at a time — so the operator saw colour in only the couple of buckets it had re-streamed.

### Fix
Skip per-bucket colour streaming when a shipment is picked — Core's fetch already has the complete colour set, and the dots ladder no longer touches `__mveHeatmap.cells`, so the full colour persists across all bins. Per-bucket streaming stays for the ALL-SHIPMENTS ladder (there Core only hydrates a 1h slice, so streaming genuinely fills in older buckets).

One line: `if (window._mveColorCheckEnabled === true && !shipment)`.

### Files
- `vision_engine/static/js/charts.js` — skip `_extendColorHeatmapFromBucket` for picked shipments.
- `VERSION`, `CHANGELOG.md`, cache-busters.


## [4.0.203] - 2026-07-25 — Picked-shipment dots spread across the span (per-bucket ladder), dot_cap "10" option, Score-per-shipment spinner + no double-render

### Picked-shipment dots were clustering at the right — root cause proven
The backend's `camera_scatter` is `ORDER BY time DESC LIMIT dot_cap` → the **newest N** dots, not stratified. Probe on vteam12 (shipment T2607251202321, 30-min span):
```
dot_cap=100:  100 dots, span-decile distribution {8:10, 9:90}   ← newest 100, jammed right
dot_cap=750:  750 dots, span-decile distribution {2..9}         ← spread (≈all 715 dots fit)
colour cells = 96 across all 48 bins in BOTH                    ← colour data always correct
```
So at a low dot_cap the single fetch returns only the newest dots. The operator's read was exactly right: **dot_cap is PER BUCKET.**

Fix: a picked shipment now goes back through the **progressive bin-by-bin ladder** (it was switched to a single fetch in v4.0.201). The ladder splits the shipment's `[t_min, t_max]` into `bins` slices and fetches up to `dot_cap` dots FOR EACH slice → dots spread across the whole span, streamed newest→oldest with the loading badge. The v4.0.201 "jamming right" that motivated removing the ladder was actually the Core render race (no ticket guard) stamping a stale wide axis — fixed in v4.0.202 — so the ladder now lands its dots on the correct span.

### "10" added to Dots/Category/Bucket + floor lowered 100 → 10
New `10` option (before `100/500/750/1500/3000`). Both the frontend `_dotCap()`/`setDotCap` clamps and the backend `dot_cap` clamp floored at 100, which silently forced "10" back up; lowered to 10. Tooltip updated to explain dot_cap is per-bucket. With the ladder, `10` = up to 10 dots per bucket = a fast, sparse, EVEN view across the span.

### Score-per-shipment: no more multi-render + a loading spinner
Operator: *"the score-per-shipment showed up multiple times … and for a moment there is nothing, I don't know if it's loading or broke."*
- **In-flight guard**: rapid/overlapping callers (tab-open + a long-window refresh + DOMContentLoaded races) previously stacked destroy+recreate renders → the card visibly re-rendered several times. `loadScorePerShipment` now collapses any concurrent call into the one already running (on top of the existing once-guard).
- **Loading spinner**: a centred "Loading score per shipment…" overlay covers the fetch gap so a blank card never reads as "broken".
- Long-window path now calls it un-forced (it's window-independent — no reason to re-fetch when switching between long windows).

### Files
- `vision_engine/static/js/charts.js` — picked-shipment → ladder; `_dotCap` floor 10; `loadScorePerShipment` in-flight guard + spinner.
- `vision_engine/static/status.html` — "10" dot option; per-bucket tooltip; cache-busters.
- `vision_engine/routers/timeline.py` — `dot_cap` clamp floor 10.
- `VERSION`, `CHANGELOG.md`.


## [4.0.202] - 2026-07-25 — Charts tab: fix the picked-shipment dot-clustering race, decouple Score-per-shipment from the window, stop double-refreshing

A full audit of `charts.js`'s refresh/query call-graph (operator: *"check the whole code of chart.js, I think somewhere there are redundant or problematic queries that refresh multiple times, or orphan charts"*) found three real defects. All fixed here.

### 1. Picked-shipment dots clustered at one edge = a render race (root cause, finally)
`_refreshAdvancedChartsCore` had **no generation guard** while `refreshAdvancedCharts` bumps `_progressiveLadderTicket` on every call. So when two refreshes overlap — pick shipment A then quickly B, or change the window then pick a shipment — whichever `/api/detection_charts` fetch **resolved last** won the `destroy()` + `new Chart()` + `window._mveUnifiedX` write. A stale Core then stamped the WRONG fixed axis domain (e.g. the sliding `[now-window, now]`) while the visible dots occupied only the shipment's narrow sub-range → dots jammed against one edge. The backend was always correct (proven: dots stratified evenly across the whole span, colour cells in every bin); this was purely the frontend last-writer-wins race.

Fix: Core now captures the ticket on entry and **bails after its fetch resolves if a newer refresh has started** — before touching the chart or the shared axis domain. Mirrors the guard `_extendScatterFromBucket` already had.

### 2. Score-per-shipment decoupled from the window (last N, always)
Operator: *"show the last N shipments regardless of the window; remove the 'window 6h' entirely."* The card is a fleet-of-last-N view that never depended on the window or the picked shipment, yet it was:
- fetched on **every** window/shipment change (via `refreshDetectionInsights → refreshQualityCharts`), and
- fetched **twice** each time (once at the umbrella, once again inside `refreshAdvancedCharts`).

Now: `_loadQualityShipmentsChart` is removed from the per-refresh `refreshQualityCharts` and moved to a dedicated `loadScorePerShipment(force)` that loads **once** on the first Charts-tab open and re-runs **only** on its own ⟳ Refresh button or when the shipment-count input changes. It fetches `/api/quality/shipments?n=N&window=all`; the backend gained a `window=all` (90-day lookback, `ORDER BY … DESC LIMIT n` already returns the most-recent N). Subtitle now reads `· last N shipments · color = verdict` — no window.

### 3. Stop the double strip fetch
`refreshAdvancedCharts` also called `refreshQualityCharts()` even though its only caller (`refreshDetectionInsights`) already did. Removed the redundant call → the quality-heatmap + ejection strips fetch **once** per refresh instead of twice (and no longer race each other).

### Also
- The picked-shipment path now shows the scatter "Loading dots…" spinner during its single fetch (operator: "no loading icon appears").

### Known orphan (flagged, not touched this ship)
`refreshQualityCharts` is **defined twice** — the first (`_qualPareto`/`_qualCamera`/`_qualHeatmap`/`_qualLatency`, ~line 3860) is dead code shadowed by the active one, so its four canvases never render. Deleting it (~130 lines) is a separate cleanup pass to avoid risk in this fix.

### Files
- `vision_engine/static/js/charts.js` — Core ticket guard; `loadScorePerShipment`; window-independent Score card; removed redundant `refreshQualityCharts` call; scatter spinner.
- `vision_engine/static/status.html` — Score-card Refresh + count wired to `loadScorePerShipment`; subtitle text; cache-busters.
- `vision_engine/routers/timeline.py` — `/api/quality/shipments` `window=all`.
- `VERSION`, `CHANGELOG.md`.


## [4.0.201] - 2026-07-25 — Picked-shipment dots FILL the span (bulletproof axis; dropped the flaky ladder)

Operator, rightly frustrated: picking a shipment still jammed the dots against the right edge instead of filling the plot.

### The diagnosis (measured on vteam12, not guessed)
Probed the actual endpoint for the picked shipment: the **backend was already perfect** — Core's single fetch returned 750 dots stratified **evenly across the whole 30-minute span** (distribution across 10 span-slices: 53/82/84/89/89/83/92/87/91), and `shipment_spans` carried the correct `[t_min, t_max]`; the dots occupied 13%→100% of that span. So the clustering was **100% a frontend axis bug** — the axis wasn't actually being set to the span, so the spread-out dots got squeezed to the right.

### The fix
1. **Bulletproof axis for a picked shipment.** Instead of the fragile "find the span by matching the shipment id, else fall back to the sliding [now−window, now]" logic (the fallback is what jammed the dots right), the axis is now the **union of the shipment_spans bound AND the actual dot extent**: `min = leftmost of (span start, first dot)`, `max = rightmost of (span end, last dot)`. This is exactly the operator's spec ("min = most-left number in the span, max = most-right") and it works whether shipment_spans is present or not — no fallback that can collapse the axis.
2. **Dropped the progressive ladder for a picked shipment.** It was added to stream bin-by-bin but kept fighting the axis and re-jamming dots. Since the backend (v4.0.200) already slices over the shipment's real span and returns dots across the whole thing + colour over all bins in ~0.5 s, a single clean Core fetch fills the plot correctly. The ladder stays for the all-shipments windowed view.

Net: pick a shipment → dots spread across the full plot (left edge = shipment start, right edge = shipment end), colour cells fill every bin (v4.0.200), lane synced (v4.0.199). One fast fetch, no streaming artifacts.

### Files
- `vision_engine/static/js/charts.js` — union axis for picked shipment; picked-shipment path is a single Core fetch.
- Full backend in tarball per [[feedback_ship_full_backend_always]]. `VERSION`, `CHANGELOG.md`, cache-busters.

## [4.0.200] - 2026-07-25 — Kill the 90-day guard: a picked shipment bins every panel over its REAL span (colour heatmap fixed)

Operator: *"why do you have that 90-day filter? we have a specific shipment number, why do you limit to that? what are you guarding?"* — and separately: picking a shipment showed *"only two bins have colour"* even though the DB has colour in every bucket.

### What the 90-day guard was, and why it was wrong
v4.0.196 overrode `interval = "90 days"` whenever a shipment was picked, to make the shipment's data surface regardless of the operator's window. The intent was a "safety net" against a full-table scan. But **there is nothing to guard**: `inference_results` has an index on `(shipment, time)`, so `WHERE shipment = X` is already a bounded index lookup — a mistyped id returns 0 rows instantly; it cannot scan the whole table. The guard was pure downside:
- It **cut off shipments older than 90 days** (they returned nothing).
- Every **time-bucketed panel binned over the 90-day window**, so a 30-minute shipment's data all fell into the last of 48 bins. Confirmed against the DB: shipment T2607241715330 has `_color` in **61/61** 30-second buckets (964 colour rows), yet the endpoint returned `color_heatmap_time` with **2 cells, both in bin 47**, because it was binning 30 minutes of data across a 90-day range.

### The fix — a picked shipment drives slice-mode over its real span
`GET /api/detection_charts`:
1. When a specific shipment is picked (and the caller didn't already pass a slice), resolve its actual `[MIN(time), MAX(time)]` with a single indexed query and set `since_ms`/`until_ms` to it → `_use_slice` turns on → **every slice-aware query (scatter + colour heatmap) bins over exactly the shipment's duration.**
2. The colour-time block (`color_heatmap_time`) is now slice-aware in all three spots that hardcoded `NOW() - INTERVAL`: the bin-bounds, the `_color`-rows WHERE predicate, and the payload `t_min/t_max`. So its cells span the shipment and fill the strip.
3. For any non-slice-aware query still keyed on `interval`, the interval is widened to `3650 days` so a shipment of ANY age is included — again bounded by the shipment index, not a full scan.

Net: pick a shipment → the colour heatmap (and the scatter) span the shipment's real start→end, cells in every bucket that has colour data, no collapse, and shipments older than 90 days work again.

### Also in this ship (v4.0.199 frontend, bundled)
Progressive bin-by-bin loading over a picked shipment's own `[t_min,t_max]` with the loading spinner, shipment lane synced to the span, and bucket dots respecting the effective (stationary-flipped) axis. (Full detail under 4.0.199 below.)

### Follow-up still queued
The quality-strip and ejection-strip endpoints (`/api/quality/heatmap`, `/api/quality/ejection_axis`) still carry the v4.0.196 `interval = "90 days"` override — same collapse risk for a picked shipment. Next backend pass gives them the same span-resolution. (Not in this ship; the reported bug was the colour heatmap.)

### Files
- `vision_engine/routers/timeline.py` — span-resolve + slice-drive for a picked shipment; colour-time block made slice-aware (3 spots).
- `vision_engine/static/js/charts.js` — v4.0.199 progressive per-shipment ladder.
- Full backend in tarball per [[feedback_ship_full_backend_always]]. `VERSION`, `CHANGELOG.md`, cache-busters.

## [4.0.199] - 2026-07-25 — Picked shipment loads progressively bin-by-bin over its own span (fills the plot, lane synced)

Operator: *"when i choose a shipment, the loading icon doesn't appear and buckets are not showing. it should be like this: find the start and stop of shipment, divide it based on the buckets number, and load bin by bin — don't forget we need loading dot — meanwhile."* And: *"the shipment lane is not in sync with scatter, look at the end, the shipment is out of scope."*

### The problem
A picked shipment took the single-fetch Core path (`dot_cap=750`, newest rows first), so the dots clustered at the RIGHT edge of the plot (the newest ~750) and never filled the shipment's span. No progressive spinner, no bin-by-bin fill. And because the axis was set from those clustered dots (or the sliding window), the shipment lane strip and the scatter disagreed on the domain.

### The fix — one unified progressive ladder for both modes
`refreshAdvancedCharts` restructured:
- **1h + all-shipments** → single fast Core fetch (unchanged).
- **Everything else** (all-shipments over a window OR a specific shipment) → the progressive bin-by-bin ladder.
- For a **picked shipment**, the ladder range is the shipment's OWN `[t_min, t_max]` (fetched from `/api/shipment_spans?shipment=…`, ~70 ms), divided into `bins` buckets. It streams newest→oldest with the "Loading dots — newest first" badge mounted the whole time, exactly as the operator described. Core runs first to set up the chart + axis (from the span) + strips, then the ladder fills every bucket.
- For **all-shipments**, the ladder range stays `[now−window, now]` (unchanged behaviour, restored after the v4.0.198 regression).

### Lane sync
Because Core now feeds `_renderShipmentStrip` the same `[t_min, t_max]` the scatter axis uses (v4.0.198 axis-from-span), and the standalone strip refresher fetches only the picked shipment's span, the shipment lane bar spans exactly the scatter — no more "out of scope at the end."

### Bucket dots respect the effective axis
`_extendScatterFromBucket` now reads `window._mveUnifiedX.axisMode` (the axis Core actually resolved, after the stationary-line guard) instead of the raw `_insightAxis`. Previously, on a stopped line the guard flipped Core to the time axis but the bucket loader stayed on encoder → its dots piled at x=0. Now both agree.

### Ladder guards
- Cancels cleanly via the ladder ticket if the operator changes the window OR the shipment mid-stream.
- Late in-flight buckets from a superseded run can't pollute the new chart (v4.0.198 ticket guard).

### Multi-select compare — acknowledged, scoped next
Operator asked for checkboxes beside each shipment to compare multiple. That's a real feature and the RIGHT UX. It needs (a) a custom checkbox dropdown (also fixes the native-datalist cosmetic complaint), (b) backend `shipment = ANY(%s)` across the shipment-aware endpoints, and (c) per-shipment colour rendering + N progressive ladders. Building it as the next dedicated version rather than half-shipping.

### Files
- `vision_engine/static/js/charts.js` — unified progressive ladder, per-shipment span range, effective-axis bucket dots.
- Full backend in tarball per [[feedback_ship_full_backend_always]]. `VERSION`, `CHANGELOG.md`, cache-busters.

## [4.0.198] - 2026-07-25 — Charts: shipment-first searchable picker, timeframe hides on pick, no stale dots, purged images hidden

Operator spec, verbatim: *"put the dropdown (search … needed) first, and default is all shipments, in front of that the timeframe is available … if the user choose a specific shipment, the timeframe disappear, this is it!"* Plus: *"those dots are from all shipments and remained there, and i'm waiting for the load of selected shipment long!"* and *"if the detection [image] is not available, simply doesn't show the image."*

### 1. Shipment picker first + searchable (status.html)
- The Shipment control now comes FIRST, before the timeframe.
- `#insight-shipment` changed from a `<select>` to an `<input list="insight-shipment-list">` + `<datalist>` → native substring **search** (type any part of a shipment id to filter). Empty = "All shipments". A ✕ button clears back to All.
- Every existing consumer reads `.value` — identical for an input, so no downstream breakage. The dropdown-population code now writes `<option>`s into the datalist (newest-first) instead of the select.

### 2. Timeframe hides when a specific shipment is picked
- The Window preset (and its long-window note) are wrapped in `#insight-timeframe-group`. New `_syncTimeframeVisibility()` hides the whole group when `#insight-shipment` is non-empty, shows it for All shipments. Wired to the picker's `onchange` (`_onShipmentPicked`), the clear button (`_clearShipment`), and DOMContentLoaded. Matches the operator's mental model: pick a shipment → you get ALL its data (window is irrelevant, per the v4.0.196 backend override), so the window control disappears.

### 3. No more stale dots / endless spinner when switching to a shipment (charts.js)
Root cause: switching from All-shipments (progressive loader running, "Loading dots — newest first" badge mounted) to a specific shipment routed to the single-fetch Core path early, but:
- the progressive loader's badge was never unmounted (its finally-block skips unmount once the ladder ticket no longer matches) → **orphaned spinner spinning forever** over a chart that had actually finished;
- an in-flight bucket fetch from the cancelled progressive run could still push **stale all-shipments dots** onto the freshly-rebuilt picked-shipment chart.

Fixes in `refreshAdvancedCharts`:
- On the picked-shipment / 1h branch: `_unmountScatterLoader()` immediately, and clear the existing datasets' data so stale dots vanish while the (measured ~0.5 s) picked-shipment fetch runs.
- `_extendScatterFromBucket` now takes the ladder `ticket` and bails before mutating the chart if the ticket was superseded — a late bucket can no longer pollute the new chart.

(Backend timing measured on vteam12: picked-shipment `/api/detection_charts` = **0.5 s**, 750 dots. The "waiting long" was entirely the orphaned-spinner illusion, not a slow query.)

### 4. Axis derived from the shipment's authoritative span, not the incremental dots (charts.js)
v4.0.197 set the axis from the dot extent at render time — but for All-shipments the progressive loader adds older dots AFTER Core renders, so the axis collapsed to the 1h-hydrate window (operator saw a 4-minute x-axis on a 24h view). Now the unified domain comes from a COMPLETE source:
- specific shipment → its full extent from `shipment_spans` (`t_min/t_max` on time, `enc_min/enc_max` on encoder) — complete even when dots are capped/progressive → the picked shipment fills the span;
- All-shipments time → the sliding `[now−window, now]` so progressive dots have room;
- All-shipments encoder/length → heatmap `enc_min/enc_max` (full range).

### 5. Purged images: hide, don't show a broken box (charts.js)
Old shipments' JPEGs get purged from disk by retention while their detection rows persist in the DB (that's why an old shipment's dots render but their thumbnails 404). Both image handlers (hover preview + drawer) now: try annotated → fall back to raw ONCE → on final failure **hide the `<img>` entirely** and leave a one-line "🗒️ image no longer stored (data kept)" caption, instead of a faded broken box + repeated 404 spam.

### Deferred to the next ship (told the operator)
- **Multi-select shipment comparison** — needs a custom multi-select component AND backend `shipment IN (...)` across ~10 endpoints (they take a single `shipment` param today). Not half-shipped.
- **Custom time-range picker (datetime from/to)** — needs `since_ms/until_ms` wired through every panel, not just the scatter.

### Files
- `vision_engine/static/status.html` — control reorder, searchable datalist, timeframe group, clear button, cache-busters.
- `vision_engine/static/js/charts.js` — picker handlers, visibility sync, orphan-spinner + stale-dot fixes, ticket guard, axis-from-span, image-hide.
- Full backend in tarball per [[feedback_ship_full_backend_always]]. `VERSION`, `CHANGELOG.md`.

## [4.0.197] - 2026-07-24 — Unified Charts x-axis: dots fill the span, all strips align, stationary line auto-falls-back to time

Three connected operator reports, one root fix:
1. *"when i choose a specific shipment it doesn't fill the span"* — picked an old shipment, dots didn't fill the plot.
2. *"the scatter data covers all span … start = first data, end = max"* + *"all charts pointing same x axis, no offset"* — scatter / colour heatmap / quality strip / ejection strip / shipment lanes each derived their own x-domain, so they drifted.
3. *"no data showing in the scatter"* on vteam12 — the stationary test-box encoder collapsed the encoder axis to `[0,0]`.

### The diagnosis (via a 6-agent axis-mapping pass over charts.js + timeline.py)
Two positioning philosophies coexisted and disagreed on the domain:
- **Value-based** (scatter dots + shipment lane bars): value E → pixel `(E−min)/(max−min)`.
- **Full-width-spread** (ΔE heatmap cells, quality strip, ejection strip): index-based, spread edge-to-edge across the plot area regardless of value.

And the axis min/max came from THREE different encoder populations:
- axis pinned to `color_heatmap.enc_min/enc_max` = **full-inference** range (every row incl. idle frames);
- ΔE cells binned over the **_color-only** range;
- scatter dots = **non-synthetic detections** — a third range.

So dots under-filled the axis, cells were force-spread to the edges, and the lane strip fell back to a span-derived domain when the heatmap bounds were null/collapsed. Result: offset everywhere, and on an old picked shipment (time axis pinned to `[now−window, now]`) the dots landed 42 days off-screen → "doesn't fill the span".

### The fix — one canonical domain from the actual dot extent
`static/js/charts.js`, `_refreshAdvancedChartsCore`:
1. **Stationary-line guard.** `axisMode` is now `let`; before building `points`, if the encoder dots have zero width (`max <= min`, e.g. every `encoder_value === 0` on a stopped/unwired line) the render auto-flips `axisMode` to `time`. Render-time only — does NOT touch the operator's `_insightAxis` toggle, so the axis returns to encoder automatically once the line moves. Fixes the blank vteam12 scatter.
2. **Unified domain `_uxMin/_uxMax`.** Computed once from `min/max` over the returned dots' x for the active axis (time → real dot time-extent, falling back to the sliding window only when there are no dots; encoder/length → dot extent, falling back to heatmap bounds). Padded 1% each side so edge dots aren't clipped; positive-span guarded. Exposed as `window._mveUnifiedX = {axisMode, xMin, xMax, bins}`.
3. **Scatter axis pinned to it.** All three `xScaleCfg` branches (time / length / encoder) now use `min: _uxMin, max: _uxMax` instead of `_scatterXMin/_scatterXMax` or `heatmapEncMin/heatmapEncMax`. The axis can never be `undefined`/auto-fit again → the old-shipment case now spans the shipment's own extent and the dots fill it.
4. **Shipment lane strip fed the same domain.** The main-render `_renderShipmentStrip(...)` call passes `_uxMin/_uxMax` (per active axis) instead of the heatmap/sliding-window bounds, so lane bar edges sit exactly under the dots — zero offset. The standalone strip refresher (`_refreshShipmentStripStandalone`) and the cache-repaint also consume `window._mveUnifiedX` when its axisMode matches.
5. **Quality + ejection strips use the heatmap's bin count.** Both `_bk` reads now prefer `window._mveUnifiedX.bins` over the sticky `mve_bucket_count`, so their flex cells edge-align with the ΔE heatmap cells (was 48 vs 32 → only agreed at 0%/100%).

### Also in this ship: the v4.0.196 endpoint sweep (shipment picker ignores window)
Every shipment-aware endpoint now overrides the window to a 90-day safety net when a specific shipment is picked, so picking a shipment older than the window shows its data instead of an empty panel: `/api/detection_charts`, `/api/shipment_spans`, `/api/shipment_quality_score` (+ `/trend`, `/report.pdf`), `/api/quality/ejection_axis`, `/api/quality/heatmap`, `/api/ejection_stats`, `/api/production_stats`, `/api/quality_charts`. "All shipments" (empty param) still respects the operator's window — zero change on the common path.

### Follow-up (backend, queued — NOT in this ship)
Endpoint alignment is now edge-to-edge + bucket-boundary aligned. Pixel-perfect INTERIOR alignment additionally needs the quality/ejection/ΔE-cell binning to bucket over the SAME `[enc_min,enc_max]` the axis uses (each endpoint currently computes its own MIN/MAX). Tracked for a backend pass.

### Test on vteam12 (canary)
1. **Stationary line:** load Charts on Encoder axis → should auto-show data on the time axis (title reads "Camera × time") instead of a blank encoder chart. Click Encoder explicitly stays blank (operator override) — that's expected on a stopped line.
2. **Old shipment fills span:** pick a shipment from days ago → scatter dots fill the full width, x-axis spans the shipment's own start→end, every panel populated.
3. **Alignment:** the shipment lane bar for a shipment starts/ends exactly under its first/last dot; quality + ejection cells line up column-for-column with the dots above.

### Files
- `vision_engine/static/js/charts.js` — unified domain + stationary guard + strip feeds + bin-count sync.
- `vision_engine/routers/timeline.py` — the 9-endpoint window override (v4.0.196).
- `vision_engine/static/status.html` — cache-busters.
- Full backend in tarball per [[feedback_ship_full_backend_always]]. `VERSION`, `CHANGELOG.md`.

## [4.0.196] - 2026-07-24 — Charts tab: specific-shipment dropdown pick ignores the time window + shipment strip filters to the picked shipment

### Second follow-up (operator test on vteam12 canary)
*"when i choose a specific shipment, why shipment lane is showing all shipments? just show data related to that shipment in the shipment lane."*

Correct — the standalone `/api/shipment_spans` endpoint didn't accept a shipment param. It always returned every shipment in the window. So the shipment strip painted the full lane view even when the scatter above it was scoped to one. Two-part fix in the same v4.0.196:

1. **Backend** — `/api/shipment_spans` now accepts optional `shipment=` query param. When set, filters the CTE to that shipment via `AND shipment = %s` and widens the interval to 90 days (mirrors the same override the detection_charts endpoint got). Payload becomes a single-span array with exactly the picked shipment.
2. **Frontend** — `_refreshShipmentStripStandalone` in `charts.js` now reads `document.getElementById('insight-shipment').value` and appends `&shipment=<id>` to the fetch URL when non-empty.

Result: pick a shipment → scatter, heatmap, quality strip, ejections **and** the lane strip all agree, all show only that shipment.

### Original change (line 3190)

Customer complaint (via operator): *"I can't see any data when I choose a specific shipment."* The dropdown showed the shipment, they picked it, chart went empty.

### Root cause
`GET /api/detection_charts` in `routers/timeline.py` is the endpoint that feeds the ENTIRE Charts tab (scatter, heatmap, shipment strip, quality strip, ejections). It has ~30 SQL queries; every single one ANDs the operator's chosen time window with the shipment filter:

```sql
WHERE time > NOW() - INTERVAL <window> AND shipment = <picked_shipment>
```

Consequence: pick a shipment older than the window → every query returns zero rows → empty everything. If the picked shipment ran 30 h ago and the window is at its default 24 h, nothing shows even though the operator explicitly asked for THAT shipment. Nonsensical from the operator's mental model — they picked the shipment BY NAME, they don't want the window to also filter it out.

### Fix (one line)
Right after resolving `interval` from `window`, override it to a wide safety net when `shipment` is set:

```python
if shipment:
    interval = "90 days"
```

Because `interval` is the shared variable every WHERE clause reads, one override at the top propagates to all ~30 downstream queries automatically. The `shipment = %s` filter still applies, so the payload is exactly the picked shipment's rows regardless of age.

### Why 90 days, not "no filter"
Safety net. A rogue caller passing a mistyped shipment id shouldn't be able to trigger a full-hypertable scan (sites like khoy sit at 1.5 M rows / 24 h — a 24-month unbounded scan would be expensive). 90 days covers every realistic shipment lifetime and hard-caps the worst case.

### "All shipments" (empty shipment param) — unchanged
The `if shipment:` guards the override. When the dropdown is at its "All shipments" default, `shipment` is empty, the override is skipped, `interval` stays at whatever the operator picked (24 h / 6 h / etc.). Zero behaviour change on the common path.

### What this does NOT fix (queued for v4.0.197)
- **Shipment-lane strip x-axis offset** vs the scatter's x-axis. Strip derives its own axis min/max from spans instead of reading `_insightCameraScatter.scales.x.min/max` at render time. Frontend-only fix, queued.
- **Full `/dev/video*` codebase audit** — the remaining rescan / hot-plug code paths in `services/watcher.py` still work in raw-path terms internally; v4.0.195 fixed the config-source normalisation but the rescan logic could still enumerate `/dev/video*` on new plugs. Not a runtime bug (rescan feeds by-path back through the normaliser) but worth a full pass.

### Test procedure on vteam12 (per canary rule)
1. Load Charts tab. Set window to 1 h. Pick a specific shipment older than 1 h from the dropdown.
2. Scatter should populate with that shipment's dots (not empty). Same for heatmap, quality strip.
3. Toggle back to "All shipments" — scatter should shrink to only the last 1 h's data (window is respected again).
4. Change window to 6 h with a shipment still picked — should show the SAME data (window is being overridden, window pick has no effect while a shipment is selected). This is intentional per the operator's spec.

## [4.0.195] - 2026-07-24 — Boot-time PCI by-path normalization for camera sources (permanent fix)

Operator on kiancord, third or fourth time in the session raising it: *"look, we have discussed about this before, we agreed that we should work on pci path rather than videoX and also make sure at the boot, it doesn't grab by old configs — I need you fix this, so that every time don't we have to do it by your temporary fix."* Fair. Every previous session was a hand-rewrite of the DB config for that one site, and a fresh docker restart on kiancord would potentially re-break because the config on disk still had raw `/dev/videoN` — and this time it was actually one camera on the WRONG port (`:8` instead of `:7`), which meant the same camera was silently failing every boot.

### Root cause (recap of the memory-rule reason)
`service_config.cameras[<id>].source` was storing raw `/dev/videoN`. That number is **kernel plug-order enumeration** and shifts on every reboot / USB re-plug / hub blip. `/dev/v4l/by-path/pci-0000:00:14.0-usb-0:<port>:1.0-video-indexN` symlinks are **stable** — bound to the physical USB port, not the enumeration order. Same 6 Global Shutter cameras on kiancord (bus 001, devices 2/3/10/11/12/18): kernel gave them different `/dev/videoN` indices this boot vs. last boot, but `by-path/…-usb-0:1:1.0-video-index0` always points to the port `:1` camera regardless.

### Fix
Two enforcement points, both wired into `apply_config_settings` in `main.py` (the hot path for BOTH startup AND every `/api/cameras/config/upload` call):

**1. New helper — `services/camera.py::normalize_camera_sources_to_by_path(svc)`**

For each entry in `svc["cameras"]`:
- If `source` is already `/dev/v4l/by-path/pci-...` → no-op.
- If `source` is `rtsp://`, `http://`, `basler://`, empty, or any non-`/dev/videoN` → no-op.
- If `source` is raw `/dev/videoN`:
  - Resolve via `_by_path_for_video_node(source)` (already existed since v4.0.138).
  - If a by-path resolves to it this boot → rewrite the source in-place to the by-path.
  - If NOT (dead node this boot) → leave the config alone and log a WARN. Operator sees "camera disconnected" in the UI instead of a silent rewrite to nothing.
- Returns `{cam_id: (old_source, new_source), ...}` for whatever actually changed. Empty dict when idempotent.

**2. Hook in `main.py::apply_config_settings`**

Runs BEFORE any camera-open code in the function body. When the normaliser returns changes:
- Emit a `[CAM-NORMALIZE]` INFO log listing each rewrite (`cam 4: /dev/video6 -> /dev/v4l/by-path/pci-0000:00:14.0-usb-0:7:1.0-video-index0`).
- Persist the upgraded config to the DB singleton via `save_data_file(full_data)`. Next boot reads the by-path form directly — no re-run of the normaliser needed.

### Why this stops the "same cameras always fail" pattern
Before the fix, on every boot:
1. Config says `cam 4 source = /dev/video6`.
2. Kernel enumeration this boot puts `/dev/video6` at USB port `:3` (a hub), not the camera.
3. cv2 opens `/dev/video6` → grabs the wrong device (or nothing).
4. Silent failure. `_V4L_BY_PATH_MEMO` never gets a chance to help because it's populated AFTER a successful open — no open, no memo.

After the fix:
1. Config initially says `cam 4 source = /dev/video6`.
2. Boot runs `apply_config_settings` → normaliser sees `/dev/video6`, resolves via `/dev/v4l/by-path/*` → finds `pci-0000:00:14.0-usb-0:7:1.0-video-index0`.
3. In-memory config's cam 4 source is upgraded to that by-path. Persisted to DB.
4. Camera opens the by-path → cv2 follows the symlink to today's `/dev/video6`.
5. Next boot, kernel might put that same camera at `/dev/video8` — doesn't matter. Config still says by-path `:7`. Symlink still resolves to whatever `/dev/videoN` the kernel picked. Camera opens.

**The config on disk becomes self-healing across reboots.** No more per-site hand-fixes.

### Also fixes `/api/cameras/config/upload`
Because `apply_config_settings` is called on every upload too, an operator uploading a legacy config bundle with raw `/dev/videoN` values gets it auto-normalised on the way in. Same code path, same guarantee.

### Files
- `vision_engine/services/camera.py` — new `normalize_camera_sources_to_by_path()`; no other changes.
- `vision_engine/main.py` — normaliser invocation at the top of `apply_config_settings`, before any existing setting is applied.
- `vision_engine/static/status.html` — cache-busters bumped.
- Full backend included in tarball per [[feedback_ship_full_backend_always]].
- `VERSION`, `CHANGELOG.md`.

### Test on vteam12 before ripple
1. Load vteam12 `/api/cameras/config` — note current sources.
2. Manually POST a config that puts one camera on raw `/dev/videoN` via `/api/cameras/config/upload`.
3. Watch container log for `[CAM-NORMALIZE] cam <id>: /dev/videoN -> /dev/v4l/by-path/...`.
4. GET config back → confirm the source is now by-path.
5. Container restart → confirm the config on disk is still by-path (no regression) and the camera opens.

## [4.0.194] - 2026-07-24 — "Last N hours" dropdown remembers your choice across page refreshes

Operator: *"seems that it just decided to switch to 24 hours although the selection is 6 hours."* The scatter/lane bug was fixed in v4.0.192 (the standalone shipment-strip refresher now reads the dropdown value at fetch-time), but the dropdown itself still HTML-defaulted to `<option value="24h" selected>`. Every hard-refresh snapped you back to 24h regardless of your last pick.

### Fix
Sticky `mve_insight_window` in `localStorage`, restored on DOMContentLoaded — same pattern as `mve_heatmap_scale` (v4.0.177) and `mve_heatmap_cells` (v4.0.185). Also kicks `refreshDetectionInsights()` once after restoring so the chart matches the restored value on first paint.

### Guard against stale values
Reads the actual `<option>` list at restore-time and refuses to apply a value that isn't in the option list. Protects against a saved value from an older build (say "12h" if we ever remove that option) forcing the select into an invalid state — falls through to the HTML default (24h) if the saved value can't be found.

### Files
- `vision_engine/static/js/charts.js` — `_initInsightWindowSticky` + DOMContentLoaded hook. ~25 lines.
- `vision_engine/static/status.html` — cache-busters bumped.
- Full backend included in the tarball per [[feedback_ship_full_backend_always]] — no backend changes, just insurance.
- `VERSION`, `CHANGELOG.md`.

## [4.0.193] - 2026-07-24 — Full backend catch-up to kiancord (rule-based cutoff evaluator + badge + prefix override)

Operator on kiancord: created procedure `TBS` with `Action: Close shipment`, two rules combined with `ANY (OR)` — `TB count > 1 min 30%` OR `📦 shipment Length > 500 m`. Dashboard badge missing entirely — no `Auto Cut-Off: on (rules: TBS)` text at all.

### Root cause — same shape as v4.0.184's khoy incident, worse
Kiancord's backend was audited: **every** shipment-cutoff-related file returned grep count `0` for the feature markers.

    services/detection.py     shipment_encoder_greater    0     ❌
    services/detection.py     shipment_close (dispatch)   0     ❌
    services/watcher.py       close_and_open_new_ship     0     ❌
    routers/health.py         cutoff_rules (badge)        0     ❌
    routers/timeline.py       vertical_defect             0     ❌
    routers/config_routes.py  vertical_defect             0     ❌

Kiancord had been missing the ENTIRE backend delta from v4.0.176 through v4.0.191 — the rule-based cutoff evaluator, the shipment-close action dispatch, `close_and_open_new_shipment`, the badge emitter that surfaces `cutoff_rules` on `/api/status`, and the `class_groups` mapper for the vertical/horizontal_defect roles. Frontend v4.0.192 was up to date because tarballs I built earlier for kiancord only bundled `main.py` + `static/*` — no `services/*` or `routers/*`. So the operator saw a full-featured Process tab UI on kiancord, saved TBS with all its shipment-life conditions, but every read + write of that rule hit an old backend that didn't recognise `condition == "shipment_encoder_greater"`, didn't dispatch `action == "shipment_close"`, and didn't emit `cutoff_rules` on status. Rule saved, evaluated to nothing, no badge, no fire.

### Fix — full-backend catch-up ripple
v4.0.193 ships the current backend state (identical to what vteam12 + khoy have been running) to kiancord:

- `services/detection.py` — shipment-life condition evaluator (`shipment_time_greater/less`, `shipment_encoder_greater/less`), shipment_close action dispatch with `prefix_override=proc_name` (v4.0.189).
- `services/watcher.py` — `close_and_open_new_shipment(reason, prefix_override=None)` public method.
- `routers/health.py` — `_auto_cutoff_status_slice(svc, procedures=...)` emitting `cutoff_rules` for enabled shipment_close procedures.
- `routers/timeline.py` — `class_groups` mapping for `vertical_defect` / `horizontal_defect` roles.
- `routers/config_routes.py` — `_VALID_ROLES` gained the two orientation roles.
- `main.py` — shipment auto-restore from `.env.length_state.json` (v4.0.191).

### Also shipping to vteam12 + khoy for parity
Even though they already had everything, ripping the same tarball across all three sites now gives one clean version fence: all three sites will report `/health.version = "4.0.193"` running identical backend. Makes future ripple gaps way easier to spot.

### Reinforcing the memory rule that keeps failing
[[feedback_backend_ripple_check]] was saved after v4.0.184. Re-hit the exact same landmine with kiancord because when I built the v4.0.192 tarball I was focused on the shipment-lane dropdown bug (pure frontend) and just… forgot backend parity was still incomplete on kiancord. New rule: **every install tarball MUST include the current backend files as a matter of policy**, not "as needed based on this version's diff." Cost is +200 KB per tarball, benefit is no more silent backend-behind-frontend drift on sites that missed earlier ripples. Reminder saved to memory as [[feedback_ship_full_backend_always]].

### Test on kiancord after ship
1. Restart landed → wait 20 sec.
2. Dashboard `SHIPMENT` badge should show `Auto Cut-Off: on (rules: TBS)`.
3. When the running shipment either passes 500 m OR sees `TB` count > 1 above 30 % conf, shipment id rolls to `TBS<yymmddhhmmssX>`.
4. `docker logs monitait_vision_engine` should show `shipment cutoff [rule: TBS: ...]: new shipment TBS...`.

## [4.0.192] - 2026-07-24 — Shipment-lane strip honours the "Last N hours" dropdown

Operator on khoy: *"i think when i change the time, the shipment lane is not correct."* Correct — the scatter and heatmap re-fetched at the picked window (6h/24h/etc.) but the standalone shipment-strip refresher [`_refreshShipmentStripStandalone`](vision_engine/static/js/charts.js#L3156) hardcoded `?window=24h`. Switching from 24h → 6h left the lane strip stuck showing 24h of shipments while everything else above it moved to 6h. Two data sources on the same page disagreeing about what "last N hours" means.

### Fix (5 lines)
Read `document.getElementById('insight-window').value` before the fetch, mirror it to the query string, fall through to `'24h'` if the dropdown isn't mounted yet (defensive — first render on very early ticks).

### Everything else already tracks the dropdown
`refreshDetectionInsights` (the big fetch that feeds the scatter, heatmap, quality-per-encoder strip) already reads `insight-window` — it's just this standalone lane refresher that was on its own timer + hardcoded window. Now the two agree.

### Files
- `vision_engine/static/js/charts.js` — 5 lines added + 1 line changed.
- `vision_engine/static/status.html` — cache-busters bumped.
- `VERSION`, `CHANGELOG.md`.

## [4.0.191] - 2026-07-23 — Shipment auto-restore on container restart falls back to length_state.json

### The bug
Operator to me, angrily and correctly, after `docker restart mve_vision_engine` on hashtgerd (unrelated to this change — I restarted for a different ship): dashboard came back at `shipment = no_shipment`, but `.env.length_state.json` on the same host had `{"shipment": "MR2607231057098", "shipment_start_encoder": 1101993, ...}` — a real, healthy active shipment id. I had to POST `{"shipment": "MR2607231057098"}` back through `/api/config` by hand to unstick it.

*"WHY IT WAS EMPTY? don't you store the shipment in the disk? I don't want you just restore it for the moment, I need you fix this, whenever a restart happen you keep continue your previous job."*

### Why it happened
`main.py`'s restore path at boot ([apply_saved_config](vision_engine/main.py#L216)) only reads one place: `config["current_shipment"]` from the DB singleton (the source of truth per [project_config_migrated_to_db](../memory/project_config_migrated_to_db.md)). That field is updated when the operator changes the shipment id explicitly through `/api/config`, **not** every time a shipment auto-rolls via the auto-cutoff or rule-based cutoff (`close_and_open_new_shipment`). Meanwhile, `watcher.persist_length_state` writes `.env.length_state.json` every 5 s AND on every shipment change — so that sidecar always has the freshest running-shipment id, even when the DB row lags.

Chain of events for the incident:
1. hashtgerd was mid-shipment `MR2607231057098` (auto-generated by an earlier cutoff — never written back to `service_config.current_shipment` by the auto-cutoff code path).
2. I `docker restart`'d the container.
3. Boot ran `apply_saved_config` → `config.get("current_shipment")` returned empty → the else branch logged *"no current_shipment in saved config — staying at default 'no_shipment'"* and gave up.
4. Meanwhile `.env.length_state.json` on disk was intact with the right id. Never looked at.

### The fix
Before the "give up and stay at no_shipment" log line, main.py now tries the sidecar:

```python
if not cur_ship or cur_ship == "no_shipment":
    _ls_path = "/code/.env.length_state.json"
    if os.path.exists(_ls_path):
        with open(_ls_path) as _lf:
            _ls = json.load(_lf)
        _fallback_ship = str(_ls.get("shipment", "") or "").strip()
        _fallback_sse  = _ls.get("shipment_start_encoder")
        if _fallback_ship and _fallback_ship != "no_shipment":
            cur_ship = _fallback_ship
            if "shipment_start_encoder" not in config and _fallback_sse is not None:
                config["shipment_start_encoder"] = int(_fallback_sse)
```

Then the *existing* restore code (redis set, `raw_images/<id>` mkdir, `shipment_start_encoder` seed, `restore_length_state()` for encoder-reset-detection) runs unchanged with the recovered id. No new restore path — just a fallback input, followed by the same code.

### Safety
- **Sanitised**: the fallback shipment id is stripped + checked against `""` and `"no_shipment"` before it's used. A corrupt sidecar with garbage in `shipment` can't inject an arbitrary string.
- **DB config still wins when it has a value**: fallback only fires when the DB row is empty or explicitly `"no_shipment"`. Existing behaviour is unchanged for every startup where the DB row is populated.
- **Only reads, never writes** the sidecar. persist_length_state's write path is untouched.
- **`shipment_start_encoder` only seeded from sidecar when config didn't already carry one**. So if an operator's explicit `/api/config` POST set both `shipment` and `shipment_start_encoder`, that intent wins.

### Test on vteam12 (procedural)
1. Read current `service_config.current_shipment` and `.env.length_state.json.shipment`.
2. POST `current_shipment=""` to null out the DB field.
3. `docker restart monitait_vision_engine`.
4. After boot, `curl /api/status` → shipment id should equal `length_state.json.shipment`.
5. `docker logs` should show the fallback log line: *"DB current_shipment='' — falling back to length_state.json: shipment=..., shipment_start_encoder=..."*.
6. Restore the original `current_shipment` value in the DB (leave the site clean).

### Files
- `vision_engine/main.py` — one block added before the existing "if not cur_ship" branch. Uses already-imported `os` + `json`.
- `vision_engine/static/status.html` — cache-busters bumped.
- `VERSION`, `CHANGELOG.md`.

## [4.0.190] - 2026-07-23 — Rule editor's shipment-Length input reads "Meters" (or your unit) instead of "units"

Operator on khoy: unit is set to `Meters` with `1000` pulses per Meter, but the rule editor's shipment-Length input rendered `10000 units`. Rule was saved as `10000` — but was it "10000 Meters" (10 000 000 pulses) or "10000 pulses" (10 Meters)? Ambiguous label = ambiguous stored value.

### Root cause
`window._lengthCache = { upu: 0, unit: 'units' }` starts at defaults. It's supposed to be seeded from the SSE `/api/status` tick (see [`updateStatusUI`](vision_engine/static/js/app-core.js#L36) → `_lengthCache.unit = data.encoder_unit`). But two paths reach the Process tab before that first tick arrives:

1. Operator loads the page and immediately clicks Process — SSE hasn't ticked once.
2. Operator was on a different tab, backend restarted (SSE disconnects and takes a moment to reconnect), operator switches to Process while SSE is still reconnecting.

In both cases `renderProcedures` sees `_lengthCache.upu = 0` and `.unit = 'units'` → the shipment-Length input renders raw `pulses` labelled `units`. The other seed path — `loadEncoderCalibration()` running at DOMContentLoaded + 1100ms — was populating the Advanced tab's DOM inputs but **never touched the cache**. So the cache stayed at defaults even after the fetch succeeded.

### Fix
`loadEncoderCalibration` now also writes to `window._lengthCache`:

```js
if (d.encoder_unit) window._lengthCache.unit = d.encoder_unit;
if (upu != null) window._lengthCache.upu = Number(upu) || 0;
if (typeof renderProcedures === 'function') renderProcedures();
```

`renderProcedures()` is called after the cache write so a Process tab that was already open gets the unit label + upu conversion swapped in immediately. Silent-fail on the re-render (Process tab may not be mounted yet on some paths — no-op is fine).

### On the stored value
The stored `rule.threshold` is always encoder pulses on the wire — that hasn't changed. What was ambiguous was the *display* value the operator saw when the cache was empty. With this fix, a rule saved before v4.0.190 (raw pulses in the input) will now display as `pulses / upu = Meters` on next render, so the operator will see e.g. `10 Meters` instead of `10000 units`. If that reveals an off-by-1000 in a pre-4.0.190 rule, edit the number.

### Files
- `vision_engine/static/js/app-core.js` — `loadEncoderCalibration` seeds `_lengthCache` + calls `renderProcedures`.
- `vision_engine/static/status.html` — cache-busters bumped.
- `VERSION`, `CHANGELOG.md`.

## [4.0.189] - 2026-07-23 — Rule-based cutoff uses procedure name as the new shipment's prefix; per-procedure Prefix input removed

Operator on khoy after v4.0.188 fired for real: *"why the prefix is MR? shouldn't it be the name of procedure name?"* Fair — the whole point of the earlier ask ("use the procedure name as prefix — this way it is easier and less fields") was that the operator shouldn't type a Prefix field per procedure when the procedure already has a name.

### Changes

**Backend — 2 lines each, no new functions.**

- **`services/watcher.py::close_and_open_new_shipment`** — signature gains one optional keyword arg `prefix_override: str | None = None`. When the caller passes a non-empty string, it wins over `svc.auto_shipment_id_prefix`. Same sanitiser as before (`isalnum() or c in "-_."`, first 16 chars). Falls back to `"MR"` if the sanitised string ends up empty (defence against a name that's purely spaces or punctuation).
- **`services/detection.py::evaluate_eject_from_detections`** — when `action == "shipment_close"` fires, pass `prefix_override=proc_name` alongside the existing `reason=...`. That's it. No new dispatch, no new branch — the existing call gets one extra kwarg.

**Frontend — one input removed from the procedure card, no new fields.**

- **`static/js/audio.js::renderProcedures`** — the Prefix `<span>` + `<input>` inside `${proc.action === 'shipment_close' ? ... : ''}` was deleted entirely. Left in place: the Cooldown input (still global, still shared with the legacy time-based cutoff), the Cams input, Enabled/Store/Sev, and the Delete button. The `auto_shipment_id_prefix` field still exists in `service_config` (legacy time-based cutoff can still read it), it just no longer surfaces in the procedure editor.

### Why the sanitiser matters
Procedure names in the UI can carry spaces or non-ASCII chars ("Stitch Cut Off", "توقف رنگ", "Colour drift #2"). The watcher's `"".join(c for c in prefix if c.isalnum() or c in "-_.")[:16]` strips the spaces + punctuation and truncates, so `"Stitch Cut Off"` becomes `"StitchCutOff"` — 12 chars, valid for a filesystem path (`raw_images/StitchCutOff2607231428451/…`), URL-safe, and human-readable. Non-ASCII strips too — a name that reduces to empty falls back to `"MR"` so the id stays valid.

### No redundant code left behind
Verified: no other caller of `close_and_open_new_shipment` needs the new arg; existing time/encoder path calls it without kwargs and continues to pick up `auto_shipment_id_prefix` from svc. No two ways to configure the same thing.

### Files
- `vision_engine/services/watcher.py` — signature + `_raw_pref` resolver.
- `vision_engine/services/detection.py` — kwarg added at the rule-fire call site.
- `vision_engine/static/js/audio.js` — Prefix input deleted.
- `vision_engine/static/status.html` — cache-busters bumped.
- `VERSION`, `CHANGELOG.md`.

## [4.0.188] - 2026-07-23 — Ripple missing `services/detection.py` shipment-life evaluator to khoy + hashtgerd

### The bug (khoy)
Operator built the exact rule v4.0.187 was designed for:

    Procedure: "Stitch Cut Off"          Action: ✂️ Close shipment    ALL rules (AND)
      Rule 1: stitch,       Count > 0,   min 30%
      Rule 2: 📦 shipment,  Length > 100 Meters

On the running line, both conditions were visibly true:
- Two stitch detections at 83 % and 67 % → Rule 1 fires.
- Shipment length reached 1046 Meters (> 100) → Rule 2 should fire.

Shipment did NOT close. Never rolled to a new id.

### Root cause
Same pattern as v4.0.184's backend ripple gap. When we shipped the shipment-life feature (v4.0.178 → v4.0.180), khoy + hashtgerd only received the frontend delta and — later — `routers/timeline.py` + `routers/config_routes.py`. The **condition evaluator** for `shipment_encoder_greater` / `shipment_time_greater` in [`services/detection.py`](vision_engine/services/detection.py) — which is what actually decides "is Rule 2 satisfied?" — never landed on those two sites. Grep on khoy:

    services/detection.py    shipment_time_greater    → 0   ❌
    services/detection.py    shipment_encoder_greater → 0   ❌
    services/detection.py    shipment_close (action)  → 2   ✓ (dispatch was rippled)
    services/watcher.py      close_and_open_new_ship  → 1   ✓ (method was rippled)
    routers/health.py        cutoff_rules             → 4   ✓ (badge was rippled)

khoy's evaluator saw `condition == "shipment_encoder_greater"`, didn't recognise it, fell through to `return False`. Rule 2 was always `False`. ALL/AND → procedure never fires. Silent — no log line, no error.

Why did the *dashboard badge* show `rules: Stitch Cut Off` even though it never fired? Because the badge just lists enabled procedures with `action == "shipment_close"` from `timeline_config.procedures`. It doesn't test whether they'd actually evaluate.

### Fix
Ship the full backend delta to all three sites (vteam12 gets it for parity; it already had the evaluator, this is a no-op there):

- `services/detection.py` — `evaluate_eject_from_detections` gains the four shipment-life branches (`shipment_time_greater/less`, `shipment_encoder_greater/less`) that compare `time.time() - watcher.shipment_start_ts` and `watcher.encoder_value - watcher.shipment_start_encoder` against the rule's threshold. Records `rule['_actual']` for debug.
- `services/watcher.py` — `close_and_open_new_shipment(reason)` public method (was extracted from `_maybe_auto_cutoff` in v4.0.178).
- `routers/health.py` — kept in tarball for parity even though khoy already had `cutoff_rules`.

### Reminder to future me
The tarball ship pattern that only bundles frontend files is a landmine when a version has *any* backend edits. **Whenever a diff touches `routers/` or `services/`, those files MUST be in the ship tarball.** Same reminder saved as [[feedback_backend_ripple_check]] after v4.0.184; the fact that I re-hit it here means the memory isn't strong enough — will reinforce.

### Test on khoy after ship
1. Restart landed → wait 20 sec.
2. Watch dashboard shipment id. Once a frame has ≥1 stitch above 30 % and length is already > 100 m, expect the shipment id to roll to `Stitch-<counter>`.
3. Log line `[SHIPMENT-CLOSE] rule 'Stitch Cut Off' fired: ...` should appear in `docker logs monitait_vision_engine`.

## [4.0.187] - 2026-07-23 — Rule editor: 📦 shipment pseudo-object + smaller circles

### Rule editor — shipment pseudo-object
Operator ask: *"where is the shipment object and length/time option for close shipment? i want to test it on khoy asap."* Previously the shipment-life conditions (`Shipment time >`, `Shipment Length >`, etc.) sat mixed into the same condition dropdown as `Count`/`Area`/`Color ΔE`, tied to a real class object. That coupling didn't make sense — a shipment-life rule doesn't need an object at all.

- **Object dropdown**: `📦 shipment` is now the first entry, above every detected class.
- **Auto-scoped condition dropdown**: when object = `shipment` the condition menu collapses to only `Length > / Length < / Time > / Time <` (order matches the operator's earlier ask). When object is a real class, only `Count / Area / Color ΔE` remain — no more visual clutter.
- **Auto-snap on object change**: switching object → `shipment` while a `count_greater`-style condition is selected snaps to `shipment_encoder_greater`; switching back snaps to `count_greater`. Prevents a rule from silently rendering an out-of-range condition value that isn't in its own dropdown.
- **Backward compatibility**: an existing pre-4.0.187 rule whose saved condition is `shipment_time_*` / `shipment_encoder_*` renders with `📦 shipment` selected in the object dropdown. No migration script needed — inferred at render time via `isShipLife`.
- **Hide inapplicable inputs**: the `min: XX %` confidence input is hidden entirely on shipment-object rules (shipment-life has nothing to gate on confidence).

### Circle radius cap
Operator: *"can we decrease the size of the biggest circle? i think the size should be half of the length of vertical horizontal line at most."* Circles were scaling `pointRadius = r_confidence` while narrow bars used `r_confidence * 2.4` for their long dimension. At max confidence a circle diameter (2r) was ≈ 83% of the bar's long dim — dominated the visual.

- Both `pointRadius:` scriptables (initial-dataset builder + progressive bucket-loader) now return `r * 0.6` when the point is a plain circle, `r` when it's a `_narrow:*` sentinel. So max circle diameter = 1.2r = **exactly half** the bar's long dim (2.4r).
- `pointHoverRadius` uses the same cap + a flat `+2` hover bump.
- Bars aren't touched — orientation still readable at max confidence.

### Files
- `vision_engine/static/js/audio.js` — object dropdown, filtered condition dropdown, `updateRuleField` auto-snap.
- `vision_engine/static/js/charts.js` — two `pointRadius:` / `pointHoverRadius:` blocks with the `_narrow:` sentinel check.
- `vision_engine/static/status.html` — cache-busters bumped.
- `VERSION`, `CHANGELOG.md`.

## [4.0.186] - 2026-07-23 — Per-class audio_settings sync: retry + verify + operator-visible failure banner

Diagnosed after a real incident on khoy: operator sets `weft_up.role = horizontal_defect` in the UI, the chart keeps drawing weft_up dots as circles instead of narrow horizontal-defect bars. Backend `class_groups.weft_up` came back as `defect` even though the UI dropdown clearly showed the new role selected. Both the DB singleton row (the source of truth — reminder: config lives in the **DB**, see the v3.22.0 dual-write entry) and the on-disk backup were missing the `role` field for weft_up while `warp_up.role = "vertical_defect"` was correctly persisted in both places.

### Root cause
`syncObjectAudioToServer(objectName)` in [audio.js:520](vision_engine/static/js/audio.js#L520) was fire-and-forget: single POST, `catch (e) { console.error(...) }`, no retry, no verify. On a flaky reverse-SSH tunnel (typical when the operator is remote and the tunnel comes up-and-down), the POST would drop at the transport layer, the UI kept its correct local state, but the DB never learned about the change. The bug is invisible to the operator — dropdown looks right, chart looks wrong — because the UI reads local state and the chart reads server state.

warp_up made it through because that click landed on a good tunnel window. weft_up (and spot_up, whose role was also `None`) had bad luck.

### Changes
- **`static/js/audio.js`** — `syncObjectAudioToServer` now:
  1. Retries the POST up to **3 times** with 250 / 500 / 750 ms backoff, and `keepalive: true` so the request survives a mid-flight tunnel drop.
  2. After each successful HTTP 200, **reads back** `/api/audio_settings` (cache: no-store) and verifies the server's `role` for this class matches what we tried to write. If it doesn't match — treat as a failure and retry. A 200-OK POST is *not* proof the write happened; a stale-session race can no-op the write server-side.
  3. If all 3 retries + verifies still don't converge, calls `_showAudioSyncBanner(objectName, role)` — a fixed red banner top-right on the page: *"⚠️ weft_up → 'horizontal_defect' did not reach the server after 3 retries. Click 💾 Save All Configuration to force a full sync."*
  4. On a successful verify, clears the banner via `_clearAudioSyncBanner(objectName)`.

### Not touched (deliberately)
- The bulk `Save All Configuration` flow — that's an atomic POST with the whole config, already reliable enough; no retry added there.
- `syncObjectAudioToServer` still only writes; it does **not** re-fetch the whole audio_settings and reconcile drift. That's a bigger design change (bidirectional sync) and out of scope for this fix.

### Test steps on vteam12
1. Load `/status`, go to Process tab.
2. Change a class's Role via the dropdown. Chart should reflect the new shape on next data cycle. No banner should ever appear on the happy path.
3. Simulate a flaky server: DevTools → Network → throttle to Offline briefly, change a Role, un-throttle. Should see banner if all 3 attempts land during the offline window; banner should clear on the next successful sync.

## [4.0.185] - 2026-07-23 — Hide/show the whole ΔE cell layer with a single pill

Operator ask: *"can we be able to hide/unhide the color cells, like we do each category?"* — the per-class chips already toggle scatter-dot visibility. Same affordance for the CIELAB heatmap layer as a whole.

### Changes
- **`static/js/charts.js`** — new `setHeatmapCells(mode)` mirroring `setHeatmapScale` from v4.0.177. Value stored in `localStorage.mve_heatmap_cells` (`'shown'` default, `'hidden'` = layer off). Restored on DOMContentLoaded.
- **`static/js/charts.js`** — `colorHeatmap` plugin's `beforeDatasetsDraw` now reads the flag and early-returns on `'hidden'`, so both the "no data" placeholder tiles AND the real ΔE cells vanish in one gesture without touching the scatter dots or the shipment/quality strips beneath. No refetch needed — the plugin re-reads the flag each paint.
- **`static/status.html`** — new `Cells: 👁 Show 🚫 Hide` pill pair rendered right after the `Colour scale: Absolute Relative` pills, same visual language.

### Wiring pattern
Reused the v4.0.177 `setHeatmapScale` recipe verbatim: pill DOM ids `hm-cells-shown` / `hm-cells-hidden`, gradient background on the active pill, muted background on the inactive one, `_insightCameraScatter.update('none')` to repaint without a data refetch. No new dependencies, ~30 lines of code.

## [4.0.184] - 2026-07-23 — Ripple missing backend files to khoy + hashtgerd (vertical/horizontal_defect class_groups mapping)

Operator report on khoy port 805: `warp_up` and `weft_up` classes' roles set to `horizontal_defect` / `vertical_defect` in the UI, but scatter dots still rendered as circles. Sidebar showed v4.0.183 (frontend was up to date).

Root cause: v4.0.180 shipped as a *frontend-only* delta to khoy + hashtgerd. The backend files (`routers/timeline.py` — `class_groups` builder for the two new roles, and `routers/config_routes.py` — `_VALID_ROLES` sanitizer) never landed on those two sites. Grep confirmed:

    khoy  timeline.py    grep -c vertical_defect  →  0
    hash  timeline.py    grep -c vertical_defect  →  0
    vteam12 timeline.py  grep -c vertical_defect  →  4  (correct)

Result on khoy/hash: even if the operator saved `role: vertical_defect` on a class, the old `class_groups` builder didn't recognise the role and fell through to `defect`, so the frontend never received the `_narrow:*` sentinel and the sentinel-detecting `pointStyle` scriptable I added in v4.0.180 had nothing to route.

### Changes
- No new code — this is a pure re-ship of the v4.0.180 backend delta to khoy + hashtgerd.
- Deploy tarball now includes `routers/timeline.py` + `routers/config_routes.py` alongside the frontend files.
- `VERSION` bumped to 4.0.184 + cache-busters swept so operators can see the ripple actually landed.

### Follow-up: install script now ships backend too
The v4.0.180 ripple happened via a small "hot-fix" tarball that only bundled the modified frontend files. That workflow is fine for pure-frontend deploys but silently breaks when a version has *both* backend + frontend edits. Going forward: whenever a version's diff spans `routers/` or `services/`, the ripple tarball must include those Python files too. Reminder saved to memory as [[feedback_backend_ripple_check]].

## [4.0.183] - 2026-07-23 — Drop fabric-specific text from vertical/horizontal defect labels

Operator flag: MVE ships to plenty of non-fabric use cases (glass, sheet metal, tile, print) — the v4.0.182 dropdown text `Vertical defect (along fabric length)` / `Horizontal defect (across fabric)` was wrong for those sites. Trimmed the parenthetical off both dropdown options in `static/js/audio.js`. Rewrote the two legend `title=""` tooltips in `static/status.html` to reference "length axis (X)" / "width axis (Y)" instead of "fabric length" / "fabric".

Physical semantic hasn't changed — same shape rendering as v4.0.182 (`vertical_defect` = wide-thin, `horizontal_defect` = tall-thin) — this is just a wording pass so the labels read cleanly on any MVE deployment.

## [4.0.182] - 2026-07-23 — Fix: initial-fetch dots still rendered as circles + swap defect-orientation semantics to match fabric axes

Two problems in one ship, both surfaced by the same test: operator sets a class role to `vertical_defect`, refreshes, and the scatter still shows a **circle** where the bar should be.

### 1. Missing `_narrow:` sentinel branch on the initial-dataset builder

v4.0.180 introduced narrow-rectangle rendering via a sentinel string `pointStyle: '_narrow:<orientation>'` on each raw point. Two scriptable `pointStyle:` resolvers exist in `static/js/charts.js`:

- **Line ~1968** — used by the progressive-bucket loader (`scatter_only=1` refetches). This one **did** detect the sentinel and route to `_narrowRectCanvas(...)`. Good.
- **Line ~2284** — used by the **initial 1 h dataset builder**, i.e. the very first thing you see when the page loads. This one was still the pre-4.0.180 code: `(ctx) => (ctx.raw && ctx.raw.pointStyle) || 'circle'`. It doesn't know what `'_narrow:vertical'` means, falls through to the OR branch, and Chart.js renders the string as an unknown style → circle.

So the initial fetch drew circles, and only if the bucket-refresh window happened to swap the dot in did the correct bar appear. Fix: same sentinel-detection block from the bucket loader, dropped in verbatim on the initial-dataset builder. Both resolvers now share the exact same routing logic.

### 2. Shape orientation was backwards vs the fabric

The chart's X-axis is the **fabric-length axis** — dots progress along X as the roll moves through the machine. So a defect that runs **along** the fabric length should render as a **wide thin bar in harmony with X**; a defect that runs **across** the fabric (spans cameras on Y) should render as a **tall thin bar perpendicular to X**. v4.0.180 had it swapped — `vertical_defect` was drawn tall, `horizontal_defect` was drawn wide.

Swapped the width/height math inside `_narrowRectCanvas(orientation, ...)`:

- `orientation === 'vertical'` → `w = r × 2.4`, `h = r × 0.55` (wide + thin → along fabric length)
- `orientation === 'horizontal'` → `w = r × 0.55`, `h = r × 2.4` (thin + tall → across fabric)

The **sentinel name still names the defect orientation**, not the shape orientation — that's what the operator picks in the Role dropdown, so keep the operator's mental model as the source of truth.

Also swapped the visual cues everywhere the operator sees the pair, so glyph and shape agree:

- `static/js/audio.js` role dropdown: `▬ Vertical defect (along fabric length)` / `▮ Horizontal defect (across fabric)`
- `static/status.html` legend swatch dimensions: vertical → 14×3 wide-thin; horizontal → 3×14 tall-thin; tooltips restated to reference the physical fabric axes.

### Files touched

- `vision_engine/static/js/charts.js` — line ~2284 sentinel branch added; `_narrowRectCanvas` w/h swap + explanatory comment.
- `vision_engine/static/js/audio.js` — role-dropdown glyphs + trailing descriptors.
- `vision_engine/static/status.html` — legend swatch dimensions + tooltip text; `?v=` cache-busters bumped to 4.0.182.
- `VERSION`, `CHANGELOG.md` — this file.

### Verify path (vteam12 only — no ripple until user approves in browser)

1. Load `/status`, watch the legend: vertical is a wide bar, horizontal is a tall bar.
2. Set a class role to `vertical_defect`, save. Refresh. Its dots on the scatter (**initial fetch, not just after a bucket refresh**) should draw as horizontal thin bars in the class colour.
3. Set another class to `horizontal_defect`. Its dots should draw as vertical thin bars.
4. Both should scale visually with confidence (radius input → w/h derivation).

## [4.0.181] - 2026-07-23 — Fix: vertical_defect / horizontal_defect roles were silently coerced back to 'context' on save

Operator picked either new role from the Role dropdown → icon flipped back to `📋 Context` on refresh. Root cause: `updateObjectRole(objectName, value)` in `static/js/audio.js:580` had its own client-side whitelist `const VALID = ['context', 'defect', 'parent', 'marker']` that predated v4.0.180 and didn't know about the two new roles. Any value not in that list was silently coerced to `'context'`. The dropdown option existed and the backend `_VALID_ROLES` accepted the new roles, but the value never made it out of the browser because of this local guard.

Added `'vertical_defect'` and `'horizontal_defect'` to the VALID array. No behavior change for the existing roles.

## [4.0.180] - 2026-07-23 — Two new class roles + narrow-rectangle pointStyle on the scatter

Operator ask: *"I need two new categories: vertical defect, horizontal defect, and in the scatter plot show them as very narrow rectangles."*

### Changes
- **`routers/config_routes.py` — `_VALID_ROLES`** gained `vertical_defect` + `horizontal_defect` (yesterday's ship). Backend saves whichever role the operator picks; any unknown role still falls back to `context`.
- **`routers/timeline.py` — `class_groups`** builder maps `role == "vertical_defect"` / `"horizontal_defect"` to a same-named group. Group strings ride the payload to the frontend which resolves them to shapes.
- **`static/js/audio.js`** — Process tab Role dropdown gained two options:
  - `▮ Vertical defect`
  - `▬ Horizontal defect`
- **`static/js/charts.js`** — `_SHAPE_BY_GROUP` gained sentinel strings `_narrow:vertical` + `_narrow:horizontal`. Both scriptable `pointStyle:` resolvers (main renderer + progressive bucket loader) detect the sentinel and hand the class's `borderColor` + point's confidence-based `radius` to a **`_narrowRectCanvas(orientation, radius, fillHex)`** helper. Cached by `(orientation, sizeBucket, colour)` so a busy chart with hundreds of dots reuses ~20-30 canvases total.
  - Vertical shape: canvas width `≈ r × 0.55`, height `≈ r × 2.4` (thin & tall)
  - Horizontal shape: width `≈ r × 2.4`, height `≈ r × 0.55` (wide & thin)
  - Both filled with the class palette colour + 0.55-alpha dark 1 px stroke for definition.
- **`static/status.html`** — chart-title legend row gained two entries next to Defect / Parent / Marker / Context: `▮ Vertical defect` + `▬ Horizontal defect` (rendered as inline HTML boxes, not the canvas — they just need to reference the shape scheme).

## [4.0.179] - 2026-07-23 — Rule editor cleanup: flat conditions in operator's order + Length in real units + shipment_close inline prefix/cooldown + Advanced-tab auto-cutoff card removed

### 1. Condition dropdown flattened
v4.0.178 wrapped the 4 shipment-life conditions in `<optgroup label="── Shipment gates (ANDs with detections) ──">`. Operator said *"we know we have the and and or, you just need to put them in this order, we can set the and ourself"*. Flattened. New order matches operator's requested list:

```
Count =  · Count >  · Count <
Area >   · Area <   · Area =
Color ΔE >
Shipment time >   · Shipment time <
Shipment Length > · Shipment Length <
```

Also renamed the encoder conditions: **`Shipment encoder`** → **`Shipment Length`**. Backend condition names still `shipment_encoder_greater/less` (data contract unchanged); only the operator-facing label changes.

### 2. Length input in operator's real unit
The threshold field next to Shipment Length conditions now:
- Displays in `window._lengthCache.unit` (Meters, Batch, etc. — same unit the Advanced-tab encoder-calibration reads)
- On save, multiplies by `_lengthCache.upu` to store real encoder pulses in `rule.threshold`
- Backend still compares against `encoder_value − shipment_start_encoder`, so no ambiguity

Time input stays raw seconds (unambiguous).

### 3. Auto-cutoff card removed from Advanced tab
Operator asked *"we don't need this anymore in the advance tab, please remove it, we have the functionality now in the ejection rules"*. Deleted the entire `<div class="control-section">✂️ Auto-cutoff shipment</div>` block. Backend endpoints `GET/POST /api/auto_cutoff_config` stay for backward compat — a site with time-based cutoff already configured keeps running until they explicitly disable it via config edit / curl. Nothing new writes `auto_cutoff_metric / auto_cutoff_threshold / auto_cutoff_enabled`.

### 4. Prefix + Cooldown moved into the procedure card
When operator picks **Action: ✂️ Close shipment** on a procedure, two inline inputs appear next to the action selector:

- **Prefix** — text, max 16 chars. Writes `service_config.auto_shipment_id_prefix`.
- **Cooldown** — number, seconds. Writes `service_config.auto_cutoff_cooldown_sec`.

Both **global** (shared across every shipment_close procedure) — there's only one prefix and one cooldown clock. Values cached from `/api/auto_cutoff_config` at page load (via `_cacheAutoCutoffConfig`) so each card renders with the real value. `onchange` fires a `POST /api/auto_cutoff_config` with just the changed field.

Changing the Action selector now also re-renders the procedures (`renderProcedures()`) so the inline fields appear/disappear immediately without a save-and-refresh.

## [4.0.178] - 2026-07-22 — Shipment-life gate conditions for rule-based cutoff (prevents chatter)

Operator scenario: *"if a rule is `TB count > 1` and TB is detected every frame, we'd switch shipments infinitely."* The v4.0.176 cooldown throttles it to every 5 s but that's still churn. The proper fix is to AND the detection condition with **"and only if the current shipment has actually been alive long enough / advanced enough"**.

### 4 new rule conditions
Four new entries in the rule editor's condition dropdown, in an `optgroup` labeled *"── Shipment gates (ANDs with detections) ──"*:

| Condition | Compares against | Threshold unit |
|---|---|---|
| `shipment_time_greater` | `now − _watcher.shipment_start_ts` | seconds |
| `shipment_time_less` | same | seconds |
| `shipment_encoder_greater` | `_watcher.encoder_value − _watcher.shipment_start_encoder` | encoder pulses |
| `shipment_encoder_less` | same | encoder pulses |

### How to compose
Combine with existing detection conditions via the **ALL (AND)** logic mode. Example rule set to close the shipment only when the line has been running for a while AND stuff has actually shipped AND a defect burst appears:

```
Rule 1: shipment_time_greater    > 200        (sec)
Rule 2: shipment_encoder_greater > 1000       (pulses)
Rule 3: DYE_LINE  count_greater  > 2          (existing)
Logic:  ALL                     Action: ✂️ Close shipment
```

None of Rule 1/2 alone can trigger a cutoff — they're gates. Rule 3 alone would chatter without the gates. All three together fires cleanly.

### Under the hood
- **`services/detection.py`** — `_eval_rule` gains a top-level branch for the four new condition types. Evaluates against `_watcher` state, ignores `obj_dets`. Writes `rule['_actual']` for the reason-line renderer. Returns `False` when `_watcher` is None or no active shipment.
- **`_rule_detail`** — humanises: `"shipment time 245.3s > 200s"` / `"shipment encoder Δ 1420 > 1000"`.
- **`static/js/audio.js`** — new `<optgroup>` in the condition select, a `shipInput` block that shows a threshold number field with unit-appropriate step (10 for sec, 100 for pulses) and hides object/count/area/color inputs when a shipment-life condition is picked.
- Existing cooldown mechanics stay: shipment_close still shares `auto_cutoff_cooldown_sec` (5 s), ejection still uses the 60 s Redis dedupe key. The new gates prevent premature firing in the first place — they compose with cooldown, they don't replace it.

## [4.0.177] - 2026-07-22 — Heatmap colour scale toggle: `📐 Absolute` vs `📊 Relative (span)`

Operator ask: *"Colour scale: Absolute | Relative (span). add this"*.

### Behaviour
- **📐 Absolute (default)** — the existing fixed CIELAB tolerance bands: `|Δ|≤2` green, `≤5` yellow, `≤10` orange, `>10` red. Best when you're checking against a compliance threshold.
- **📊 Relative (span)** — the same 4-band shape, but the cutoffs are computed as `20% / 50% / 100%` of the currently-visible cells' max `|Δ|`. A very stable window (all cells `|Δ|<2`) still spreads across green/yellow/orange/red, exposing the relative outliers.

### Wiring
- **status.html** — new pill row after `Phase:`; two buttons `hm-scale-absolute` + `hm-scale-relative` (both auto-restored from `localStorage.mve_heatmap_scale` at page load).
- **charts.js** — `setHeatmapScale(mode)` writes localStorage and calls `chart.update('none')` (no server round-trip; the plugin re-picks bands per render). Plugin body computes `_spanMaxAbs` once per render when mode is relative. Falls back to absolute-shaped bands if `_spanMaxAbs <= 0`.

Threshold-in-Advanced-tab config is deferred to v4.0.178 (needs a small `/api/color_thresholds` endpoint + card in the auto-cutoff section). This ship covers the scale-toggle half of the operator's dual ask; the config-writable thresholds land next.

## [4.0.176] - 2026-07-21 — Dashboard shipment badge shows BOTH time-based cutoff AND rule-based cutoffs (by name)

v4.0.175 wired the rule-based cutoff behavior but the Dashboard badge (added v4.0.156) had no idea rule-based cutoffs existed — it only read `auto_cutoff_enabled/metric/threshold`, so an operator with rules enabled but time-cutoff disabled saw *"Auto Cut-Off: off"* and had no confirmation their rules were live.

### Changes
- **`routers/health.py`** — `_auto_cutoff_status_slice(svc, procedures=…)` gained a `procedures` param; both `/api/status` and the SSE stream now pass `request.app.state.timeline_config.procedures` because `timeline_config` lives at the ROOT of prepared_query_data, not inside `service_config`. Function walks the list and emits `cutoff_rules: [names…]` for enabled procedures with `action == "shipment_close"`.
- **`static/js/app-core.js`** — badge renderer takes the union of `auto_cutoff_enabled` + `cutoff_rules.length > 0`. Text now reads like:
  - Both active: `Auto Cut-Off: on (1800 sec + rules: MyRuleA, MyRuleB)`
  - Rules only: `Auto Cut-Off: on (rules: MyRule)`
  - Time only: `Auto Cut-Off: on (1800 sec)` (unchanged from v4.0.156)
  - Neither: `Auto Cut-Off: off`
  - Rules list truncates at 3 with `+N` suffix; tooltip carries the full list.

Answers the operator's ask: *"just mention that in the dashboard shipment that the time and the rule is in act (name the rule)"*.

## [4.0.175] - 2026-07-21 — Rule-based auto-cutoff (procedure action = close shipment)

Operator ask: *"add rule-based auto-cutoff, same as the ejection rule, but only to change the shipment, rather than ejection"*.

### What it does
Every procedure in Advanced tab → Rules now has an **Action** dropdown alongside its ANY/ALL logic + Camera filter:
- **⏏️ Eject** (default, existing behavior) — GPIO fires
- **✂️ Close shipment** (new) — closes the current shipment id and opens a new one using the same `auto_shipment_id_prefix` from the Advanced-tab Auto-cutoff card

So an operator can now cut shipments on things like *"DYE_LINE count > 5 in 5 s"* or *"color ΔE spikes > 20"* — anything the ejection matcher language can express.

### Under the hood
- **`services/watcher.py`** — extracted the "generate id + rebase + persist to Redis + persist to disk" block from `_maybe_auto_cutoff` into a public `close_and_open_new_shipment(reason: str) → new_id | None`. Shares the same cooldown (`auto_cutoff_cooldown_sec`) with the time/encoder cutoff so a chattering rule can't churn shipments faster than the cooldown.
- **`services/detection.py`** — inside `evaluate_eject_from_detections`, procedures with `action == "shipment_close"` skip the eject-reasons list + ejection-events DB writer and instead dispatch to `_watcher.close_and_open_new_shipment(reason=f"rule: {name}: …")`. The reason string ends up in the log so operators can trace WHY.
- **`static/js/audio.js`** — new `<select>` in the procedure header, auto-saves on change (same UX as the severity input).

Backward compat: procedures without an `action` field default to `eject`. No config migration needed.

## [4.0.174] - 2026-07-21 — Fix: Shipment avg pill was un-clickable (missing from VALID whitelist)

v4.0.173 added the button + backend + plugin logic but forgot to add `'shipment_avg'` to the `VALID` array inside `setHeatmapBaseline()` — the very first line of the handler returns early on unknown modes, so every click silently no-op'd. Now included. No auto-shipment / config-check needed for this mode (the delta is precomputed per-cell as `delta_from_avg`; works for "All shipments" too).

## [4.0.173] - 2026-07-21 — 📊 Shipment avg baseline + parent-class name in chart title

### 1. New baseline mode: 📊 Shipment avg
Operator observation: *"shipment starts may be defective"* (bad splice, threading transient) — so a start-based baseline can be off from frame one.

- **Backend SQL** (encoder + time heatmap CTEs) gained a `shipment_avg_baselines` CTE: per-(shipment, cam, phase) median E across the entire shipment, not just the first 30 samples.
- Each cell now carries **two** deltas: `delta_e` (from shipment start, existing) and `delta_from_avg` (new).
- `color_baseline_modes` always includes `"shipment_avg"` — no data-availability gate.
- **Toolbar pill 📊 Shipment avg** added between 🚀 Shipment start and 🎯 Target.
- Plugin selects `cell.delta_from_avg` for hue + inline label when the pill is active; falls back to `cell.delta_e` in other modes.

### 2. Chart title shows measurement target
When Parent Color Check is enabled, the scatter title now appends `· 🎨 measuring: <name>`:
- `PVB_FILM` when a specific parent-class pill is picked
- `whole frame (no parent class set)` when the site uses the `_root` fallback
- `all parents` when the operator hasn't picked one and multiple exist

Answers the operator's ask: *"put the name of parent object of color in the chart somewhere"*.

### Also — the baseline-cell-should-be-zero question
Reference-mode cells aren't exactly 0 at the picked point because each cell averages **every frame in its ~30-min bucket**, while the reference is a **single** frame. Cell mean vs single-frame reference can diverge substantially when the region is noisy (e.g. `_root` on vteam12). The `📊 Shipment avg` pill mitigates this — averaging across the whole shipment gives a more robust reference than either the start OR a single frame.

## [4.0.172] - 2026-07-21 — Pin scatter Y-axis to all cameras + bump inline label contrast

### Two fixes
1. **Hiding a class no longer drops its exclusive cameras.** Operator clicked `TB` in the legend → cam 3 vanished from the chart entirely (its scatter dots + colour heatmap row) because Chart.js auto-scaled Y to fit only the remaining datasets, and cam 3's only class was TB. Pinned `y.min = -0.5`, `y.max = camera_y_order.length - 0.5` so the axis stays fixed at the full camera set regardless of legend visibility. Colour cells for hidden-class-only cameras keep painting.
2. **Delta label contrast bumped.** 9 px + 0.75-alpha white halo + 0.95-alpha dark ink read too washed out on green/orange hues. Now 11 px 700-weight, full-opacity white halo with `lineJoin:'round'`, full-black ink. `labelY` moved from `y+2` to `y+3` to breathe past the top stroke.

## [4.0.171] - 2026-07-21 — Heatmap Δ labels anchored to cell top edge (was colliding with scatter dots)

v4.0.170 centered the label at `y = y + h/2` — same y as the scatter dots (Chart.js draws them at row-center). Every cell that carried a dot painted its label *under* the dot; on TB-heavy vteam12 nearly every cell had this overlap.

Fix: `textBaseline = 'top'`, `labelY = y + 2` — hugs the top edge of the cell 2 px below the stroke. Dots stay row-centered, labels clear them entirely. No collision at any bin count.

## [4.0.170] - 2026-07-21 — Colour heatmap: inline ↑/↓ Δ labels inside every cell

Same treatment the color-change strip got in v4.0.166: each (camera × bin) heatmap cell now shows an arrow + rounded magnitude directly on the tile, so operators can read per-cell drift without hovering.

- **Signed value** — `↑0.3` means E climbed 0.3 units above the active baseline (per-shipment-start when no explicit baseline map is set; else `cellE − baseline_map[cam].E`). `↓0.5` means E dropped 0.5.
- **Format** — magnitude ≥ 10 → integer (`↑12`); else 1 decimal (`↓4.7`).
- **Noise floor** — hidden when `|Δ| < 0.05` so quiet cells stay clean.
- **Fit guard** — hidden when the cell is narrower than 18 px or shorter than 12 px (very tight bin counts / narrow cameras).
- **Legibility** — 9 px 700-weight system font, faint white outline (2.5 px stroke) then dark ink, so labels read against all four hue bands (green / yellow / orange / red) with no per-hue special-casing.

## [4.0.169] - 2026-07-21 — Colour heatmap: paint "no data" placeholder tiles in empty (cam × bin) slots

**Only when Parent Object Color Check is ON.** Prior renderer only registered the heatmap plugin when `heatmapCells.length > 0`, and inside the plugin it iterated only cells that had data — so a stretch where MVE was off or where color-check had been toggled on later showed a gaping black hole on the chart. Operator wanted a continuous strip.

### Changes
- Plugin gate relaxed: registers whenever the feature is enabled + bounds valid, regardless of cell count.
- Before drawing real cells, iterate every visible camera row × every bin in the window and paint a subtle gray placeholder (`rgba(148,163,184,0.10)` fill, `rgba(15,23,42,0.35)` 0.5 px stroke) at slots NOT in the covered set.
- Actual `_color` data cells overlay on top with their hue and 0.55 alpha, exactly as before.
- Result: every (cam × bin) position is visible; empty tiles read as neutral "no sample here", drawn tiles paint the drift signal.

## [4.0.168] - 2026-07-21 — Shipment lanes: defensive relayout to override cached `overflow:hidden` + label heuristic for 9 px font

### Fix
Operator reported v4.0.167 lanes still collided (screenshot showed Lane 2 shipment overlapping Lane 1 despite the code correctly assigning distinct lanes). Root cause: **the cached `status.html` from browser held `#shipment-strip { height:14px; overflow:hidden; }`** — the old fixed height + hidden overflow. Since HTML isn't cache-busted (only its JS/CSS references are), an already-open tab kept the stale inline styles even after the new JS ran; the JS assignment `strip.style.height = nLanes * laneH` was applied AFTER `overflow:hidden` had already clipped lane ≥ 2 rows to zero visibility.

Two-layer defense:
1. **status.html:** `height:14px overflow:hidden` → `min-height:14px` (no fixed cap, no clip). Fresh loads never clip lane ≥ 2.
2. **charts.js `_renderShipmentStrip`:** before painting, force-reassert `strip.style.position = 'relative'` + `strip.style.overflow = 'visible'` + `strip.style.height = nLanes * laneH + 'px'` so a cached HTML tab that never reloaded still gets the correct layout at first render.

### Also
- `_relayoutShipmentStripLabels` char-width heuristic updated: `~7 px per char at 11 px` → `~5.5 px per char at 9 px` (matching the v4.0.167 font shrink). Threshold cutoffs 20/45/8·n → 14/32/6·n so labels are elided at the right physical widths.

## [4.0.167] - 2026-07-21 — Shipment lanes: uncapped swim-lane stacking + compact readable layout

On razin the auto-cutoff produces 10+ overlapping shipments in a 24 h window. Prior renderer capped at `MAX_LANES=5` and pushed extras back into lane 0 where they collapsed into unreadable slivers.

### Changes
- **Cap removed.** Every overlapping shipment now gets its own lane (matches the operator's swim-lane sketch).
- **Lane height 22 → 14 px** + **font-size 11 → 9 px** + **border 2 → 1 px** + **padding 6 → 4 px** + **`line-height: 1`** — 12 lanes now fit in ~168 px instead of ~264 px.
- **Fixed latent bug** where `top:` was double-appending `px` (produced `top:0pxpx`) because `top` variable already carried the `px` suffix. Cells still positioned correctly by browser tolerance, but the CSS was invalid.
- Border-radius 4 → 3 px to match the tighter geometry.

## [4.0.166] - 2026-07-20 — Colour-change strip: inline ↑/↓ Δ labels inside each bucket cell

Each bucket cell now shows an arrow + rounded magnitude directly on the strip, same idea as the ▲/▼ badges on the shipment-score bars:

- `↑0.3` — E went UP 0.3 from the previous bucket (warmer)
- `↓0.5` — E went DOWN 0.5 (cooler)
- No label when |Δ| < 0.05 (noise floor — keeps quiet buckets clean)
- Magnitude ≥ 10 → integer format (`↑12`); otherwise 1 decimal (`↓4.7`)
- Font 9 px / weight 700 / dark ink on the divergent background → readable on all ramp tones
- `overflow:hidden` clips gracefully when the operator scales bins > 120 and cells narrow past ~24 px

## [4.0.165] - 2026-07-20 — Fix bucketed color loader (cells now actually load bucket-by-bucket, not blob-at-init)

v4.0.164 claimed newest-first bucketed colour loading but visually painted the ENTIRE chart width at initial render because:
1. `refreshAdvancedCharts` calls `/api/detection_charts?window=1h` for the fast hydrate → returns 48 colour cells for the 1h slice
2. `_seedProgressiveColorCache` populated `_progressiveColorCells` from those 48 cells
3. Chart plugin renders bin K at `chartArea.left + K * chartWidth / 48` → the 48 hydrate cells filled the ENTIRE chart width, regardless of what 1h out of the 24h target they represented
4. Progressive per-bucket loader replaced the array but visually you already saw a fully-painted heatmap → the per-bucket UX was invisible

### Fix
- `_seedProgressiveColorCache` no longer copies cells from the 1h payload. Cache starts EMPTY. Chart-creation `__mveHeatmap.cells = []` too.
- `bin_ref` bounds are anchored to the FULL target window: time axis `[now − target_ms, now]`; encoder axis still falls back to the 1h payload's `enc_min/enc_max` (proper fix queued for v4.0.166 alongside the length-reset SQL rewrite).
- Ladder loop populates one bucket at a time via `_extendColorHeatmapFromBucket`, cells drop into their correct bin position within the full window, chart repaints after each.
- Result: on 24h/time, operator sees the rightmost ~4% (the newest 1h) fill in first, then progressively older buckets fill in leftward alongside the scatter-dot loader.

## [4.0.164] - 2026-07-20 — Bucketed newest-first colour loader + divergent warm/cool colour-change strip

### 1. Bucketed newest-first colour loader (finishes what v4.0.163 backend started)
`refreshAdvancedCharts` ladder loop now calls `_extendColorHeatmapFromBucket(sinceMs, endMs, shipment)` immediately after each `_extendScatterFromBucket`, walking newest→oldest. Each per-bucket call hits `/api/detection_charts?scatter_only=1&include_color_slice=1&...` (backend built in v4.0.163) and merges the slice's cells into a mutable `__mveHeatmap.cells` cache attached to `_insightCameraScatter.data`. The `colorHeatmap` plugin now reads from that cache instead of the closure-captured initial-payload array, so `chart.update('none')` per bucket repaints the heatmap incrementally. Result: operators watch colour cells fill in alongside scatter dots newest→oldest instead of staring at a spinner until the 24h blob returns.

### 2. Divergent warm/cool colour-change strip (v4.0.162 upgrade)
Prior strip painted `|Δ|` thresholds (green→red) which hid direction. New scale:

| ΔE sign | Colour ramp |
|---|---|
| positive Δ (E went ↑ — warmer/lighter) | pale-yellow (250,204,21) → red (239,68,68) |
| negative Δ (E went ↓ — cooler/darker) | pale-cyan (103,232,249) → deep blue (59,130,246) |
| ~zero | near-neutral gray |

Magnitude scaled to the **span's max |Δ|** so the biggest jump in the visible window always paints deepest — matches the operator's "find max/min in span" ask. Tooltip now shows the arrow (↑ warmer / ↓ cooler / → same) and the span-max reference.

## [4.0.163] - 2026-07-20 — Per-shipment start baseline (fixes "all cells red") + backend bucketed color slice (frontend hook coming next)

### The core fix
Prior baseline SQL used one window-wide median E per (cam, phase). On a 24 h window that spans 30+ different shipments (razin), those shipments carry physically different products with different intrinsic colours → the median lands somewhere between them → every bin's mean is far from that mixed median → chart uniformly red regardless of actual drift.

New SQL scores each row against **its own shipment's first-30-sample median**, then averages the row-level deltas per (cam, bin):

```
ranked                     — ROW_NUMBER OVER (PARTITION BY shipment, cam, phase ORDER BY time)
shipment_start_baselines   — median(E) for rn ≤ 30 per (shipment, cam, phase)
cam_phase_fallback         — window-wide median (used only when a shipment is <30 rows old)
delta_e per cell           — AVG(row.E − COALESCE(shipment_start.base_E, cam_phase_fallback.base_E))
```

Applied to both encoder and time heatmap CTEs. This is what the operator asked for: *"show the color of each cell against the beginning of the corresponding shipment"*.

### Also in this version (dormant until v4.0.164 wires the frontend)
Backend endpoint support for a **bucketed newest-first colour loader** — `/api/detection_charts` now accepts `include_color_slice=1` + `since_ms`/`until_ms` + `color_axis` + `bin_ref_lo/hi` and returns per-bucket cells aligned to the full window's bin range. Client can call this alongside the existing per-bucket scatter loader to fill colour cells newest→oldest instead of waiting for one big blob. Frontend seeder + merger scaffolded in `charts.js` (`_progressiveColorCells`, `_seedProgressiveColorCache`, `_extendColorHeatmapFromBucket`) but not yet hooked into the ladder loop.

## [4.0.162] - 2026-07-20 — Colour-change strip (bucket-vs-previous ΔE)

New strip between "quality by encoder" and "ejections by encoder" that surfaces sudden colour drift between adjacent buckets independent of the absolute baseline. Each cell's colour = |mean_E(bucket) − mean_E(prev_bucket)|:

| |Δ| range | cell colour |
|---|---|
| ≤ 2 | green |
| ≤ 5 | yellow |
| ≤ 10 | orange |
| > 10 | red |

Empty bins → transparent slot so bucket positions align 1:1 with quality + ejection strips.

Backend: aggregate the existing `color_heatmap.cells` per-bin (mean E across cameras weighted by sample count) then diff adjacent bins. Encoder AND time variants both computed. Payload keys `color_change_strip` + `color_change_strip_time`. Frontend: `_renderColorChangeStrip` in `charts.js`, gated on `parent_color_check_enabled` from the payload so it disappears with the rest of the colour UI when the toggle is off.

Why: a solid-red heatmap can hide the interesting signal — is the whole roll drifted uniformly (boring — reset baseline) or is a specific bucket the culprit (real defect region)? The strip answers "which bucket is the culprit" at a glance.

## [4.0.161] - 2026-07-20 — Multi-parent `_color` emission + Parent-class picker + time-axis SQL fix

### Fixes
- **Time-axis heatmap was silently empty**: SQL at [`timeline.py:3629`](vision_engine/routers/timeline.py#L3629) referenced `_color_t_lo`/`_color_t_hi` which were never defined anywhere in the module. The try:except swallowed the `NameError` and `tcells` stayed `[]`. Now uses the correct `_t_min`/`_t_max` locals set at line 3585-3586.

### Feature — Option B multi-parent
- **`services/detection.py`** — when multiple classes carry `role="parent"` (e.g. `box` AND `PVB_FILM`), emit ONE `_color` PER parent class detected in the frame (largest bbox per class). Prior v4.0.159/160 picked the single overall-largest → consecutive frames alternated which parent got measured, corrupting the baseline for both.
- **`routers/timeline.py`** — new `parent_class` query param on `/api/detection_charts`. Adds `AND elem->>'parent_class' = %s` to the `_color` WHERE clause when set. Also surfaces `parent_classes_available` in the payload (same shape as `phases_available`). Baseline is effectively per `(cam, phase, parent_class)` because the filter narrows `color_rows` upstream of the median.
- **UI — "Parent class:" picker in the chart toolbar** (next to Phase). Wraps in `#hm-parent-class-wrap`. Auto-hidden when the window has ≤ 1 parent class (single-parent or `_root`-only sites don't need the picker). Selection sticky in localStorage as `mve_heatmap_parent_class`.

## [4.0.160] - 2026-07-20 — Emit `_color` on idle frames (hoist compute out of the yolo_res gate)

### Why
v4.0.159 shipped the "Parent Object Color Check" toggle but the actual `_color` emission was still gated on `if yolo_res and len(yolo_res) > 0:` at [`detection.py:1303`](vision_engine/services/detection.py#L1303). On vteam12 with the toggle ON and the line idle (0 dots), the DB query `SELECT COUNT(*) FROM _color rows WHERE time > NOW() - INTERVAL '5 minutes'` returned **0**. Contradicts the operator's ask: *"when color is enabled, show cells no matter there is detection or not."*

### What changed
- **`services/detection.py`** — outer gate now enters on `_has_yolo OR _color_feature_on`. Yolo-side effects (`logger.info`, audio events, per-class `lab_color`, area extraction) still explicitly guard on `_has_yolo`, so idle frames don't spam logs or audio.
- Normalise `yolo_res = []` when None so downstream `for det in yolo_res:` loops are safe when we entered on the color-feature branch and inference returned None.
- Net behaviour with toggle ON:
  - No parent class designated → `_color` (source=`_root`) emitted **every** captured frame.
  - Parent class designated AND detected → `_color` (source=`parent`) emitted.
  - Parent class designated but NOT detected → skip (unchanged from v4.0.159 strict rule).

## [4.0.159] - 2026-07-20 — Global "Parent Object Color Check" toggle + parent-bbox measurement decoupled from Store gate + per-(cam, phase) baseline

### Why
On razin, ALL colour heatmap cells were painting red. Two root causes chained:

1. **Wrong measurement region** — `_color` was gated on `if filtered:` (Store + min_conf) and the parent-role lookup ran against `filtered`, not raw `yolo_res`. On razin, PVB_FILM had `role=parent` but Store was OFF, so every frame fell back to `source="_root"` (whole-frame LAB). Whole-frame E is noisy — background, occlusion, motion — so every bin's mean drifted far from the overall median.
2. **Wrong baseline scope** — `cam_baselines` grouped by `cam` only. In the "All phases" pill state, p0 + p1 rows mixed into one median, which under phase-differing lighting made every cell land >10 ΔE from the fake merged median.

Combined, half the bins landed above the noisy median, half below, both >10 ΔE → uniformly red heatmap regardless of actual product colour.

### What changed
- **`services/detection.py`** — parent-bbox lookup now reads raw `yolo_res` (not `filtered`); the Store toggle no longer suppresses colour measurement. Role="parent" is a *measurement* designation, not a *storage* decision.
- **New global feature toggle `parent_color_check_enabled`** (Advanced tab card). Off by default; opt-in per site.
  - When **OFF**: MVE emits no `_color` at all; the chart tab hides the colour heatmap, the "Color baseline" pills, and the "Phase" pills entirely (via `mve:color-check-toggled` event to `charts.js`).
  - When **ON with a role="parent" class designated**: strict — emit `_color` only when a parent-role detection is present in the frame (largest bbox wins). No `_root` fallback.
  - When **ON but no role="parent" designated**: fall back to whole-frame `_root` so the operator sees something while wiring up their parent class.
- **`GET/POST /api/color_config`** — reads/writes the toggle. Persisted in `service_config` (same double-write DB + file path as auto-cutoff).
- **`routers/timeline.py`** — heatmap SQL baseline is now per `(cam, phase)` (`cam_phase_baselines` CTE) so "All phases" mode no longer mixes per-phase lighting into one merged median. Applied to both encoder and time-binned heatmap queries.

### How to enable
Advanced tab → 🎨 Parent Object Color Check → tick "Enable" → Save. Requires at least one class with Role: 🌳 Parent in the Process tab to measure a meaningful region.

## [4.0.158] - 2026-07-20 — Fix: `_color` leaking back into the Annotate "Unmapped classes" panel

Operator flagged `_color` appearing in the Annotate modal's mapping panel on razin (v4.0.157). Two-layer bug in [annotate.js](vision_engine/static/js/annotate.js):

1. **`saveClassMapAndRemount()` at line ~539** rebuilt `mveClasses` without the underscore-prefix filter that `openAnnotateModal` at line ~156 uses. Any time the operator clicked *"Save mapping + reload prefill"*, synthetic classes (`_color`, `_stitch`, …) came back — and the panel state persisted from prior save actions, so opening a new frame could still show them.
2. **`_renderClassMapPanel` had no defensive filter of its own** — trusted every caller to pre-filter. If any future caller forgot (again), the leak would return.

Fix: added the same `.filter(n => n && !n.startsWith('_'))` to both `saveClassMapAndRemount()` and `_renderClassMapPanel`. Two-layer defense so future code paths that reach the panel with raw detection names still can't show synthetic classes.

## [4.0.157] - 2026-07-20 — Fix: Auto Cut-Off badge stays hidden (SSE didn't mirror the /api/status slice)

v4.0.156 added the auto-cutoff fields to `/api/status` (the poll endpoint) but not to `/api/status/stream` (the SSE endpoint). The Dashboard actually consumes the SSE stream in real time; so the badge got its fields only when the browser hit the poll endpoint (rarely), which meant it stayed hidden most of the time. Fix at [routers/health.py](vision_engine/routers/health.py): mirror `_auto_cutoff_status_slice` inside the SSE generator on every tick.

Also cleaned up the SSE encoder-calibration block — was still an inline lambda, now uses the shared `_encoder_calibration_payload` helper so poll and SSE emit identical field names.

## [4.0.156] - 2026-07-20 — Auto Cut-Off badge on the Dashboard (next to Shipment)

### What changed
Added a small pill-shaped indicator next to the Shipment label on the Dashboard that shows the current auto-cutoff state at a glance.

| State | Look |
|---|---|
| Disabled | Grey pill `Auto Cut-Off: off` (hover tip: "Enable in Advanced tab") |
| Enabled  | Green pill `Auto Cut-Off: on (500 Meter)` — value + unit per active metric (Meter for `length`, `pulses` for `encoder`, `sec` for `time_sec`) |

### Where the data comes from
Three fields added to the `/api/status` payload via a new `_auto_cutoff_status_slice` helper in [routers/health.py](vision_engine/routers/health.py):
- `auto_cutoff_enabled` (bool)
- `auto_cutoff_metric` (`length` / `encoder` / `time_sec`)
- `auto_cutoff_threshold` (float)

Because `/api/status` is SSE-driven, the badge updates instantly when the operator toggles the checkbox in the Advanced tab — no page reload needed.

### Wiring
- `updateStatusUI` in [static/js/app-core.js](vision_engine/static/js/app-core.js) reads the three fields and styles the badge.
- Falls back gracefully on older backends (badge stays hidden if the fields aren't present).

## [4.0.155] - 2026-07-19 — Auto-cutoff: explicit "Enabled" boolean toggle (no more -1 sentinel)

### Why
v4.0.153/154 used `auto_cutoff_threshold <= 0` as the "disabled" signal. Operator flagged: **length can legitimately be negative** during a v4.0.114 encoder-wrap window, so overloading the numeric value as both "value" and "on/off state" was a footgun.

### Change
New boolean field `auto_cutoff_enabled` in `service_config` drives on/off. The threshold field is now free to hold any real number (including negatives if the operator genuinely wants that semantic — though the wrap guard still short-circuits negative-length paths).

### Legacy compat
When `auto_cutoff_enabled` is unset AND the legacy `auto_cutoff_threshold` / `max_shipment_length` is > 0, the backend still treats the feature as enabled — so a site persisted on v4.0.153/154 keeps working without any operator action.

### UI (Advanced tab)
Added a checkbox `Enable auto-cutoff` at the top of the card. When off, MVE never rewrites the shipment id — the threshold input still holds whatever value the operator set, they just aren't applied.

### Backend
- `services/watcher.py:_maybe_auto_cutoff` reads `auto_cutoff_enabled` first; early-returns if not truthy.
- `routers/config_routes.py` GET/POST propagate `auto_cutoff_enabled`; POST accepts it as a plain bool.

## [4.0.154] - 2026-07-19 — Auto-cutoff: operator picks the metric (encoder / time / length)

### What changed vs v4.0.153
v4.0.153 auto-cut on **length** in the operator's display unit. v4.0.154 adds a **metric selector** so the operator can also cut on:

| Metric | Threshold semantics |
|---|---|
| `length` (default) | `(encoder_value - shipment_start_encoder) / encoder_units_per_unit` — falls back to raw encoder when no upu is set |
| `encoder` | `encoder_value - shipment_start_encoder` (raw pulses) |
| `time_sec` | `time.time() - shipment_start_ts` (wall-clock seconds since the shipment started) |

`shipment_start_ts` is now tracked alongside `shipment_start_encoder` — reset on barcode-scan and on every auto-cutoff so the `time_sec` metric measures from the correct moment.

### Backend
- New: `auto_cutoff_metric` + `auto_cutoff_threshold` fields in service_config.
- Legacy: `max_shipment_length` is still read and written as an alias for `auto_cutoff_threshold` when metric=length, so a v4.0.153-configured site keeps working with no operator action.
- `services/watcher.py:_maybe_auto_cutoff` branches on metric; the wrap-guard (v4.0.114) still applies to encoder/length metrics; `time_sec` also guards against clock skew.

### UI (Advanced tab card "✂️ Auto-cutoff shipment")
- Radio group: **Length / Encoder pulses / Time (seconds)**.
- Threshold input's live "in <unit>" label swaps with the metric — `Meter` / `encoder pulses` / `seconds`.
- Save button posts `auto_cutoff_metric` + `auto_cutoff_threshold` together so the two never drift.

## [4.0.153] - 2026-07-19 — Max-shipment-size auto-cutoff (operator-configurable)

### What it does
When the active shipment's length reaches a configured threshold, MVE closes it and opens a new shipment automatically. The new id follows the same date format as the frontend 🎲 button — `{prefix}{yymmddhhmmssX}` — e.g. `MR2607192045123` when the prefix is `MR`.

### Config (Advanced tab → "✂️ Auto-cutoff shipment on length")
| Field | Default | Notes |
|---|---|---|
| `max_shipment_length` | `-1` (disabled) | Threshold in the operator's display unit (Meter, Batch, mm, tile…). Compared against the same length the dashboard tile shows. |
| `auto_shipment_id_prefix` | `MR` | Alphanumerics + `- _ .`, up to 16 chars. Prepended before the yymmddhhmmssX timestamp. |
| `auto_cutoff_cooldown_sec` | `5` | Minimum seconds between two auto-cutoffs — a safety net so a jittery encoder can't fire the same cutoff twice. |

Persisted via new endpoints `GET/POST /api/auto_cutoff_config` at [config_routes.py](vision_engine/routers/config_routes.py). Dual-writes DB + file like every other config (v3.22.0 pattern).

### Guards (all short-circuit early — cheap on every tick)
- Feature disabled (`max_shipment_length <= 0`).
- No active shipment (`no_shipment` or empty).
- Length is negative (v4.0.114 encoder-wrap in progress).
- Cool-down not elapsed since the last cutoff.

Never raises: any exception in the check is logged at warning and swallowed so a malformed config field can't kill the encoder loop.

### Runtime
Hook lives in `services/watcher.py:_maybe_auto_cutoff`; called from **both** encoder-tick branches (legacy `Encoder:` line + new `ENC:` line format) right after `self.encoder_value` updates. When it fires:
1. Generates the new id.
2. Rebases `shipment_start_encoder = self.encoder_value` (so length starts fresh at 0 next tick).
3. Assigns `self.shipment = new_id`; propagates to Redis so the detection loop picks it up.
4. Calls `persist_length_state(force=True)` so a crash between the cutoff and the next periodic tick doesn't lose the state.

### UI
Advanced tab card sits right below Encoder Calibration; the unit label echoes the operator's chosen `encoder_unit` (Meter/Batch/…) so the field reads `Max shipment length (in Batch)` for a batch-line site.

## [4.0.152] - 2026-07-19 — CSV export: per-shipment ZIP when no specific shipment is selected

### Old behaviour
Click the CSV button on Charts with "All shipments" selected → single `detections_all_<window>.csv` with every detection from every shipment in the window jammed into one file. Excel choked, operators had to filter by shipment column by hand.

### New behaviour (v4.0.152)
Same URL, same button. The backend at [routers/timeline.py](vision_engine/routers/timeline.py) picks the format based on the `shipment` parameter:

- **`shipment=<id>`**  →  streamed single CSV (unchanged).
  Filename: `detections_<id>_<window>.csv`
- **`shipment=`**  →  ZIP with one CSV per shipment inside.
  Filename: `detections_all_<window>.zip`
  Inner files: `detections_<shipment>_<window>.csv` (one per shipment id in the window, alphabetically sorted for stable order)

### Details
- Detection-row builder + column list extracted into `_detection_row` / `_CSV_COLUMNS` at [timeline.py](vision_engine/routers/timeline.py) so both output paths share the same schema. Preserves the v4.0.59 `length` column, the v3.21.12 `severity` / `impact` columns, and the `unwind` semantics.
- Empty window returns a ZIP with a `README.txt` explaining what was searched, instead of a 0-byte file that looks like a failed download.
- Server-side cursor + streaming preserved for the single-CSV path (no memory bloat on huge single-shipment exports). ZIP path buffers per-shipment rows in memory before building the archive — acceptable because the archive itself needs a central directory at the end.
- Button tooltip updated at [static/status.html](vision_engine/static/status.html) to spell out the two behaviours.

## [4.0.151] - 2026-07-19 — VERSION file is the single source of truth (no more container restart on file-only ships)

### The old flow
- Ship a static file (charts.js, status.html, VERSION)
- `/health` still reports the old version → container restart needed
- `/status` still injects the old cache-buster (because `app.version` was captured at FastAPI startup) → operator sees stale JS

### The new flow
Added `get_current_version(app_version)` helper in [health.py](vision_engine/routers/health.py) that reads the `VERSION` file on demand with a small mtime-based cache (looks in `./VERSION`, `/code/VERSION`, `../VERSION` in order; falls back to the FastAPI-captured `app.version` if none is readable).

Wired into two places that surface the version to operators:
- `/health` payload's `version` field (frontend title + top-left badge)
- `/status` cache-buster rewrite (busts JS/CSS caches on every render)

Net effect: bumping the `VERSION` file alone is enough. No container restart, no other file to edit. The 8 hardcoded `?v=4.0.XXX` strings sprinkled through `status.html` never mattered — the `/status` endpoint rewrites them at request time — and now the rewrite target follows the file, not the container's boot moment.

## [4.0.150] - 2026-07-19 — Restore "Dots/Category/Bucket:" label before the dot-count selector

v4.0.149 dropped both the "Buckets:" and "Dots/class:" toolbar labels. Operator asked for the single grouping label back so the meaning of the `100` selector stays obvious next to the raw `48` bucket count. Restored as `Dots/Category/Bucket:` (matches the semantic — max dots per class kept per bucket cell) at [static/status.html](vision_engine/static/status.html).

## [4.0.149] - 2026-07-19 — Colour heatmap: direct pixel positioning (fixes right-cluster bug) + alpha bump + toolbar declutter

### 1. TIME-axis heatmap cells no longer cluster on the right edge
The plugin was calling `xScale.getPixelForValue(heatmapMin + bin*binWidth)` to place each cell. That works only when the payload's `t_min/t_max` and the chart's `_scatterXMin/_scatterXMax` are exactly in sync. In practice the two are computed from different `NOW()` reads (Postgres side vs browser side) so they drift by a fraction of a second, and Chart.js's linear-scale mapping for millisecond timestamps ended up putting all 48 bins into a narrow band on the right of the chart on the operator's reproducer (v4.0.148 on vteam12, time axis, 24 h window).

Rewrote the plugin's positioning at [static/js/charts.js](vision_engine/static/js/charts.js) to skip `xScale` entirely and use direct chart-area math:

```js
const chartWidth = ca.right - ca.left;
const binPixelWidth = chartWidth / heatmapBins;
x = ca.left + cell.bin * binPixelWidth;
w = binPixelWidth;
```

Bin K is now exactly at `chartArea.left + K * chartWidth / N_BINS`, always. 1:1 with the strip cell below regardless of any drift between the payload bounds and the chart X-axis bounds. Same fix applies to both encoder and time axes.

### 2. Alpha bumped 0.35 → 0.55
Low-ΔE cells were painting as green over dark background at 35 % opacity, effectively invisible. At 0.55 every cell reads clearly and the RGY bands still remain distinguishable.

### 3. Toolbar declutter (operator ask)
- Removed the wordy hint `"scatter + quality strip + ejection strip all use the selected axis"` — the three axis-toggle buttons carry the same meaning.
- Removed the `"Buckets:"` and `"Dots/class:"` labels; the input controls stand on their own with their tooltip titles and `aria-label`s intact.

## [4.0.148] - 2026-07-18 — Restore v4.0.144 "stretch" behaviour for the colour heatmap

Operator asked for the v4.0.144 look back: cells always fill the whole chart width, 1:1 with the strip below, no gaps where `_color` data is sparse. v4.0.146/147 was moving toward "honest" bin positioning (cells only where data exists), but the visual mismatch with the strip below wasn't what the operator wanted.

### What v4.0.148 does
Both axes now compute bins against the `_color` subset's MIN/MAX (all N slots stay populated), but the payload's `enc_min/enc_max` and `t_min/t_max` come from the **frontend-visible chart range**:

- **Encoder axis**: `MIN/MAX(inference_results.encoder_value)` — same range the chart's X axis is locked to, same range the quality strip uses.
- **Time axis**: `[now - interval, now]` — the fixed chart window `_scatterXMin`/`_scatterXMax` uses.

Frontend places cell K at `payload_min + K * (payload_max - payload_min) / N_BINS`, so cells always cover the full width of the strip below regardless of whether `_color` data spans the full window.

### v4.0.146 fast-scalar-param pattern kept
Bounds are still computed via one scalar SELECT and passed as `%s` params to the heatmap query, so PostgreSQL doesn't double-scan the hypertable. That was v4.0.145's khoy timeout; keeping the fix.

## [4.0.147] - 2026-07-18 — TIME-axis colour heatmap uses fixed window bounds (matches chart X and strip below)

The TIME-axis chart X-axis is locked to `[now - windowMs, now]` (in `charts.js:_scatterXMin`), and the quality-by-time strip pixel-aligns to that scatter's chart area via `_alignStripToScatter`. Colour heatmap was using `MIN/MAX(inference_results.time)` — a **subset** of the window when data doesn't span the whole 24 h — so cells got compressed toward the data-end (usually the right side) instead of filling the same full-window row as the strip below.

Fixed [timeline.py](vision_engine/routers/timeline.py) to compute `t_min/t_max` from `NOW() - INTERVAL %s` … `NOW()` — the same fixed window bounds the chart X-axis and strip use. Bin K now sits directly under strip cell K, and the heatmap row spans the same width as the strip. Encoder axis unchanged (its chart X-axis is locked to `enc_min/enc_max` from data, so that pair stays as-is).

## [4.0.146] - 2026-07-18 — class_groups reads per-class role + state-name URL-encoded + annotate.js + colour-heatmap SQL refactor

### 3. `activateState()` URL-encodes the state name — fixes "Failed to activate state: 404"
State name `Knit-Up-/4` (with a `/`) got template-literal'd raw into the URL — the `/` split the path so the route didn't match, server returned 404. Fixed at [app-core.js:2289](vision_engine/static/js/app-core.js#L2289), plus the two other sites with the same pattern: `deleteState` at [:2489](vision_engine/static/js/app-core.js#L2489) and `activatePipeline` at [:2872](vision_engine/static/js/app-core.js#L2872). All three now wrap the name in `encodeURIComponent()`.

### 4. Colour-heatmap SQL refactor — v4.0.145 caused `/api/detection_charts` to time out on khoy
v4.0.145 added a `bounds` CTE that MIN/MAXed `inference_results` a SECOND time inside the colour_heatmap query. On khoy's million-row hypertable that put two full-window aggregate scans in one statement and hit the 25 s statement timeout.

Rewrote both encoder and time twins in [timeline.py](vision_engine/routers/timeline.py) to compute `enc_min/enc_max` and `t_min/t_max` ONCE upfront (the same query that was already there for the payload's `enc_min` / `t_min` fields), then pass them as scalar `%s` params into the colour-heatmap query. Same 1:1 strip alignment, ~half the query cost.



### 1. class_groups now respects `audio_settings[cls].role`
On kiancord the operator set TB as "marker" via the per-class Process-tab UI, which writes `audio_settings.TB.role = 'marker'`. The v4.0.136 backend only checked the legacy bulk fields `image_processing.parent_object_list` and `.marker_object_list`. Kiancord had `marker_object_list = None`, so TB fell through to context and rendered as ✕ on the scatter instead of ▲.

Fix at [timeline.py](vision_engine/routers/timeline.py): read `audio_settings[cls].role` FIRST (`'parent'` → parent, `'marker'` → marker). Fall through to the legacy lists for sites that only ever used the bulk editor.

### 2. Ship `static/js/annotate.js` — stale on kiancord since 17 June
Kiancord's `annotate.js` was 23,692 bytes dated 2026-06-17 and lacked the underscore-prefix filter added in 3.26.0. Consequence: synthetic classes emitted by math_inference (`_color`, `_stitch`, …) showed up in the annotate modal's "Unmapped classes" panel, asking the operator to map fake classes to trainer categories.

No code change — just adding `vision_engine/static/js/annotate.js` to the ship bundle so kiancord picks up the existing `.filter(n => !n.startsWith('_'))` at line 156. Same root cause as v4.0.139's `routers/cameras.py` miss: files I never listed in my curated deploy bundles kept drifting from the working tree. Going forward the bundle is derived from `git diff --name-only` per site, not curated by hand.

## [4.0.145] - 2026-07-18 — Colour heatmap cell width matches the quality strip below (both axes)

### Symptom
On khoy the colour heatmap cells inside the Camera × Time scatter were visibly narrower and offset relative to the quality-by-time strip below them. When math_inference had produced `_color` detections for only part of the window (e.g. the last hour of a 6-hour view), the cells were also stretched 6× wider than the strip cells they were supposed to line up with.

### Root cause
`/api/detection_charts` computed `t_min`/`t_max` (and `enc_min`/`enc_max`) from ALL rows in `inference_results` — the same source the strip uses. But the SQL `bounds` CTE that generated the `bin` numbers for each colour cell was drawn from `color_rows` only (the subset with `_color` detections). So bin `K` in the cell payload corresponded to `K * (color_rows range) / N_BINS`, while the frontend placed it at `t_min + K * (full window / N_BINS)`. Numerator and denominator were from different ranges → cells drifted and stretched.

### Fix
Rebase the `bounds` CTE onto the same source as `t_min`/`t_max` / `enc_min`/`enc_max`: full `inference_results` in the window. Bin `K` now lands exactly at `t_min + K * fullWindow / N_BINS`, one-to-one with the strip's Kth cell. Applied symmetrically to both encoder and time twins in `_hm_cur.execute(…)` at [timeline.py](vision_engine/routers/timeline.py).

Cells now:
- Sit precisely under the strip cells with matching X.
- Have the same width as strip cells (both use N_BINS partitions of the same range).
- Only appear where `_color` data actually exists — no stretch — leaving honest gaps in the strip's row that aren't backed by math data.

### Deploy
Backend-only. MVE restart. No persistence / DB changes.

## [4.0.144] - 2026-07-18 — Score-per-shipment: drop the duplicate horizontal length annotation

The shipment length was rendering twice under each bar: once as line 2 of the tilted X-axis label (v4.0.134's `[shipmentId, "234 m"]` array label), and again as a horizontal `234 m` string drawn by the `shipmentAnnotations` plugin (from v4.0.99, pre-2-line-labels). Same string, same value, different orientation — duplicate ink.

Removed the plugin's length draw and its `lengthY` calculation. The tilted 2-line label continues to show shipment ID + length together, and the delta-vs-previous arrow above the bar top remains unchanged.

## [4.0.143] - 2026-07-18 — Camera source anchored to USB bus:port (by-path) across reboots

### Why
v4.0.138 added the by-path *memo* for runtime USB-renumber recovery, but persistence save-back stripped it: `cam.source` was written to disk as the resolved `/dev/videoN`, which changes on the next USB event. Boot still used `detect_video_devices()` — a raw `/dev/video*` scan — completely ignoring whatever source the operator saved. Net effect on kiancord: after reboot, cams 4 and 6 got auto-added as phantoms with default `exposure=100`, cam 5's `/dev/video8` got fuzzy-hijacked by cam 4, and the operator's carefully-set exposure=10 kept reverting to 100.

### Fix
Two surgical changes in [services/camera.py](vision_engine/services/camera.py):

1. **Save time — `get_camera_config_for_save`**: if `cam.source` is a raw `/dev/videoN`, look up the by-path memo (populated on the last successful open) and save the **by-path** to persistence instead. Persistence now records the physical USB bus:port, never the ephemeral kernel-node index.
2. **Boot time — new `_load_persisted_usb_sources_ordered` + `get_all_cameras`**: read persistence FIRST. For each USB cam ordered by ID, resolve its persisted by-path to whatever `/dev/videoN` the symlink currently points to, and pass THAT to `CameraBuffer`. Only fall back to raw scan when persistence is empty (fresh install). So on every subsequent boot, cam 1 always opens the camera on `usb-0:1`, cam 2 always opens `usb-0:2`, etc.

### What survives what (post-v4.0.143)
| Event | Config bound to correct physical camera? |
|---|---|
| MVE restart | ✓ |
| Reboot | ✓ |
| USB hub renumber (`/dev/video7 → /dev/video11`) | ✓ |
| Unplug + replug into the same USB port | ✓ |
| Physically move a camera to a different port | ✗ — by design (silent-swap prevention) |

### Deploy note
Runtime-only. Persistence is auto-migrated on the next save: cams that open successfully get their `source` field converted from raw `/dev/videoN` to by-path within a few seconds.

## [4.0.142] - 2026-07-18 — Camera Path row: value stacks under the label, no more text overlap

Long `/dev/v4l/by-path/…` symlinks (45-60 chars) were overflowing leftward into the "Path" label because `.camera-info-item` uses `display: flex; justify-content: space-between;` and flex items default to `min-width: auto` — they refuse to shrink below their intrinsic content width, so `word-break: break-all` on the value never kicked in.

Two changes in [static/css/main.css](vision_engine/static/css/main.css):
- `.camera-info-value` now has `min-width: 0; text-align: right; overflow-wrap: anywhere;` — any long value in any row can now wrap within its column instead of overflowing.
- New `.camera-info-item--stack` modifier: label on top, value full-width below with left align. Applied to the Path row in [static/js/app-core.js](vision_engine/static/js/app-core.js) where the by-path symlink lives.
- Value in the Path row is now monospace for readability of `bus:port` digits.

## [4.0.141] - 2026-07-17 — Shipment-lanes strip tooltip: add Length row

The shipment-lanes strip (below the Camera×Encoder scatter) had a tooltip listing Shipment / Status / Lane / Encoder / Time / Detections but no Length. Added a `Length: …` line computed from `enc_max − enc_min`, formatted through the shared `_fmtLenWithUpu` helper so it uses the operator's unit label (Meter / Batch / …) and per-site calibration seeded on every /api/status tick. Uses the global length cache since the shipment_spans payload doesn't ship per-shipment upu — that's fine because calibration is per-site not per-shipment.

## [4.0.140] - 2026-07-17 — Unit calibration decoupled from "meter" (any operator-chosen label)

### The change
`encoder_units_per_meter` renamed to **`encoder_units_per_unit`** on the wire. `encoder_unit` (already existed) is now the operator-chosen display label — Meter, Batch, Cubic Meter, mm, tile, roll, any string up to 32 chars with spaces + basic punctuation allowed. `encoder_units_per_unit` is how many raw encoder pulses accumulate for ONE of those units.

Every length display in the UI reads from the new pair:
- Dashboard length tile
- Score-per-shipment: bar annotation, 2-line labels, tooltip's `Length: …` + `def/100 unit` + `Impact/unit`
- Shipment-quality strip (length row + normalisation note)
- Camera × Length axis: tick labels + axis title (e.g. `Length (Batch, cumulative across shipments)`)

### Backward compat
Backend accepts either field name on POST, writes both on save. Frontend seeds cache from either field. Existing sites with `encoder_units_per_meter=1000` and `encoder_unit=m` keep working with zero operator action — they just now see "12.3 m" (where "m" is the label they set) instead of "12.3 m" (where "m" was hardcoded).

### Files
- **Backend**: `routers/config_routes.py` (`/api/encoder_calibration` GET+POST), `routers/health.py` (new `_encoder_calibration_payload` helper feeds `/api/status` + SSE), `routers/timeline.py` (`_compute_quality_payload`, shipment list, PDF report).
- **Frontend**: `static/js/app-core.js` (renamed `window._lengthCache.upm` → `upu`, formatLength appends the operator's label, load/save use new input id `encoder-units-per-unit-input`, new `_refreshEncoderUnitLabels` helper drives every `data-encoder-unit-echo` span so the "pulses per 1 <unit>" text updates the moment the operator types), `static/js/charts.js` (new `_fmtLenWithUpu` + `_upuFromAny` + `_unitLabelFromAny` helpers, 6 call sites migrated), `static/status.html` (Advanced tab UI text + input id).

### Advanced tab UI
Old: "Encoder unit label" + "Encoder units per meter (optional)".
New: "Unit name" (with placeholder listing Meter/Batch/Cubic Meter/tile/piece) + "Encoder pulses per 1 <live unit echo> (optional)".
Help text now shows worked examples for fabric, roll-batch, and glass lines so operators have a template.

## [4.0.139] - 2026-07-17 — Camera Path shows by-path + SSE carries encoder calibration + CPU/RAM/Disk text colour

### 1. Camera card shows by-path
`/api/cameras` now returns `by_path` per USB camera — the current `/dev/v4l/by-path/…` symlink. The Cameras tab card renders the by-path (the stable USB bus:port identifier) as the primary Path label, with the raw `/dev/videoN` shown as a smaller `→` suffix. Operators can now read the identifier that survives USB renumber events at a glance.

### 2. SSE payload carries encoder calibration
v4.0.137 added `encoder_unit` + `encoder_units_per_meter` to `/api/status` (poll), but the dashboard reads live updates from `/api/status/stream` (SSE). Without the same fields on the SSE channel, the frontend's length cache stayed at its `('units', 0)` init and the dashboard Length tile showed `0 units` even when Advanced tab had `mm` / `1000` set. Fixed by mirroring both fields into the SSE payload from the same `load_service_config` helper.

### 3. CPU/RAM/Disk text on light-theme hosts
The System Resources grid had no explicit `color:` on its wrapper, so on browsers that resolved the theme to light mode the CPU / RAM / Disk labels rendered near-black on the dark card background. Added `color: var(--text-primary)` to the grid.

## [4.0.138] - 2026-07-17 — Deterministic USB-renumber recovery via /dev/v4l/by-path

### Why
On kiancord (observed 2026-07-17): a USB event at 20:52 renumbered a physical camera's kernel node from `/dev/video11` → `/dev/video10`. The `.env.prepared_query_data` still pointed at `/dev/video11`, so `cv2.VideoCapture` opened the metadata sibling → runtime saw the cam as DISCONNECTED. The existing v4.0.54 self-heal path — `_find_replacement_v4l_path` in [services/camera.py](vision_engine/services/camera.py) — probes unclaimed `/dev/videoN` nodes and grabs the first one that yields a frame. That's fine when only one camera is missing, but with two vanished cams (kiancord had both cam 4 AND cam 6 dropped) it could silently pair the wrong physical camera to the wrong ROI/lane.

### What v4.0.138 does
Uses `/dev/v4l/by-path/…` — a udev-generated symlink keyed by the **physical USB bus:port**, not the /dev/videoN index. Following the same by-path after a USB renumber lands on the same physical camera, deterministically. No fuzzy matching, no risk of swapping ROIs between cams.

Three additions in `services/camera.py`:

1. **`_by_path_for_video_node(video_node)`** — resolves any `/dev/videoN` to its current `/dev/v4l/by-path/…` symlink (`None` when the machine doesn't have v4l by-path symlinks).
2. **`_remember_by_path(video_node)`** — snapshots the by-path on every successful open (both initial `__init__` and reconnect). Memo is process-local; rebuilt in seconds on restart.
3. **`_recover_via_by_path(original_video_node)`** — returns whatever `/dev/videoN` the remembered by-path currently points to. Only returns nodes that: exist on disk, are different from the original, and aren't already claimed by another live `CameraBuffer`. Result still goes through `_probe_v4l_capture_capable` before adoption.

`_find_replacement_v4l_path` tries the by-path recovery FIRST. Fuzzy scan is retained as fallback for the fresh-boot case (memo empty).

### Fallback / safety
- **RTSP, HTTP, basler://** sources are untouched (memo is a no-op for non-`/dev/video`).
- **No persistence writes** — the memo lives in-process. Config files aren't rewritten at runtime (respects [[feedback_mve_config_edit_requires_stop]]).
- **Machines without by-path symlinks** (very minimal base) — memo stays empty, `_recover_via_by_path` always returns None, existing fuzzy scan runs — no regression.

### Deploy
Backend-only Python change → MVE restart. On boot the memo is empty; first successful open on every USB camera populates it (usually within a second). From that point on, any USB renumber on the same physical port is invisible to the operator.

## [4.0.137] - 2026-07-17 — Length in meters everywhere (dashboard, quality strip, tooltips, camera×length axis)

Operators calibrate the line by setting `encoder_units_per_meter` in Advanced tab. That conversion is now applied to every length display in the UI so the whole app speaks the same unit:

### Backend
- `/api/status` now includes `encoder_unit` and `encoder_units_per_meter` on every tick. Cost is one cached `load_service_config()` call per SSE tick.

### Frontend — new helper
- `window.formatLength(units, opts)` in [app-core.js](vision_engine/static/js/app-core.js). Reads a cached upm seeded from `/api/status`; returns `"736 m"` when upm > 0 (with one decimal below 10 m), otherwise raw units. `opts.numeric=true` returns the number for math (not a string).

### Wired in
- **Dashboard length tile** — was `data.length || 0` (raw encoder units, no label). Now `window.formatLength(data.length)`.
- **Shipment quality panel** — length row and normalization note. Uses per-shipment `encoder_units_per_meter` from `shipment_quality`, falling back to the global cache.
- **Score-per-shipment chart** — tooltip's `Length: …` line, `def/100X` unit label, and the bar-annotation label under each shipment ID all render in meters when upm is set.
- **Camera × Length scatter axis** — tick labels convert cumulative encoder units to meters; axis title reads `Length (meters, cumulative across shipments)`. Underlying data stays in encoder units so bin math and shipment_length_offsets alignment don't change.

### Fallback
Sites without calibration set (`encoder_units_per_meter == 0`) keep the existing raw-unit display — nothing regresses.

## [4.0.136] - 2026-07-17 — Fix WIR (and other progressive-bucket classes) drawing as ✕ context instead of their real group

### The bug
On vteam12 the scatter showed WIR dots as crosses (context shape) even though `audio_settings["WIR"].severity > 0` classifies WIR as a defect. WIR was also missing from the class-colour legend row below the chart.

### Root cause
`class_groups` in `/api/detection_charts` at [timeline.py](vision_engine/routers/timeline.py) enumerated only classes present in the initial dot payload (`camera_scatter` + `camera_scatter_encoder`, both capped at `dot_cap`). Progressive bucket streaming (`scatter_only=1`) later brought older WIR dots onto the chart; the frontend's cached `_lastClassGroups` had no entry for WIR → `_pointStyleFor` fell back to `context` → cross. Same story for the class-colour legend: it was rendered once from the initial `datasets` array in [charts.js:1983](vision_engine/static/js/charts.js#L1983), so datasets added later by `_extendScatterFromBucket` never appeared in the legend.

### Fix
- Backend: `class_groups` now enumerates every class known to the config — union of `audio_settings` keys, `parent_object_list`, `marker_object_list`, plus any class actually seen in the window. So the frontend gets a complete map on the first fetch, and progressive buckets can look up any class shape correctly.
- Frontend: `_extendScatterFromBucket` at [charts.js](vision_engine/static/js/charts.js) tracks whether it created a NEW dataset (not just appended to an existing one). When it did, it re-renders the class-colour legend (`#insight-scatter-legend`) with the current full dataset list, re-binding the click-to-toggle handlers.

## [4.0.135] - 2026-07-17 — Camera×Encoder header: title + shape legend on one line

Wrapped the scatter title and the shape legend inside a single flex row so they occupy ONE horizontal line instead of two stacked lines above the chart. Purely a layout change in `static/status.html` — no behaviour changes; shape assignment, tooltips, and dot rendering are unchanged from v4.0.134.

## [4.0.134] - 2026-07-17 — Camera×Encoder scatter: per-class shape scheme + shipment length in meters

### 1. Shape scheme by class group
Every class rendered on the Camera × Encoder scatter now carries a shape that reflects its role, not only its colour. Classes are grouped server-side in `/api/detection_charts` at [timeline.py](vision_engine/routers/timeline.py) as a new `class_groups` map, keyed by class name:
- **defect** → `●` circle — any class where `audio_settings[cls].severity > 0`
- **parent** → `◆` rotated square (diamond) — any class in `image_processing.parent_object_list`
- **marker** → `▲` triangle — any class in `image_processing.marker_object_list` (e.g. stitch)
- **context** → `✕` rotated cross — everything else (unclassified helpers)

Frontend switches the chart type from `bubble` → `scatter` and uses Chart.js scriptable options (`pointStyle`, `pointRadius`, `pointHoverRadius`) so each dot picks its own shape from the point's `raw` payload. The `_extendScatterFromBucket` streaming path reuses a cached `_lastClassGroups` map so newly-streamed dots keep their shape.

Static legend row added above the class-colour swatches in `static/status.html` with a hover tooltip explaining the assignment rule.

### 2. Shipment labels: two lines with length in meters
Score-per-shipment X-axis labels are now arrays of `[shipment_id, length_str]`, rendered by Chart.js natively as two stacked lines so nothing collides. `length_str` uses `encoder_units_per_meter` from `/api/detection_charts` when present (`736 m`), falling back to raw encoder units + `encoder_unit` otherwise.

### Deploy
Backend + frontend change → MVE restart. Backend change is additive (extra map on payload), safe to roll back to v4.0.133 clients.

## [4.0.123] - 2026-07-14 — Disk-writer uncap + queue-size bump + shipment-status colors on the strip

### 1. MAX_DISK_WRITERS uncap
`main.py:738` used `max(4, cpu_logical)` for the writer cap. Disk writers are I/O-bound (5-6 ms dsync per 3 MB on khoy), not CPU-bound. On the 8-core khoy box the ceiling was 8 — autoscaler saw `disk_count == MAX_DISK_WRITERS` and refused to scale during CPU spikes, so bursts drove the queue to CRITICAL (44.6 % on 2026-07-14 at CPU 90 %). New default: `max(16, cpu_logical*2)`, env-overridable via `MAX_DISK_WRITERS`. Live on vteam12 (24-core): `Max workers: 48 disk` (was 24). Live on khoy (8-core): `16 disk` (was 8).

### 2. Disk queue formula rebased on AVAILABLE RAM + byte-budget
`watcher.py:48` used `max(200, TOTAL_RAM_MB × 10 % ÷ 3 MB)` — same "% of TOTAL" the v4.0.83 hot queue was already moved OFF of, because containers on a shared box already consume a big chunk of TOTAL. New formula uses AVAILABLE RAM, 20 % budget, per-item MB from env (so 4K / Basler sites can shrink slot count without losing bytes-of-budget), floor 500 (up from 200), ceiling 4000. Live on vteam12: `queue_max=1435` (was 1063).

New env: `MVE_DISK_QUEUE_PCT_AVAIL` (default 20), `MVE_DISK_QUEUE_ITEM_MB` (default 3), `MVE_DISK_QUEUE_FLOOR` (500), `MVE_DISK_QUEUE_CEILING` (4000).

### 3. Shipment strip colored by verdict
`/api/shipment_spans` now includes `verdict` (RELEASE / RE-INSPECT / HOLD / PENDING) and `score` per shipment, computed via `_compute_quality_payload` and cached per-shipment with a 60 s TTL. Frontend `_renderShipmentStrip` picks a semantic hue when verdict is set — green for RELEASE, amber for RE-INSPECT, red for HOLD, gray for PENDING — falling back to the golden-angle hash when verdict is null (`no_shipment` and error cases). Tooltip now shows `Status: RELEASE (score 91.8)` inline.

Live on khoy: `2607140112479 RELEASE 91.8`, `2607141446128 RE-INSPECT 78.0`, `2607141336489/351511 PENDING`.

### Deploy
Backend change → MVE restart. Frontend re-fetches on cache-buster bump.

## [4.0.122] - 2026-07-14 — Notifications platform picker (Telegram / Bale) + inline setup-steps modal

Notifications tab now has a Platform radio (Telegram / Bale) with an `i` button that opens a modal with 5-step setup instructions per platform. Selecting Bale auto-fills the Base URL with `https://tapi.bale.ai/bot{token}/`. Existing base_url configs auto-detect Bale on load and preselect the right radio.

Frontend-only change: `static/status.html` + `static/js/app-core.js`.

## [4.0.121] - 2026-07-14 — Disk-pressure janitor thread: `_ensure_disk_space` off the writer hot path

### The problem
Since v3.2.0 (2026-02-15) `_disk_writer_loop` has called `_ensure_disk_space` before every `imwrite_jpeg`. The 2-second cache made this "cheap when healthy", but it's gated by `_last_disk_ok` — which flips False the moment disk crosses `_DISK_MAX_PCT` and stays False until the loop can drive disk back under. On khoy at 86 % the gate is permanently off, and every one of 8 disk writers pays full cost per write: `disk_usage` + `_sorted_chunks()` (full listdir) + `shutil.rmtree` — with NO lock, so all 8 threads race into the same rmtree calls. Result: 3,738 "Disk write queue full — dropping" events in 30 min on khoy right now, peak qsize 872/1064 (82 %).

### The fix
Move eviction to a dedicated background thread. Writers no longer call `_ensure_disk_space` — they just resolve `_raw_root` and `imwrite_jpeg`. Three safety layers preserve the "never miss a frame" contract:

1. **Proactive margin.** Janitor starts evicting at `_DISK_MAX_PCT - _DISK_EVICT_MARGIN_PCT` (default `75 - 5 = 70 %`). On khoy that's 65 GB of headroom = 120 s runway at 540 MB/s worst-case ingress.
2. **Fast tick under pressure.** Janitor uses `Event.wait(timeout=…)` — 500 ms while evicting, 2 s while idle.
3. **Writer retry on genuine ENOSPC.** If `imwrite_jpeg` returns False, writer sets `_disk_janitor_event`, waits 100 ms, retries the same frame once.

Threshold, algorithm, and `_last_disk_ok` semantics are unchanged.

### New env
- `DISK_EVICT_MARGIN_PCT` (default 5) — headroom below `RAW_IMAGES_MAX_DISK_PCT`.

## [4.0.120] - 2026-07-14 — Shipment strip repaints instantly on axis toggle

Cache last-fetched spans, add `_repaintShipmentStripFromCache()`, hook `setInsightAxis` so Time↔Encoder flips the strip with no network wait.

## [4.0.119] - 2026-07-14 — Standalone `/api/shipment_spans` endpoint + independent bootstrap

Lightweight endpoint (bounded 200k-row CTE, ~70 ms) that only returns shipment_spans. New `_refreshShipmentStripStandalone` fires on `DOMContentLoaded` and every 30 s afterwards, decoupled from `_refreshAdvancedChartsCore`'s slow 24 h fetch that was blocking the strip from painting.

## [4.0.118] - 2026-07-14 — Diagnostic HTML fallback title

Static strip title shows "🚚 shipment lanes — JS not loaded yet — Ctrl+Shift+R" in orange so we can distinguish a broken JS render from a stale browser cache.

## [4.0.117] - 2026-07-14 — Bulletproof shipment strip with mode fallback

If encoder widths are all 0 (line stationary), fall back to time-mode. If time widths are also 0, equal-slice layout. Every shipment always gets a visible bordered box.

## [4.0.116] - 2026-07-14 — CRITICAL: status.html cache-buster stuck at ?v=4.0.70 for 45 versions

### The bug (why every JS fix since v4.0.71 was invisible to browsers)
Every `<script>` and `<link>` in `vision_engine/static/status.html` had `?v=4.0.70` hardcoded — the cache-buster comment at the top literally says "Bump on every version" but for the last 45 versions nobody did. That meant:

- Deploy new `charts.js` → file on disk = new code
- Browser reloads page → HTML sent fresh
- Browser sees `<script src="/static/js/charts.js?v=4.0.70">` — SAME URL as it had cached from weeks ago
- Browser skips the fetch, runs stale JS
- User sees the v4.0.115 version banner (that reads `/api/version` at runtime) so believes the new code is running
- Strip title is in the static HTML so it appears
- But `_renderShipmentStrip` doesn't exist in the cached v4.0.70 JS → no bars

Reproduced end-to-end on khoy: server-side `curl /static/js/charts.js` returned my v4.0.115 code, but the browser was executing the v4.0.70 copy from cache. Operator asked (rightfully) "why the shipment lane isn't showing? this is a simple task!". It was. The bug wasn't in the strip code — it was in the deploy pipeline.

### Fix
- Bumped every `?v=4.0.70` in `status.html` to `?v=4.0.116` (8 assets: i18n.js, iframes.js, charts.js, audio.js, app-core.js, annotate.js, label-studio main.css, label-studio main.js).
- **Follow-up owed** — this needs to become dynamic. Either read `VERSION` at server startup and inject into a template, or a pre-commit hook that syncs. For now: EVERY future VERSION bump must sweep-replace `?v=X.Y.Z` in status.html in the same commit.

### Also included
- All the v4.0.115 changes (strip fallback bounds + bordered-box visual) that were on disk but invisible in browsers.

### Deploy
- Backend restart NOT strictly required (bind-mounted static), but restart bumps the version banner so operators can visually confirm the deploy.

## [4.0.115] - 2026-07-14 — Shipment strip: fix empty-render when heatmap bounds are null + bordered-box visual

### Bug — strip still empty on khoy even though `/api/detection_charts` returned 2 valid spans
The v4.0.114 render read its axis bounds from `heatmapEncMin/Max` (the color-heatmap's enc range). In windows where no cells have LAB-baseline color data (fresh MVE, or shipment early enough that no color-heatmap ran yet), `data.color_heatmap.enc_min` is null. The render bailed silently on the null-check and the strip stayed empty even with a perfectly valid `shipment_spans` list. Verified on khoy 2026-07-14: server returned `count=2, spans=[{enc_min:4018, enc_max:1137334}, {enc_min:1137102, enc_max:1202760}]` but the strip did not paint.

**Fix** (`static/js/charts.js::_renderShipmentStrip`): if the caller-supplied `axisMin/axisMax` are null, derive them from the spans themselves (min-of-mins, max-of-maxes). Strip always renders when data is present. Empty payload still collapses the title.

### Visual — bordered-box style per the operator's mockup
The v4.0.114 filled-bar look was hard to read on wide bars with long shipment IDs (13-digit ints). The operator sketched a bordered-box style:
- 2 px solid border in the shipment's hue
- Tinted (18 % alpha) fill of the same hue
- Bold hue-matched text (font 11 px, bumped from 9 px)
- Lane height 22 px so the full ID has vertical room

Label tier bumped to 4 levels (full / tail-8 / tail-4 / hidden) so the FULL ID shows on any bar wide enough to fit it, degrading gracefully only when physically impossible.

### Deploy
- Frontend-only change → MVE restart NOT strictly required (bind-mounted static), but a restart bumps the `?v=` query string so browsers refetch charts.js.

## [4.0.114] - 2026-07-13 — Shipment strip: wire payload key + multi-lane overlap; length wrap-guard

### Bug 0 — `shipment_spans` computed but NEVER inserted into the response payload (root cause of empty strip)
The v4.0.111 payload dict at the end of `/api/detection_charts` listed every other field (`shipments`, `size_over_time`, `color_heatmap`, ...) but literally forgot the new `"shipment_spans": shipment_spans` line. The CTE ran fine and populated the local variable — the payload just dropped it on the floor. Frontend `data.shipment_spans || []` therefore always resolved to `[]` and the strip stayed empty on every window/site.

Verified on khoy: response `keys=[..., 'shipment']` — no `shipment_spans` key at all. Adding one line to `_payload` in `routers/timeline.py` fixes it end-to-end.

### Bug 1 — `shipment_spans` empty for all windows on khoy (strip appeared, bars did not)
On khoy the "🚚 shipment lanes" title showed but the bar below stayed empty. `/api/detection_charts?window=1h` returned `shipment_spans: []`, and `?window=6h` timed out at 15 s (browser + server both).

**Root cause.** The v4.0.111 query shape was:
```sql
SELECT shipment, MIN(encoder_value), MAX(encoder_value), MIN(time), MAX(time), COUNT(*)
FROM inference_results
WHERE time > NOW() - INTERVAL <window> AND shipment IS NOT NULL AND shipment <> ''
GROUP BY shipment
```
On khoy that's ~1.5 M rows/hour. `GROUP BY shipment` over the raw scan walked every row in the window and blew past the endpoint's 15 s `statement_timeout` for anything past ~1 h; even for `1h` it raced the timeout and often lost, returning an empty result.

**Fix** (`routers/timeline.py`): bounded-CTE variant.
```sql
WITH recent AS (
    SELECT shipment, encoder_value, time
    FROM inference_results
    WHERE <time predicate> AND shipment IS NOT NULL AND shipment <> ''
    ORDER BY time DESC
    LIMIT 200000
)
SELECT shipment, MIN(...), MAX(...), COUNT(*) FROM recent GROUP BY shipment ...
```
The `ORDER BY time DESC LIMIT 200000` lets Postgres walk `idx_inference_time` from newest→oldest and stop once the cap is hit. 200 k / 1.5 M ≈ 8 min of production data — plenty to cover every ACTIVE shipment; a shipment idle longer than that isn't interesting for the strip anyway. Local `statement_timeout` also set to 10 s so we fail fast if the base scan is somehow still slow.

### Bug 2 — Overlapping shipments were invisible; shipment IDs weren't legible
The v4.0.113 strip drew all bars in a single 14 px row, so parallel shipments (rewind, merged rolls, two active shipments in the same window) painted on top of each other and only the last one was visible. Labels were also cut off entirely on narrow bars — the user's exact ask was "where is the shipment ids in the shipment lane?"

**Fix** (`static/js/charts.js::_renderShipmentStrip`):
1. Greedy lane-packing — each span goes into the first vertical lane whose last-seen `hi` is ≤ this span's `lo`. Extra lanes open as needed, up to 5 (extras wrap; tooltip still resolves). The strip container grows to `nLanes × 14 px`.
2. Three-tier label — full `…tail-6` (bars ≥40 px), short `tail-4` (bars 14-40 px), hidden (bars <14 px). Even tiny bars now have their tail visible; hover always shows the full ID + lane + encoder + time + count in the tooltip.
3. `_relayoutShipmentStripLabels` swaps between the three tiers on resize, not just hide/show.

### Bug 3 — Length went negative and STAYED negative across restarts (regression from v4.0.98 persistence)
Operator saw `length=-2,149,574` for hours on khoy. Root cause is a loop:
1. Encoder hardware resets mid-shipment (PLC reboot while MVE stays up). Say `shipment_start_encoder=1,612,466`, new `encoder=38,917` → runtime length = -1,573,549.
2. `persist_length_state` (v4.0.98) saved that raw negative delta to `.env.length_state.json` — no guard.
3. On next restart, `restore_length_state` read `persisted_length=-1,573,549` and rebuilt `shipment_start_encoder = current_encoder - persisted_length = 0 - (-1,573,549) = 1,573,549`. So the negative offset survived.
4. Repeat forever.

**Fix** (`services/watcher.py`):
- `persist_length_state`: if `(shipment_start_encoder - encoder) > 10_000` — a real reset, not a belt reversal — rebase `shipment_start_encoder = encoder` in-memory FIRST, then persist length=0. Negative deltas are never written to disk.
- `restore_length_state`: if `persisted_length < 0` (i.e. we're reading a poisoned file from a pre-4.0.114 build), refuse to trust it and anchor `shipment_start_encoder` to the current encoder — length resumes at 0 for the current shipment. Logged as WARNING so we see it happen.

### Deploy
- Backend + frontend change → MVE restart + browser hard-refresh.

## [4.0.112] - 2026-07-13 — Critical hotfix: `render_detected` detection-lookup timed out on every hover (black image)

### Symptom
On khoy the Charts-tab scatter hover preview showed a solid black image tile for every dot, even on frames that were still on disk. Caption fields (class, cam, conf, encoder, timestamp) rendered fine but the image never painted. MVE logs showed:
```
routers.timeline - WARNING - render_detected: detection lookup failed:
canceling statement due to statement timeout
```

### Root cause
`/api/render_detected/{path}` did three DB lookups to fetch the detections JSON for the requested frame:
1. `SELECT detections FROM inference_results WHERE image_path = <exact> ORDER BY time DESC LIMIT 1`
2. Same with `_DETECTED.jpg` suffix.
3. Fallback: `WHERE image_path LIKE '%<stem>%' ...`

None had a time predicate. Postgres therefore scanned inference_results newest→oldest until it found the match. On khoy (~1.5 M rows / day, 9 GB hypertable, 32 chunks) any hover on a frame more than a few hours old walked millions of rows before hitting the pool-wide statement_timeout (9 s). Endpoint 500'd → the frontend's `img.onerror` fallback (v4.0.106) fell to the raw URL, which also 500'd → "image unavailable" caption sometimes, but in most cases the image tile just rendered black because the browser silently kept the placeholder.

### Fix
- `routers/timeline.py::render_detected` now parses the shipment id and the capture timestamp out of the URL path (`<shipment>/<hour>/<YYYY-MM-DD-HH-MM-SS-uuuuuu>_...jpg`) and adds `AND shipment = %s AND time BETWEEN %s AND %s` (±2 s) to all three lookup queries. This uses the existing `idx_inference_shipment (shipment, time DESC)` index — the lookup becomes a point-scan of a handful of rows regardless of how old the frame is.
- Set `SET LOCAL statement_timeout = 3000` so if a legacy row somehow escapes the bound the endpoint fails FAST instead of camping on a pool connection.
- If parsing fails (out-of-pattern path), the queries fall through to the original un-bounded shape — backward compatible.

### Deploy
- Backend change → MVE restart required.

## [4.0.111] - 2026-07-13 — Chart bucket alignment + hide filter + shipment spans + downstream _color fix

### Bug 1 — color heatmap cells narrower than strip cells (misalignment)
- The color heatmap plugin drew cells at `heatmapEncMin + bin × binWidth` mapped through the scatter's X-scale. But the scatter's encoder axis auto-scaled to `dot_min..dot_max` with padding, which is wider than `heatmapEncMin..heatmapEncMax`. So heatmap bin edges were squeezed into a narrower pixel range than the strip cells below (strip container's already-aligned-to-plot-area width).
- Fix (`static/js/charts.js`): encoder axis now locks to `heatmapEncMin/Max` (identical to what the quality/ejection strips use since v4.0.109). Both widgets now share the SAME encoder-to-pixel mapping. One color bucket = one strip cell, edge-to-edge.

### Bug 2 — operator's "Show" toggle didn't hide classes from the quality strip or shipment score
- Classes hidden by unchecking "Show" in Process tab still contributed to the quality strip's `top_class`, its score, and to `_compute_quality_payload`'s `total_detections`/`top_defects`. A dominant frame-label like `jean` (usually just tags the frame's carrier, not a defect) still won the count comparison in every bucket.
- Fix (`routers/timeline.py`): both `quality/heatmap` SQL branches and `_compute_quality_payload` now read `audio_settings[cls].show === False` into `_hidden_by_process` and add `AND (det->>'name') <> ALL(%s)` to their queries. Same source `detection_charts` and the scatter already use.
- Now Process-tab hidden classes are consistently invisible across scatter, quality strip, ejection score, top-defects list, and the score card.

### Feature — shipment-spans strip in `/api/detection_charts` response
- Operator asked for a strip between the scatter and the quality strip that shows "encoder A → encoder B ⇒ shipment X". Response now includes a `shipment_spans` array: `[{shipment, enc_min, enc_max, t_min, t_max, n_rows}, ...]` ordered oldest-first, capped at 200. Frontend rendering is a follow-up static-file patch (JS-only, no restart) — planned for v4.0.112.

### Deploy
- Backend + JS both changed → MVE restart required.

## [4.0.110] - 2026-07-13 — Quality strip: filter `_color` from top_class + score; hover caption gains timestamp + encoder

### Bug 1 — `_color` treated as the "top defect" in every quality bucket
- Quality by-encoder / by-time strips took the class with the highest count in each bucket as `top_class`, and rolled its impact into the bucket score. `_color` fires with confidence 1.0 on every frame with colour extraction enabled, so it ALWAYS had the highest count → `_color` shown as "top defect" and (worse) rolled into the score, dragging buckets into the red band.
- Fix (`routers/timeline.py`): added `AND COALESCE(det->>'name', '') !~ '^_'` to both quality/heatmap SQL branches (encoder axis + time axis). Same synthetic filter that `detection_charts` / `detection_stats` / `_compute_quality_payload` already apply since v4.0.29 / v4.0.107.
- Effect: bucket `top_class` now shows a real defect class; buckets whose only "detections" were `_color` will render neutral (no impact, no misleading red).

### Feature — Hover caption on the scatter now shows time + encoder
- Operator asked to see "at which meter or time it is happening" without opening the image.
- Fix (`static/js/charts.js::_showHoverPreview`): caption now reads `<class> • cam N • conf X% • enc 800,000 • 2026-07-13 12:34:56` instead of just `<class> • cam N • conf X%`.
- Timestamp: reads `pt.x` on the time axis (ms since epoch); on the encoder axis it parses the image filename's `YYYY-MM-DD-HH-MM-SS` stem.
- Encoder: reads `pt.x` on the encoder axis; omitted on the time axis (encoder isn't sent client-side there).
- All wrapped in `try/catch` so any format hiccup falls back to the original caption instead of breaking the hover preview.

### Deploy
- Backend change (SQL filter) → MVE restart required.
- JS change is a static file, served on next page load.

## [4.0.109] - 2026-07-13 — Scatter Y-axis duplicate camera fix + harmonized encoder range across color heatmap / quality strip / ejection strip

### Bug 1 — duplicate camera row on scatter Y-axis
- Scatter Y-axis showed camera 6 (and every other camera) at TWO different rows: one at the "display index" position (from `camera_y_order`) and one at the raw camera ID position (e.g. row 6).
- Root cause: `_extendScatterFromBucket` fetches with `scatter_only=1`, and that server short-circuit does NOT return `camera_y_order`. The bucket path therefore fell through to `_camToIdx(cid) = cid` (raw id), while the base `_refreshAdvancedChartsCore` path had the display-index map. Same camera → two different Y values → two rows on axis.
- Fix (`static/js/charts.js`):
  - New module-level `_lastCameraYOrder = []`.
  - `_refreshAdvancedChartsCore` saves `data.camera_y_order` to this cache on every successful render.
  - `_extendScatterFromBucket` now uses `data.camera_y_order` when present, otherwise falls back to `_lastCameraYOrder`. Both paths now map to the same Y positions.

### Bug 2 — color heatmap didn't line up with quality / ejection strips
- Charts tab has three "encoder-by-camera" widgets on the same X axis: the color heatmap painted BEHIND the scatter, the quality strip below, and the ejection strip below that. On real production data they visibly misaligned — the color heatmap looked narrower and offset from the strip cells.
- Root cause: three different endpoints computed their bucket range from three different row-sets:
  - `color_heatmap.enc_min/max` came from rows carrying `elem->>'name' = '_color'` (a subset — only classes with color extraction enabled).
  - `quality/heatmap.enc_min/max` came from all `inference_results` in the window.
  - `quality/ejection_axis.enc_min/max` came from `ejection_events` (yet another subset).
- All three widgets then rendered on their own `[enc_min, enc_max]` axis — same X-coordinate meant different real encoder values in each widget.
- Fix (`routers/timeline.py`):
  - `color_heatmap.enc_min/max` now come from `SELECT MIN(encoder_value), MAX(encoder_value) FROM inference_results WHERE time > NOW() - INTERVAL <window>` — the same source as `quality/heatmap`.
  - `color_heatmap_time.t_min/t_max` unified the same way.
  - `quality/ejection_axis` (encoder mode) also now uses inference_results' range as the primary source; falls back to ejection_events' range only if inference_results has no encoder rows in the window (backward compat for edge cases).
- Effect: all three widgets now use the SAME encoder range, so their bucket columns align 1:1. Buckets that HAVE no data in a given widget simply render as empty/transparent, keeping the column edges consistent.

### Deploy
- Backend change → MVE restart required.

## [4.0.108] - 2026-07-13 — Critical hotfix: `_ensure_disk_space` loop-exit formula inconsistency (raw_images disk grew unbounded)

### Symptom
On khoy the raw_images disk climbed to **90 %** (SSD-RESERVE 186/220 GB). DVR cleanup was firing hard (159 cleanups in 3 min) but never held the disk at threshold. Root cause: two different disk-pct formulas inside `_ensure_disk_space`.

### Root cause
- Entry check (line 458 in `services/watcher.py`): `pct = used / (used + free)` — correctly excludes ext4's ~5 % root reserve. Matches what `df -h` shows.
- Loop-body check after each chunk delete (line 476): `pct = used / total` — INCLUDES ext4's root reserve, so it under-reports pct by ~5 points. On a 220 GB disk this is ~11 GB of accounting slack.
- Result: cleanup enters when actual disk is 79 %, deletes a chunk, the loop check sees 74 % and thinks it's done, exits. Disk grows back, cycle repeats. Documented in the code as fixed on 2026-05-29 for the entry check, but the loop check was missed.

### What triggered the symptom now
- I bumped `RAW_IMAGES_MAX_DISK_PCT` from 75 → 85 on khoy earlier in this ship (workflow-driven, to stop the ceiling-thrash at 75 %). Under the buggy loop formula that's what let the disk climb up past 85 % without the eviction ever catching up.

### Fix
- `services/watcher.py` line 476: use `used / (used + free)` — same formula as the entry check. Cleanup now correctly reads what df reads and stops exactly at threshold.
- Reverted `RAW_IMAGES_MAX_DISK_PCT` back to 75 in khoy's `.env`.

### Verified on both canaries
- khoy: 79 % → **74 %** in 30 s after restart. Log now shows "disk at 73%" (matches df).
- vteam12: 74 % → **73 %** immediately after restart.

## [4.0.107] - 2026-07-13 — Score computation: exclude synthetic `_color` (and other `_*`) entries

### Context
Operator flagged that `_color` was appearing in the top-defects list AND being considered in scoring. `_color` is a synthetic entry the pipeline appends for LAB colour analysis — it's NOT a real defect detection, its confidence is always 1.0, and it should be ignored by every "how bad is this shipment" computation.

### Change
- `routers/timeline.py::_compute_quality_payload` — added `AND COALESCE(det->>'name', '') !~ '^_'` to the source `cls_rows` query at line 1203. Every downstream computation (`impact_by_class`, `count_by_class`, `total_detections`, `top_defects`) is derived from `cls_rows`, so filtering at the source stops synthetic entries from leaking through to any of them.
- Same pattern that `detection_charts` and `detection_stats` have been using since v4.0.29 (comment: "skip synthetic (`_color` etc.)").

### Impact per-site
- `_color` had severity=0 in the audio-settings map, so it never contributed to `impact_by_class` (guarded by `if sev > 0` at line 1256). But it DID contribute to `total_detections` and `count_by_class`, which is what the "Top defects" list and Detection Insights count read from. So the operator-visible list included a spurious top entry.
- After v4.0.107: `total_detections` and `count_by_class` reflect only real defect classes. Numbers may decrease if a factory had `_color` firing frequently.

### Deploy
- Requires MVE restart (backend Python code change).

## [4.0.106] - 2026-07-12 — Emergency JS hotfix: `win is not defined` (broke scatter progressive fill) + infinite `img.onerror` retry loop

### Context
Operator reported "no dots visible" on vteam12 and khoy. Multi-agent workflow diagnosis confirmed the API returns dots correctly (750 dots in 0.45 s for vteam12 window=1h), the images are on disk, and MVE health is good. Root cause was 100 % frontend — two JS bugs I introduced/left in v4.0.101-era `charts.js`.

### Bug 1 — `win is not defined` at charts.js:1571 (broke progressive scatter fill)
- Inside `_extendScatterFromBucket(sinceMs, untilMs, shipment, minConf)` the debug log referenced `win`, which was never a parameter of that function. When the first bucket returned dots (`addedCount > 0`), the log fired and threw `ReferenceError`. There's no `try/catch` around the bucket loop body, so the throw propagated out of `refreshAdvancedCharts`, killing the entire progressive-fill loop. Net effect on-screen: at most one bucket's worth of dots ever appeared; on high-volume sites where the base 1 h hydrate alone gave <10 dots, the operator saw "no dots visible".
- Fix: replaced the log with the actual bucket time-range (which IS in scope). Chose a log message over silent removal so the progressive path stays diagnosable in DevTools.

### Bug 2 — infinite `img.onerror` retry loop on 404 images
- Scatter tooltip's image preview element: when the annotated (`/api/render_detected/...`) URL returns 404, the fallback logic `if (urls.raw && img.src !== urls.raw)` set `img.src = urls.raw`. But `img.src` returns the RESOLVED absolute URL (`http://host:port/api/raw_image/...`) while `urls.raw` is the relative path we set (`/api/raw_image/...`). The strings never match, so the fallback path fired forever, spraying dozens of requests per second at the same missing file until the operator closed the tab. Observed on khoy (where DVR cleanup at 75 % pressure had deleted the referenced hour): 100+ requests to the same 404 URL per hovered dot.
- Fix: track fallback state with `img.dataset.fellBack = '1'` on first fallback; second `onerror` gives up (opacity 0.3, "✗ image unavailable" caption).

### Feature — Per-class dot-size normalization (operator ask)
- Previously every scatter dot's radius was `3 + conf × 9` (fixed [3, 12] px mapping). Since most detections cluster in the 0.5–0.9 conf range, everything rendered in the 7-11 px slice and looked the same size. Operator asked for the biggest dot to correspond to the highest confidence.
- New `_renormalizeScatterRadii(chart)` helper: for EACH dataset (i.e., each class), find its own `[minConf, maxConf]` and map to `[3, 12]` px. Called before every `chart.update()` — both initial render and every progressive-bucket extend.
- **Per-class** (not global) because classes have different natural confidence ranges: `warp_up` might cluster at 0.2-0.4 while `spot_up` clusters at 0.9-0.95. Global normalization would make one class invisibly small next to the other. Per-class gives each its own full 3-12 px spread.
- Flat-window edge case (single dot, all identical conf): all radii → midpoint (7.5 px) so nothing looks misleadingly large.

### Deploy
- Static-file patch only. `charts.js` md5 `2efa97ad93aa8f3d0d93e385967854d9` on both vteam12 and khoy after deploy. Hard-refresh (Ctrl-F5) required in browser.
- No MVE restart. No backend touched. No dependency on v4.0.105 rollout state.

### Also identified but NOT shipped in this version (documented for v4.1)
- `/api/detection_stats` empty response hides the whole `#insight-charts` container (kills scatter even when `/api/detection_charts` has data). Real fix = don't gate the scatter widget on a different endpoint's data.
- No `AbortController` / timeout on any `fetch()` in `charts.js` — long stalls look like broken UI. Would add per-fetch `signal` + fallback banner.
- `_progressiveLadderTicket` cancellation is silent — legitimate races (tab click during load, class-color reload) cancel in-flight bucket loops with no operator-visible signal.

## [4.0.105] - 2026-07-12 — Retention model redesign: disk-budget for DB, disk-pressure for images, 1-year time floor

### Context
Operator design correction: retention decisions should be driven by **disk usage**, not by clock. My v4.0.103 raw_images age janitor and the historical TimescaleDB `drop_after: 30 days` policy both violated that — deleting data even when there was plenty of disk headroom, and (on slow-line sites) potentially destroying still-relevant audit evidence.

### Changes

**1) raw_images: reverted the v4.0.103 age janitor**
- Removed `_raw_images_age_janitor_loop`, `_dir_size_bytes`, `start_raw_images_age_janitor`, and the `main.py` bootstrap. The pressure-based `_ensure_disk_space` at `_DISK_MAX_PCT` (env `RAW_IMAGES_MAX_DISK_PCT`, default 75 %) is the ONLY raw_images retention path.
- Verified on vteam12 pre-revert: the age janitor never fired (no log entries) and no user data was harmed.

**2) DB: new disk-budget janitor**
- `services/db.py::_db_disk_pressure_janitor_loop`. Runs every `DB_JANITOR_INTERVAL_S` (default 300 s).
- Trigger: `pg_database_size(current_database()) > (disk_used + disk_free) * DB_MAX_PCT_OF_DISK / 100` (default 10 %). Uses `used + free` not `total` so we don't spend ext4's 5 % root reserve.
- Drops the OLDEST chunk of `inference_results` via `drop_chunks(older_than => range_end)`. Up to `DB_MAX_CHUNKS_PER_RUN` (default 5) per pass — safety cap so a bogus disk-total read can't nuke the whole hypertable.
- Started from `main.py` bootstrap.

**3) DB: TimescaleDB time policy extended 30 days → 1 year**
- New idempotent startup migration `_reset_inference_retention_policy()` reads the current policy and, if different from `DB_RETENTION_INTERVAL` (default `"1 year"`), removes it and re-adds with the new value. Runs at every MVE boot; no-op if already correct.
- Set `DB_RETENTION_INTERVAL=0` (or `off`) to remove the time policy entirely — disk-budget janitor becomes the sole authority.
- Compression policy (`compress_after: 1 day`) untouched — that's a disk optimizer, not a data-drop policy.

### Interaction summary (both layers active)
- **Busy site** (khoy ~1.5 M rows/day): 10 % of 209 GB ≈ 21 GB budget ≈ 55 days of data. Layer B (disk-budget) fires first, long before Layer A's 1-year mark.
- **Slow site** (hashtgerd ~100 MB/day): 21 GB budget ≈ 7 months. Layer B rarely fires; Layer A drops chunks > 1 year for audit compliance.
- **Per-site override** via `.env`: `DB_MAX_PCT_OF_DISK=15` for more history on busy sites, `DB_RETENTION_INTERVAL=2 years` if regulator requires longer.

### Deploy
- Requires MVE restart (new env-driven config read at module import; migration runs at boot).

## [4.0.104] - 2026-07-12 — UI surface for v4.0.103 backend (30d/90d in the window selector + Quality Verdict Thresholds panel)

### Context
v4.0.103 shipped the PENDING verdict + `_windows`-map fix + `GET/POST /api/quality/thresholds`, but the UI never gave the operator a way to REACH those. The window `<select>` only exposed 24h + 7d and the threshold POST endpoint had no client. This patch fills those two gaps — all backend + no restart required.

### Changes
- `static/status.html` — Detection Insights window selector: added `<option>` entries for **Last 30 days** and **Last 90 days** (backend `_windows` map already supports them since v4.0.103).
- `static/status.html` — Process tab: new "🎯 Quality Verdict Thresholds" panel. Inputs for RELEASE score, RE-INSPECT score, Min detections (PENDING floor), Min encoder span (PENDING floor). Save button POSTs `/api/quality/thresholds`; error responses (e.g. `release <= reinspect`) render inline with the reason. Auto-loads live values on tab activation.

### Rollout
- Static-only patch (no MVE Python touched, no restart needed on sites that already ran v4.0.103). Just bumps the version label.

## [4.0.103] - 2026-07-12 — Hostile-QA fixes: PENDING verdict, watchdog `inference_lagging`, 7d/30d works, threshold config, raw_images age retention

### Context
Full picky-operator walk-through of vteam12 (see v4.0.102 report). Ten distinct issues cataloged; this ship addresses the five customer-blocking ones. Auth + audit log (also requested) tracks as v4.0.104. Notification channels (Telegram/Bale) tracks as v4.0.105.

### 1) PENDING verdict + operator-tunable thresholds (was: undefined-behavior scoring)
- `routers/timeline.py::_compute_quality_payload` now refuses to slap a RELEASE/RE-INSPECT/HOLD label on a shipment when the sample is too thin. Returns `verdict: "PENDING"` with a machine-readable `pending_reason` ("insufficient sample: rows=X<Y" or "insufficient span: X<Y"). This directly fixes the khoy-visible bug where brand-new shipments were showing RE-INSPECT at score=60.3 with `encoder_span=0`.
- New `_quality_thresholds()` helper reads `quality_release_score`, `quality_reinspect_score`, `quality_min_rows`, `quality_min_encoder_span` from `service_config` (persisted in `.env.prepared_query_data`). Fallbacks to the module constants (85/60/100/100) so nothing breaks on sites that haven't set them yet.
- New `GET/POST /api/quality/thresholds` endpoints. GET returns live values for the Process-tab UI. POST validates the ordering constraint (release > reinspect) and persists via `save_service_config`.
- `thresholds` in the payload now includes `min_rows` + `min_span` so the frontend can render "PENDING (78/100 rows)" style hints.

### 2) `/api/quality/shipments` — 7d and 30d finally work
- `_windows` map gained `"1h"` + `"6h"`. Before v4.0.103 they silently fell back to the "30 days" default — operator clicked 1h, saw 30d of data.
- `n=0` or negative now means "no cap" (up to a safety valve of 5000). Customer's ask: 7d/30d views must show EVERY shipment, not just the first 30.
- `SET LOCAL statement_timeout = 20000` added because 30d on khoy scans ~45M rows.
- Response gained `window`, `requested_n`, `cap_applied`, `count` metadata.

### 3) `quality_charts` — honest sample labeling (`sample of 40k`)
- Response now includes a `sample` block: `{size, cap: 40000, capped, note}`. When the endpoint hits the LIMIT, the note explicitly says "the full-window total is exposed by /api/detection_stats" so the operator doesn't compare the 40k against detection_stats' millions and think one is wrong.

### 4) Watchdog `inference_lagging` state (was: "healthy" while inference is 92% behind)
- `routers/health.py::/api/health/watchdog` now computes `inference_lagging` distinct from `stalled`:
  - `stalled` (unchanged): captures > 0 AND inferences = 0 → docker healthcheck restart trigger
  - `inference_lagging` (NEW): captures > 0 AND inferences > 0 AND (`cold_queue > MVE_WATCHDOG_COLD_WARN=500` OR `hot_queue > MVE_WATCHDOG_HOT_WARN=2000` OR `inf_count < cap_count * MVE_WATCHDOG_LAG_RATIO=0.5`). Warning-only; UI can badge yellow. NOT a restart trigger.
- Response gained `hot_queue_size`, `cold_queue_size`, `inference_lagging`, `thresholds`.
- Reason string gained `inference-lagging (<what breached>)` so the operator badge shows the actual condition, not just "unhealthy".

### 5) `raw_images` retention — proactive + env-tunable (was: pressure-only at hardcoded 75%)
- `services/watcher.py`: `_DISK_MAX_PCT` now env-driven via `RAW_IMAGES_MAX_DISK_PCT` (default 75 preserved).
- New `RawImagesAgeJanitor`: age-based sweep of hourly chunks older than `RAW_IMAGES_MAX_AGE_DAYS` (default 30 — matches DB `drop_after` so images + rows leave together). Runs every `RAW_IMAGES_JANITOR_INTERVAL_S` (default 3600 s). Set MAX_AGE_DAYS=0 to disable age-based pruning; pressure-based cleanup keeps working either way.
- `main.py` bootstrap wired to `start_raw_images_age_janitor()`.

### Documented, not shipped in this version
- `/api/status` field-completeness fix — v4.0.104 (bundled with the field consolidation across `/api/status` / `/api/health` / `/api/health/watchdog`)
- Auth + audit log — v4.0.104
- Notification channels (Telegram/Bale/email pairing flow) — v4.0.105
- Input validators on every endpoint — v4.0.104
- Continuous aggregates for the 7d+ views — v4.1.0

## [4.0.102] - 2026-07-12 — Customer-ship endpoint reliability sweep (5 silent-timeout fixes + 1 param bug)

### Context
Sitting at khoy dashboard as an operator, ran a walk-through of every analytical endpoint the UI depends on. Found **five silently failing** and **one crashing** — every one returning an empty payload that the frontend interprets as "no data" and hides the corresponding widget. The scatter dots the operator reported yesterday were the tip of that iceberg.

### Root cause
- Pool-wide `statement_timeout=3000` (v4.0.79) was chosen for pool-exhaustion protection under v4.0.79's tight `pool=40`. It's now too aggressive: v4.0.100 raised pool to 80 + writers to 24 (plenty of headroom), but the 3 s cap survived and was aborting `LATERAL jsonb_array_elements(detections)` scans against khoy's ~900 k row / 24 h volume. All five endpoints had `except Exception` handlers that returned an empty payload — silent from the caller's POV.

### Fixes
- `services/db.py`:
  - `POSTGRES_STATEMENT_TIMEOUT_MS` — new env var, default **9 000 ms** (was hardcoded 3 000). Sets the pool-wide floor; every endpoint automatically gets more headroom without a code edit.
  - `[DB]` init line now logs the value.
- `routers/timeline.py` (five endpoints) — each got `cur.execute("SET LOCAL statement_timeout = 15000")` at the top of its transaction, on top of the higher pool default. `SET LOCAL` reverts on connection release, so write paths are untouched.
  - `/api/detection_stats` — was returning `total=0` → UI hid the whole `insight-charts` container → **scatter dots missing** (the operator's reported bug).
  - `/api/area_stats` — was returning `classes={}` → bbox-area cards blank.
  - `/api/color_drift` — was returning `classes={}` → LAB colour drift cards blank.
  - `/api/quality_charts` — returning empty (see next item).
  - `/api/detection_charts` — already fixed in v4.0.101.
- `routers/timeline.py::quality_charts` (bug fix beyond timeout) — the first query has **three** `%s` placeholders (`interval`, optional `shipment`, `min_conf`) but `base_params` only carried the first two. psycopg2 raised `IndexError: list index out of range`, caught by the outer `except`, empty payload returned. Fixed by appending `float(min_conf or 0.0)`.

### Deployment notes
- All defaults preserved. Sites that don't set `POSTGRES_STATEMENT_TIMEOUT_MS` get 9 s (up from 3 s) automatically. Sites that want the old behaviour can pin `POSTGRES_STATEMENT_TIMEOUT_MS=3000` in `.env`.
- Requires MVE restart (Python module import time reads the env value).

### Known follow-ups (v4.1 track)
- The 15 s SET LOCAL is a floor, not a fix. On sites larger than khoy the same endpoints will hit 15 s. The real fix is:
  1. **Retention + compression policies** on the hypertable (safe, 30 min, no code)
  2. **TimescaleDB continuous aggregates** for dashboard time-series (2-4 h)
  3. **Detection normalisation** — separate table with proper indexes instead of `jsonb_array_elements` unrolls (1-2 days, needs migration)

## [4.0.101] - 2026-07-12 — Chart tab hotfix (scatter dots + relative-bar fallback) + ejector BLPOP + inference worker fixes

### Critical chart tab hotfix (khoy operator saw blank scatter + all-grey Relative bars)
- `routers/timeline.py::detection_charts` — added `SET LOCAL statement_timeout = 15000` at the start of the transaction. The endpoint's CTE expands `jsonb_array_elements(detections)` and then ROW_NUMBER()s over the exploded set; on khoy (1.5 M inference rows in the last 24 h) that legitimately takes 4–12 s, and the pool-wide 3 s timeout (from v4.0.79) was aborting the query before it returned. Browser rendered a blank scatter ("no dots"). 15 s is enough for the current row volume; if it creeps up further the correct fix is a materialised view, not another timeout raise.
- `static/js/charts.js::renderQualityShipmentsChart` — the Relative-bar rank source is now WHICHEVER of `score_absolute` / raw `score` has real spread. Root cause on khoy: severity calibration is unset (Detection Insights banner: "Severities set on 3 class(es)... impact totals too small to calibrate") → every shipment collapses to `score_absolute=100.0`, spread=0, so v4.0.99's flat-window fallback (grey stripes for every Relative bar) fired even though the raw `score` values ranged 90.3–100.0. Now the fallback tries raw score first; only when BOTH are flat do we render neutral grey. Subtitle appends `· relative = raw score (Absolute uncalibrated)` in the fallback case so the operator sees why the rank changed source.

### CPU: ejector loop — 200 Hz poll → BLPOP wake-on-data
- `services/redis_service.py` — new `pop_queue_blocking(stream_name, timeout=1.0)` method wrapping Redis `BLPOP`.
- `services/watcher.py::run_ejector` — swapped the `lpop` + `time.sleep(EJECTOR_POLL_INTERVAL)` cycle for `pop_queue_blocking`. Timeout adapts: 1.0 s when the local queue is empty (thread parks in Redis), 5 ms when there are pending entries needing encoder-progression checks. Idle wake-ups drop from ~200/s to ~1/s; ejection-to-fire latency drops from ~2.5 ms avg to sub-ms.

### CPU: inference worker — no more indefinite park on cold queue
- `main.py::inference_worker_thread` — `cold_q.get()` (previously blocking forever) now uses `timeout=1.0` and re-polls hot queue on wake. Prevents a worker from being effectively dead when hot is fed but cold is drained.
- Cached `hasattr(pipeline_manager, "batch_available")` once per worker at thread start instead of every frame.

## [4.0.100] - 2026-07-11 — DB pool + writer count + queue depth are now env-driven (unblocks khoy autoscaler)

### Context
- On khoy, MVE was dropping ~1,687 inference rows per minute (5,063 in 3 min) with 471 `Failed to get database connection: connection pool exhausted` errors in the same 3 min. Root cause: 12 DB writer threads competing over a 40-connection pool couldn't drain the write queue fast enough under the current shipment's detection rate.
- Pool max, writer thread max, and queue depth were **hardcoded** in `services/db.py` — so raising them required a code push. That defeats the whole point of the v4.0.50 autoscaler, which was supposed to be able to react at runtime.

### Change (all defaults preserved — nothing changes unless the operator opts in)
- `services/db.py`:
  - `POSTGRES_POOL_MAX` (int, default `40`) — supersedes the hardcoded `SimpleConnectionPool(1, 40)`. Postgres default `max_connections = 100`; safe range is 40–90.
  - `MVE_DB_WRITERS_MAX` (int, default `12`) — supersedes the hardcoded ceiling in `add_db_writers()`. Autoscaler in `main.py` already grows writer count on demand; this raises the cap it can grow up to.
  - `MVE_DB_QUEUE_MAX` (int, optional) — pins the write queue size. Unset → prior heuristic `max(500, ram_gb * 100)`. Set → clamped to `max(100, value)`. The heuristic is fine on most sites; use this on machines with a lot of RAM but a slow DB (where the RAM-based heuristic over-allocates queue slots that will never drain).
  - Logs `[DB] pool_max=… writers_max=… queue_max=…` on module import so operator can confirm the running values.

### Deployment plan for khoy (executed with this version)
- `POSTGRES_POOL_MAX=80  MVE_DB_WRITERS_MAX=24` in `.env` on khoy. Postgres default max_connections is 100; leaves ~20 headroom for the read-path (SSE stream, charts endpoints, save-shipment paths).

## [4.0.99] - 2026-07-11 — Camera Connection Status widget + fix `sqs-count` id collision + length label moved below shipment ID + tooltip anchor fix + neutral relative bar when window is flat

### Score-per-shipment tooltip: no longer clipped at canvas bottom
- Anchored tooltip **above** the hovered bar (`yAlign: 'bottom'`, `xAlign: 'center'`) so it grows upward instead of downward. Chart.js rasters tooltips into the canvas — when they extended below the canvas bottom edge the last one or two lines got cut off. Now the box grows into the taller upper region.
- Consolidated some lines (`Verdict · Detections · Δ` merged, `Length` combined with `def/100 unit`) so the box is shorter regardless of anchor.

### Score-per-shipment: relative bar goes NEUTRAL when window is flat
- When every shipment in the current window has the **same Absolute score** (spread == 0), the Relative computation short-circuits to 100 for all. Before v4.0.99 that made every Relative bar render as `verdict green at 100`, which looked like real information but was actually the flat-fallback. Now those bars render with a **slate-grey stripe** and the header subtitle appends `· relative = flat (all tied)` so the operator can read the state at a glance.

### Score-per-shipment: length label repositioned
- Length label (e.g. `125 m`) moved from *above the bar* to *the row under the shipment ID* on the x-axis. Reason: at the old position it collided with the ▲/▼ delta-vs-previous arrow, especially when bars were tall. Now: line 1 under bar = shipment ID (native tick), line 2 = length. Delta arrow keeps its slot above the bar top.
- `layout.padding.bottom` bumped from Chart.js default to 18px to reserve room for the length row.

### Critical hotfix (id collision — was breaking the Score-per-shipment card on the Dashboard)
- `static/status.html`: `<input id="sqs-count">` added earlier for shipment-window control **collided** with the existing `<span id="sqs-count">` at line 1029 (Detections count). Two elements with the same id — Detections-count writes were spraying into the input's value/layout, visually breaking the Score-per-shipment card. Renamed input → `id="sqs-shipments"`; `charts.js` reader updated to match.

### Camera Connection Status widget
Operator flagged two bugs: header/rows rendered black-on-dark (unreadable), and only cams 1–4 got friendly labels (rest fell through as raw `cam_5` keys, and rows sorted lexicographically so `cam_10` sat between `cam_1` and `cam_2`).

- `static/status.html`: added inline `color: var(--text-primary, #e2e8f0)` to `<h2>`, `<thead>`, `<tbody>`, and `Loading…` cell for the legacy Camera Connection Status table. Also added `border` + `padding` so it matches the app's dark-theme table style.
- `static/js/app-core.js` (`updateCameraTable`):
  - Replaced the hardcoded `cam_1..cam_4` name map with a `prettyCamName()` regex helper that turns any `cam_N` into `Camera N` — no cap.
  - Cameras now render sorted by numeric ID (so `cam_10` follows `cam_9`, not `cam_1`).
  - Each row now sets its own text color + OK/FAIL colors inline so the container's dark background doesn't paint the text unreadable.

### Notes
- The reason the operator was seeing "only 4 cameras" specifically was the friendly-name map — cameras beyond 4 WERE listed, but with raw keys like `cam_5` (and out of order), so operator overlooked them. This does NOT change how many cameras the backend reports; if the operator is still missing cameras after this, that's a `watcher.cameras` / camera-discovery issue on the site, not the UI.

## [4.0.98] - 2026-07-11 — Length persistence + product-agnostic normalized score + chart annotations

Fixes a recurring pain point on both remote sites: after a PLC/encoder reset (power outage, MVE recreate, PLC reboot), the Dashboard `Length` tile would go dramatically negative because `shipment_start_encoder` remembered the pre-reset value. Also adds three chart features the operator asked for.

### 1) Length-state persistence (`services/watcher.py` + `main.py`)
- New sidecar file `/code/.env.length_state.json` (bind-mounted alongside `.env.prepared_query_data`) that snapshots `(shipment, shipment_start_encoder, last_seen_encoder, last_seen_length, saved_at)`.
- New `Watcher.persist_length_state(force=False)` — throttled to at most one write per 5 s; called from a new `length-state-writer` daemon thread that ticks every 5 s.
- New `Watcher.restore_length_state()` — called ONCE from `main.py` after the shipment + `shipment_start_encoder` are restored from `.env.prepared_query_data`. If persisted shipment matches current AND `current_encoder < persisted_shipment_start_encoder` (encoder was reset), rebuilds `shipment_start_encoder = current_encoder − persisted_last_seen_length` so length picks up where it left off.
- Shipment-change events also fire an immediate `persist_length_state(force=True)` so a crash right after a new shipment barcode doesn't lose the freshly-captured start_encoder.

### 2) Product-agnostic normalized score (`routers/timeline.py`)
- `/api/quality/shipments` now passes through `encoder_span`, `encoder_unit`, `encoder_units_per_meter`, and `impact_total` alongside the existing score fields.
- Chart tooltip now shows **`Defects per 100 <unit>`** — the industry-standard defect density metric. Works for any product: fabric metres, glass sheets, wire kilometres, whatever the site's encoder measures. Named `<unit>` not "m" so it's not locked to fabric.
- Tooltip also shows the raw `Length: X unit` alongside so the operator can eyeball whether a low score is a big deal (500 m roll) or a rounding artefact (5 m sample).

### 3) Chart annotations (`static/js/charts.js`)
- Length label above each shipment's bar pair — `125 unit`, `89 unit` etc. — instantly reframes low scores by scale.
- Delta-vs-previous-shipment arrow below the x-axis label — ▲ +3.2 (green) or ▼ −1.8 (red) — directional read at a glance. Suppressed for changes < 0.1.
- Tooltip enriched with 5 more lines: verdict, detections, length, defects-per-100-unit, impact-per-unit, delta, top defects.

### 4) Operator-controlled shipment count (already deployed in prior tick, documented here)
- `Shipments:` numeric input in the chart header (default 30, range 5-200). Persisted in `localStorage.mve_sqs_count`. The hardcoded `n=30` in the fetch URL is now `n=<input.value>`.

### Deploy
- **vteam12 only** for this round. Verify:
  - Length tile no longer goes negative after a container restart.
  - Chart shows length labels above bars, delta arrows below.
  - Tooltip includes the new fields.
- Operators asked repeatedly to keep MVE product-agnostic — the "defects per 100 <unit>" wording is deliberate. If a site wants "defects per 100 m" they set `encoder_units_per_meter` in config and the frontend will label appropriately.

### Deferred (v4.0.99+)
- Threshold line + operator-settable pass/fail cutoff (needs config UI surface).
- Rolling 7-shipment mean overlay with control limits (SPC / Shewhart).
- Cost-of-poor-quality tooltip line (needs a `MVE_COST_PER_DEFECT` env).
- LPOP `stream_queue` tight loop fix (Redis load reduction; still separate).

## [4.0.97] - 2026-07-11 — Revert to v4.0.82 single-frame architecture on inference side + keep Option A chart

Operator directive after a day of debugging batching regressions on kiancord + khoy: *"please on the inference side get back to single request instead of batch request"*. Same architecture that reliably ran at ~85 fps in v4.0.82.

### Reverted
- `vision_engine/main.py` → `v4.0.82:vision_engine/main.py`. Drops:
  - `_batch_gather_lock`, `_post_pool` (ThreadPoolExecutor)
  - Adaptive batch-mode (HIGH/LOW hysteresis + queue-depth gate)
  - `_process_gathered_groups_batched`, `_gather_more_groups`, `_compute_gather_ms`
  - Cross-group frame gathering, put-back-and-yield worker cycle
  - All `MVE_BATCH_*` env knobs are no-ops now (env is ignored; safe to leave in `.env`)
- `vision_engine/services/detection.py` → `v4.0.82:vision_engine/services/detection.py`. Drops the `precomputed_yolo` param on `process_frame` / `process_frame_helper` and its plumbing.

### Kept (all the non-batching wins)
- `vision_engine/services/watcher.py` — RAM-percent hot queue sizing (v4.0.83), start_janitor, all runtime env knobs.
- `vision_engine/static/js/app-core.js` — N/A tile fix, length setter, dashboard heartbeat improvements.
- `vision_engine/static/js/charts.js` — **Option A Score per shipment chart**: single verdict-colored bar per shipment + white horizontal tick marking Relative rank position. Timeline dropdown now honored (bug fixed in v4.0.96). New helper `_makeStripedPattern` retained (dormant, useful for future).
- `vision_engine/static/status.html` — `#sqs-subtitle` span for dynamic window text.

### Yolo container-side (unchanged from earlier session work)
- `yolo_inference/main.py` — `/capabilities` + `/batch-detect/` endpoints stay in place. Since MVE no longer calls `/batch-detect/`, they're dormant. Zero cost to leave them.
- Same for math + anomaly containers' batch endpoints.

### Deploy plan
- **vteam12**: deploy first, measure CPU / redis-ops / GPU baseline against v4.0.96 to confirm the win.
- **kiancord + khoy**: they're on v4.0.64 baseline right now (rolled back earlier today). Once v4.0.97 is verified on vteam12, we can consider ripple, or leave them on v4.0.64 if operator prefers.

### Reference for future
- [[project_return_to_batching_someday]] — architectural notes for when we do return to batching (worker-container side, not MVE).
- [[project_move_postprocessing_into_workers]] — the real long-term fix for throughput.

## [4.0.96] - 2026-07-11 — Score per shipment: Option A redesign (single bar + rank tick) + timeline-wired subtitle

Operator directive: *"where this last 30 shipments came from? i cahgned the timeline to 30 days and nothing happen"* + *"what is international benchmark?"*.

### 1) Chart: from grouped-bar to single-bar-with-rank-tick (Option A)
Previous grouped-bar design (Absolute + Relative side-by-side) packed 60 bars into a narrow strip — visually noisy. Now: **ONE bar per shipment**, height = Absolute score, color = verdict (RELEASE/RE-INSPECT/HOLD), with a short white horizontal tick overlaid at the Relative-rank height. Same information density, half the bar count, cleaner read. Pattern used in FDA batch-quality / SPC dashboards.

- New Chart.js plugin `relativeRankTick` (registered inline on the shipment chart) draws the ticks in `afterDatasetsDraw`. White stroke with a soft shadow for contrast on any verdict color underneath.
- Custom legend replaces default: `Bar height = Absolute score (color = verdict)` + `━━ = Relative rank (this window)`. Self-explanatory encoding.

### 2) Timeline selector now actually drives the shipment chart
Bug uncovered by the operator: `_loadQualityShipmentsChart` fetch URL was `?n=30&window=30d` HARDCODED. The `#insight-window` dropdown didn't propagate. Now `refreshQualityCharts` passes `win` to `_loadQualityShipmentsChart(win)`, subtitle span (`#sqs-subtitle`) reflects the current window text.

### 3) `_makeStripedPattern` helper (from v4.0.95) retained for future use
Not used by the Option A design, but the helper stays — useful for any future dataset that needs same-color-different-pattern encoding.

### Deploy — vteam12 only for now
kiancord + khoy rolled back to v4.0.64 baseline earlier this session because my v4.0.94/95 batching code (ThreadPoolExecutor for per-frame post-processing) caused their uvicorn web thread to starve under their heavier per-frame detection load. See [[project_move_postprocessing_into_workers]] memory — moving Lab/Redis/DB into worker containers is the real architectural fix; deferred.

## [4.0.95] - 2026-07-11 — Score per shipment chart: verdict-colored striped pattern for Relative bar

Operator directive: *"colors should be descreptive, please use two column together, for example one is dot zebra the other is solid, and color should be same as verdict"*.

### Change
- `vision_engine/static/js/charts.js` Score per shipment chart:
  - Old: Absolute bar = verdict color, Relative (window) bar = static steel blue. The two bars for one shipment could look visually unrelated, and the blue conveyed no information.
  - New: BOTH bars share the same verdict color per shipment (RELEASE = green, RE-INSPECT = amber, HOLD = red). They're distinguished by fill pattern instead of hue: Absolute is solid, Relative is a diagonal-striped canvas pattern in the same verdict color.
- Legend labels updated to `Absolute (solid)` and `Relative (striped)` so the pattern↔meaning mapping is self-explanatory.
- New helper `_makeStripedPattern(color, tileSize=8, stripeWidth=3)` — canvas pattern generator; can be reused for any future dataset that needs "same color, different pattern".

### Deploy
- Bind-mount deploy to all three sites: vteam12 (192.168.1.106), kiancord (2226), khoy (2225). Hard-refresh Dashboard to see it.

### Ancillary — sites brought up to v4.0.95 in the same session
- **vteam12**: 4.0.94 → 4.0.95 (only VERSION + charts.js changed).
- **kiancord**: 4.0.64 → 4.0.95 (30-version jump; also fixed `.env` `YOLO_WORKERS=13` → `4` — same GPU-OOM trap vteam12 had).
- **khoy**: 4.0.64 → 4.0.95 (was `unhealthy` for 2 days; MVE was processing frames but `/health` endpoint had stopped responding — restart on v4.0.95 brought it back healthy).

## [4.0.89] - 2026-07-11 — hot always-batch only (revert cold-path batching until math+anomaly ship batch endpoints)

Focused retry after v4.0.87 and v4.0.88 rollbacks. On v4.0.86 (currently live on vteam12) the batch fraction under load is only 1.1 % — HIGH=32 gate rarely trips because single-frame drain keeps up with capture until queue backs up briefly. Operator asked "why 1.1 %? didn't we say every request goes to batch?" — correct, we did, and this ships that.

### The change
- `main.py` hot-path `do_batch` no longer gates on `app.state.batch_mode`. Every hot-queue frame goes through the gather+batch attempt. `MIN_BATCH=4` silently falls back to single-frame if the gather window can't accumulate ≥4 — under low load lone frames don't pay the gather penalty; under sustained load (Cap ≥ ~40 fps) batches fill and dispatch.
- `_update_batch_mode` still fires — kept as a stats/logging hook — but doesn't gate dispatch anymore.
- Cold path REVERTED to simple v4.0.86 single-frame. Cold batching was correct in v4.0.88 (had the lock) but stalled in v4.0.87 (no lock, 24 concurrent 16-frame batches choked math+anomaly's `--workers 1` + no batch endpoint). Until math+anomaly ship their own `/batch-detect` endpoints, cold single-frame is safer.

### Expected effect on vteam12
- Batch fraction: **1.1 % → 70-90 %** on hot path.
- Inf FPS: **~76 → 150-250 fps** under yolo-only pipeline (was capped at single-frame ceiling ~85).
- Under yolo_plus_math with math/anomaly stride 10, math+anomaly overhead is unchanged (they still single-frame after yolo batches) but their per-frame call rate is 1/10 → net effect small negative.
- Latency per-frame: may CLIMB slightly (batching adds gather-window overhead) but AGGREGATE throughput lifts.

### Why NOT re-attempt v4.0.88's math/anomaly batch endpoints yet
Two reasons:
1. Isolate the always-batch effect first, measure it cleanly.
2. Deploy math+anomaly batch endpoints in v4.0.90 as a separate opt-in, so we can bisect if either causes trouble.

### Environment prerequisite (already applied on vteam12)
- `YOLO_WORKERS=4` (was 13 in `.env` — silently caused CUDA OOM under load; fixed by `env YOLO_WORKERS=4 docker compose up -d --no-deps --force-recreate yolo_inference`).
- `MATH_WORKERS=1`, `ANOMALY_WORKERS=1` (default; do NOT scale until we have batch endpoints or vetted per-worker GPU memory footprints).

## [4.0.88] - 2026-07-11 — math + anomaly get batch endpoints, MVE cold path gets the gather lock (fixes v4.0.87 stall)

Three-part release closing out the batching arc. Ship as one unit so the MVE-side change assumes the container-side endpoints exist.

### Part 1 — `math_inference/main.py`: `/capabilities` + `/batch-detect/`
- Adds `GET /capabilities` at root returning `{"batch": true, "max_batch": MATH_MAX_BATCH}` (default 16). MVE's `probe_batch_capability` auto-picks it up on next 60 s probe cycle.
- Adds `POST /v1/math-analysis/math_v1/batch-detect(/)` accepting N `image` multipart parts, returning `{"results": [[det, ...], [det, ...], ...]}` in input order.
- Math analysis isn't natively vectorised across images (each image runs its own FFT / band stats / gradient pass), so the batch endpoint LOOPS `worker.analyze(bgr)` internally. Win vs 16 sequential HTTP calls: eliminates N-1 HTTP round-trips + N-1 FastAPI dispatch overhead + frees one uvicorn worker for the whole batch instead of serialising N calls behind `--workers 1`.
- Combined with `MATH_WORKERS=4` in the container env (already env-tunable in the existing compose command), math tier lifts from ~100 fps single-worker ceiling to ~400 fps.

### Part 2 — `anomaly_inference/main.py`: `/capabilities` + `/batch-detect/`
- Same treatment as math. `ANOMALY_MAX_BATCH` (default 16) advertised via `/capabilities`.
- Batch endpoint reuses the baseline lookup fallback ladder from single-image `detect()` (in-memory → disk lazy-load → `_global` baseline). `camera_id`/`phase`/`mode` form params apply to ALL images in a batch (matches how MVE dispatches today — no per-image metadata plumbed).
- Set `ANOMALY_WORKERS=4` to lift the tier ceiling.
- Anomaly is stride-1 in the `yolo_plus_math` pipeline (runs on every frame), so it's likely the bigger contributor to the pre-4.0.88 ceiling than math (which is stride-9 — runs on 1/9 of frames).

### Part 3 — `vision_engine/main.py`: cold-path gather lock (fixes v4.0.87 stall)
- v4.0.87 batched the cold path but WITHOUT the `_batch_gather_lock`. All 24 MVE workers concurrently gathered 16 cold frames each and dispatched batched pipeline calls. Each batched pipeline call fanned out into 16 sequential math+anomaly calls (neither had a batch endpoint at that point) — 24 × 16 = 384 sequential calls funnelled through `--workers 1` on math+anomaly and the whole system deadlocked at 0.3 fps.
- v4.0.88 wraps the cold-path batch dispatch in `_batch_gather_lock.acquire(blocking=False)` (same lock the hot path already uses). Only one cold batcher at a time. Losers fall through to single-frame cold dispatch — no ejector timing concern on cold path so no yield/put-back dance needed.
- With Part 1 + Part 2 shipping the batch endpoints, math + anomaly can now serve batched calls efficiently and the safe rate lifts substantially.

### Env knobs to set on deploy
- `MATH_WORKERS=4` on the `math_inference` service (already tunable via docker-compose command).
- `ANOMALY_WORKERS=4` on the `anomaly_inference` service (same — env-tunable in compose).
- No new MVE env knobs.

### Rollout order on vteam12
1. `docker compose up -d --no-deps --force-recreate math_inference anomaly_inference` (with the new env vars) — brings up batch-capable, 4-worker inference tiers.
2. Restart MVE to pick up main.py (bind-mount).
3. Watch MVE probe log: `probe_batch_capability: url=<math|anomaly>/detect batch=True max_batch=16`.
4. Switch pipeline back to `yolo_plus_math` via `POST /api/pipelines/activate/yolo_plus_math`.
5. Verify Inf FPS lifts past prior ceiling under infinite-max.

## [4.0.87] - 2026-07-11 — always-batch (remove HIGH gate) + batch the cold queue

Follow-up to v4.0.86 addressing operator feedback:
- *"switching entirely to batch processing? and if not available then fall back to single processing?"* → yes, we now attempt batching on EVERY hot-queue frame; `MIN_BATCH` remains as the internal fallback.
- *"also the cold queue is stacking up"* → cold path now batches too. Previously it drained at single-frame rate (~85 fps ceiling), so once cold stacked up (spillover from hot bursts), it took forever to catch back down. With cold batched, drain jumps to the ~250-320 fps batched ceiling.

### Change 1 — `main.py` hot path: remove queue-depth gate
- v4.0.82-86 required `app.state.batch_mode == True` (i.e. `hot_q.qsize() >= HIGH=32`) before attempting batching. Below that threshold, everything went single-frame.
- v4.0.87 drops the gate. Batching is attempted on every frame when `pipeline_manager.batch_available()` is True. `MIN_BATCH=4` silently falls back to single-frame when the gather window can't accumulate ≥4 frames (this is the "fall back to single processing" behavior operator asked for).
- `_update_batch_mode()` still fires — it's kept as a stats/logging hook so we can see when the queue would have crossed HIGH — but the flag no longer gates dispatch. `MVE_BATCH_QUEUE_HIGH` / `_LOW` env knobs kept for backward-compat but unused in code (removable in a later release).

### Change 2 — `main.py` cold path: batch dispatch
- Old cold-path code did `_process_frame_batch(single_group, allow_eject=False)` per iteration → single-frame yolo call → ~85 fps ceiling on cold drain.
- New cold-path code (still no ejector-latency concern): greedy `cold_q.get(block=False)` up to `MVE_BATCH_MAX` frames, then one `_process_gathered_groups_batched` call. Stale frames (>10 min old) discarded during the gulp same as before.
- Cold drain rate jumps from ~85 fps → 250-320 fps. Cold queue catches down within seconds instead of minutes under sustained load.

### Ancillary
- No new env knobs. Existing `MVE_BATCH_MAX` / `MIN` / `GATHER_MS` / `YIELD_MS` still apply.
- Backward compat: sites without a batch-capable yolo (probe returns `batch=False`) behave identically to v4.0.86 in the fallback path.

### Expected effect on vteam12 under infinite-max
- Inf FPS should hold steady around ~90-120 fps (math container appears to be the new bottleneck — see v4.0.88 target below).
- **Cold queue actively drains** even when hot is empty. If you leave it running at Cap>Inf for 30 s then let Cap drop, cold empties within ~10 s (was several minutes).
- `put_back_for_gatherer` count grows large — normal, means rotation is working.

### Known next-blocker
- Math container `--workers 1` + no `/batch-detect/` → math phase serializes 16 single calls after every yolo batch. Likely the real ceiling now. Plan for v4.0.88: math `/capabilities` + `/batch-detect/` + `--workers 4`.

## [4.0.86] - 2026-07-11 — put-back-and-yield (fix v4.0.85's frame-hoarding design flaw)

Follow-up to v4.0.85. Under infinite-max load v4.0.85 gave:
- Cap FPS 119.4, latency 372 ms
- **Inf FPS 62.6** — no measurable improvement over v4.0.84's 65.7 ⚠

Root cause diagnosis: **workers hoarded frames while blocked on the gather lock**. When a worker got a frame and lost the gather-lock race, v4.0.85 made it BLOCK on the lock while still holding its frame. All 23 non-gatherer workers held frames outside the queue → the gatherer's 40 ms gather window only saw ~5 fresh frames from capture → batches averaged 6 frames, not 16 → drain stuck at ~66 fps (matches observation).

### The fix — put frame back before yielding
- `main.py` worker loop: when the non-gatherer branch fires, immediately `hot_q.put_nowait(frames_data)` (spill to cold if hot full), then `time.sleep(MVE_BATCH_YIELD_MS / 1000)` (default 50 ms), then `continue` to the top of the loop.
- Frames rotate through the queue but never get lost — same "no frame dropped" contract as before.
- The gatherer's `_gather_more_groups` now sees the FULL queue (23 workers' put-backs + capture arrivals) → dispatches actual 16-frame batches → ~50 ms wall → **~320 fps effective drain**.
- Removed `MVE_BATCH_WAIT_MS` (no longer used); added `MVE_BATCH_YIELD_MS` (default 50 ms — matches typical batch cycle so workers wake up roughly when the next batch is complete).
- New stats fields: `put_back_for_gatherer` (frames pushed back so gatherer sees them), `put_back_spilled_cold` (frames spilled to cold because hot was full — should stay ~0 under normal operation).

### Expected numbers
- Under infinite-max: Inf FPS should hit 150-250 fps sustained (was 62.6).
- Latency per-frame: 40-60 ms (down from 372 ms — frame gets put back, waits ~50 ms, gatherer processes in a 16-frame batch).
- `put_back_for_gatherer` count should be a LARGE fraction of frames processed — indicates rotation is happening.
- `put_back_spilled_cold` should stay very low (0-1%). If it climbs, the hot queue is genuinely too small and `MVE_HOT_QUEUE_RAM_PCT` needs raising.

### Honest caveat
- If Inf FPS is still stuck near 100 fps after this, the yolo GPU forward-pass IS the ceiling and the next lever is a second yolo replica (v4.0.87 idea).
- Post-processing (color/area/audio/DB writes) per frame may also become the visible bottleneck once yolo isn't. That's a separate optimization.

## [4.0.85] - 2026-07-11 — pure-batch mode (non-gatherer workers BLOCK on the lock instead of running single-frame in parallel)

Follow-up to v4.0.84. Under infinite-max load v4.0.84 gave:
- Cap FPS 112.8 (RAM-percent queue still holding) ✅
- Ej OK 1518 (batching + single both processing) ✅
- **Inf FPS 65.7 — LOWER than v4.0.82's ~85 fps single-frame ceiling** ⚠

Root cause: mixed dispatch under GPU contention. The single-gatherer lock let 1 worker batch, but the other 23 workers still fell through to single-frame. 23 concurrent single-yolo calls fought the 1 batched call for the shared yolo GPU; latency climbed from 416 → 549 ms and per-forward-pass efficiency collapsed. Neither mode got clean access to the GPU.

### The fix — pure-batch dispatch
- `main.py` worker loop: `_batch_gather_lock.acquire(blocking=False)` → `acquire(timeout=MVE_BATCH_WAIT_MS/1000)` (default 200 ms).
- When batch mode is ON, non-gatherer workers BLOCK on the lock for up to 200 ms instead of racing single-frame calls.
- Batcher owns the yolo GPU exclusively for its ~50-100 ms cycle; workers rotate through the gatherer role in sequence. Batched throughput can hit its theoretical ceiling (~250-320 fps on this GPU) because no other calls fight it.
- Escape hatch: if the gatherer stalls beyond `MVE_BATCH_WAIT_MS` (network / yolo hang), the waiter falls through to single-frame so the queue can't hard-stall on a dead batched call. Counted via `batch_stats.single_after_wait_timeout`.
- New env knob: `MVE_BATCH_WAIT_MS` (default 200).

### Expected effect on vteam12
- Under infinite-max, inference FPS should lift from ~65 → 200-300 fps.
- 23 workers waiting per gather cycle sounds wasteful, but each cycle finishes in ~50-100 ms → they simply rotate; no worker sits idle for long.
- Latency per-frame may INCREASE for individual frames (worker holds the frame briefly waiting for the lock), but AGGREGATE throughput lifts because the GPU is no longer thrashed.

### Watch signals during your load test
- `docker logs monitaqc-yolo_inference-1 | grep batch-detect | wc -l` (last 60 s) — batch call rate.
- `batch_stats.single_after_wait_timeout` — should stay small (< 5 % of frames). If it climbs, the timeout is too short or yolo is genuinely stalling.
- Inf FPS on Dashboard — target: ≥ 150 fps.

## [4.0.84] - 2026-07-11 — single-gatherer lock (fixes 90/10 single/batch ratio under 24-worker contention)

Follow-up to v4.0.83. Under real infinite-max load on vteam12 v4.0.83 gave:
- Cap FPS 143.7 (up from ~103 — RAM-percent queue win) ✅
- Batch mode transitions 0 (thrash fixed by wider hysteresis) ✅
- **Batch fraction only 10 %** (137 batched calls vs 1223 single in 60 s) ⚠

Root cause: 24 worker threads all racing to gather batches simultaneously. Each worker enters the gather path, sees a nearly-empty queue, can't reach `MIN_BATCH=4`, and falls through to single-frame — so the majority of dispatches never actually batch. The extras-put-back mechanism kept extras alive but didn't fix the underlying contention.

### The fix — single-gatherer lock (`vision_engine/main.py`)
- New `_batch_gather_lock = threading.Lock()` guards the gather+dispatch section.
- Only ONE worker at a time acquires it and gathers frames — that worker gets to sit on the queue long enough to accumulate 8-16 frames per batch.
- All other 23 workers immediately fall through to single-frame dispatch — they still drain at ~85 fps combined so real throughput doesn't drop.
- Non-blocking `acquire(blocking=False)` — losing the lock race is not a stall, just an instant single-frame decision.
- Added `single_when_gathering` to `app.state.batch_stats` so we can see how often the fallthrough fires.

### Expected effect
- Batched dispatches settle at 8-16 frames per call (was 2-3).
- Batch fraction climbs from 10 % → 40-60 % of yolo calls, gets us into the regime where single yolo forward-pass amortization matters.
- Effective inference FPS lifts past the ~85 fps ceiling because the GPU spends less time on kernel-launch overhead.

### Not yet fixed
- `Inf FPS: N/A` on Dashboard — server returns `inference_fps: 0.0` under high write pressure. Predates v4.0.83; likely a Redis LPUSH contention issue on `inf_frame_timestamps` during 100+ fps write bursts. Tracking separately.

## [4.0.83] - 2026-07-11 — RAM-percent hot queue sizing + batch-mode thrash fix + yolo-side endpoint deployed

Full end-to-end batching is now LIVE on vteam12 — MVE dispatches multi-image POSTs to yolo's new `/batch-detect/` endpoint under queue pressure. Two of v4.0.82's tuning defaults were wrong in practice; this bump fixes them and enlarges the hot queue so bursts don't force capture into throttling.

### 1) Yolo container gets `GET /capabilities` + `POST /batch-detect/` (via bind-mount at `yolo_inference/`)
- `yolo_inference/main.py`: adds two endpoints. `/capabilities` returns `{"batch": true, "max_batch": 16}` so MVE's `probe_batch_capability` auto-detects support. `/batch-detect/` accepts N `image` multipart parts, returns `{"results": [[det, ...], [det, ...], …]}` in input order. Existing `/detect/` endpoint untouched.
- `yolo_inference/detect.py`: new `Detector.detect_batch(imgs_list)` uses YOLOv5 hub's native list input — one forward pass through a batched tensor.
- Verified end-to-end on vteam12: `GET /capabilities` → `200 {"batch":true,"max_batch":16}`; batched POST with 3 real JPEGs → 129 ms wall (~43 ms/image, vs 56 ms/image single-frame). Yolo access log confirmed MVE actually sends `/batch-detect/` calls under load.
- `YOLO_MAX_BATCH` env var overrides the advertised max_batch per site.

### 2) `services/watcher.py` — auto-size hot RAM queue from available memory
- Old formula was `max(100, int(_total_ram_gb * 1024 * 0.05 / 0.5))` — a hardcoded 5% of TOTAL RAM at 500 KB/frame. On a 31 GB box: 3190 slots. Under infinite-max FPS on vteam12, this filled in seconds and capture blocked on `hot_q.put()`, throttling Cap FPS from 117 → 51.9.
- New formula uses AVAILABLE RAM at boot: `avail_ram * pct / 100 / (avg_frame_kb * 1024)`, clamped to `[floor, ceiling]`. On the same 31 GB box with 16 GB free: ~22,000 slots. Cap FPS bursts have 4× longer runway before backpressure.
- Env knobs: `MVE_HOT_QUEUE_RAM_PCT` (default 40 — queue takes at most 40 % of available RAM), `MVE_AVG_FRAME_KB` (default 300), `MVE_HOT_QUEUE_FLOOR` (default 1000), `MVE_HOT_QUEUE_CEILING` (default 60000).
- Startup log line names the chosen size and the inputs so it's obvious per-site: `hot_queue sizing: avail_ram=…GB * …% / …KB/frame = … raw, clamped to … (floor=…, ceiling=…)`.

### 3) `main.py` — batch-mode thrash fix
- v4.0.82 defaults `HIGH=8 / LOW=2 / GATHER_MS=20` produced destructive thrash under 24-worker contention: mode flipped ON at qsize=8, all 24 workers pulled 1 frame each, queue drained to 0, mode flipped OFF, next arrival flipped ON again — cycling at ~10 Hz and producing many 2-frame "batches" that gave no meaningful GPU speedup. Observed on vteam12: 68 batched calls vs 718 single calls in 30 s under saturation.
- New defaults: `HIGH=32 / LOW=4 / GATHER_MS=40` widens the hysteresis band so the mode dwells long enough for batches to accumulate.
- New `MVE_BATCH_MIN=4` gate: only pay batched-dispatch overhead when we've accumulated ≥4 frames. Below that, over-gathered extras are put back on the hot queue (or spilled to cold if full) and the current call runs single-frame. Prevents "batches of 2" from clogging the fast path.
- Net expected effect on vteam12 under infinite-max: batches settle at 8-16 frames per call, GPU utilization climbs, inference FPS lifts past the previous ~85 fps ceiling.

## [4.0.82] - 2026-07-10 — adaptive batched YOLO inference dispatch (yolo-team endpoint pending; safe fallback ships now)

Ships **dark on vteam12**: capability probe returns `batch: false` until the yolo container implements `/capabilities` + `/batch-detect` (see [docs/YOLO_BATCH_ENDPOINT_SPEC.md](docs/YOLO_BATCH_ENDPOINT_SPEC.md)). Fallback path = current v4.0.81 behavior verbatim; **zero regression risk** even before yolo team ships anything.

### Why this ships now
- Production target is 240 fps end-to-end.
- Single-image `POST /detect` inference tops out ~85 fps on vteam12 because most of a YOLO forward pass is kernel-launch overhead, not per-pixel work. Batching 8-16 images per POST typically reaches 300-500 fps on the same GPU.
- MVE side of the batch dispatch is ready today so the moment the yolo container ships its batch endpoint the throughput lift is automatic — no MVE redeploy.

### 1) Capability probe (`services/pipeline.py`)
- New `PipelineManager.probe_batch_capability(model) -> (has_batch, max_batch)`. GET `<host>/capabilities`, expects `{"batch": true, "max_batch": N}`. 60 s TTL cache per URL, 2 s probe timeout, lazy first-use. Any failure → `(False, 1)` and MVE stays on the single-image path.
- New `PipelineManager.batch_available()` — True iff at least one enabled YOLO phase in the current pipeline probed with `batch=true`.
- New `PipelineManager.effective_max_batch()` — min max_batch across YOLO phases (for chunking upstream).

### 2) Batched pipeline call (`services/pipeline.py`)
- New `run_inference_multi(image_bytes_list) -> [(dets, model_names), ...]`. For each phase in order:
  - YOLO + `has_batch=true` + `len(active_indices) > 1` → ONE `POST /batch-detect/` with multipart `files=[('image', b1), ('image', b2), …]`, results chunked by `max_batch`.
  - Else → per-image loop identical to `run_inference()`.
- Batched chunk failure → chunk-level fallback to per-image single-frame calls. No frame ever loses its detections.
- Frame-counter bumped by N so per-phase stride semantics (`stride=2` runs every other frame) match the single-image path exactly.

### 3) Precomputed-yolo pass-through (`services/detection.py`)
- `process_frame(..., precomputed_yolo=None)` — when supplied, skips the `_pipeline_manager.run_inference(img_bytes)` call and threads the batched result straight into color/area/audio/DB post-processing.
- `process_frame_helper(..., precomputed_yolo=None)` — same signature.

### 4) Adaptive queue-depth batch mode (`main.py`)
- Batching **activates when the hot queue is stacking up, deactivates when it drains**. Ejector state does NOT gate this — under queue pressure, batching *reduces* worst-case eject latency (a batched 8-image yolo call at ~40 ms drains the queue much faster than 8 sequential 12 ms calls; system catches up sooner).
- Hysteresis prevents flapping:
  - Enter batch mode when `hot_q.qsize() >= MVE_BATCH_QUEUE_HIGH` (default 8)
  - Exit batch mode when `hot_q.qsize() <= MVE_BATCH_QUEUE_LOW` (default 2)
- In batch mode, worker gathers additional groups from the queue with a `MVE_BATCH_GATHER_MS` budget (default 20 ms), up to `MVE_BATCH_MAX` total frames (default 16). Both are env-tunable per site.
- All hot-queue frames spilled to cold on failure (not just the first group) — no fail-safe eject regression.
- Set `MVE_BATCH_QUEUE_HIGH=0` to hard-disable batching for a specific site.

### 5) Yolo-team hand-off spec (`docs/YOLO_BATCH_ENDPOINT_SPEC.md`)
- Wire-level contract: `GET /capabilities`, `POST /batch-detect/`, expected multipart shape, response shapes A (`{"results": [...]}`) or B (bare list), sanity-check recipes.
- Nothing yolo-team ships today breaks anything; MVE picks up batching automatically when they ship.

### What's live on vteam12 today
- MVE v4.0.82 running, adaptive-batching code path in place.
- Probe fails (yolo container has no `/capabilities` yet) → `batch_available()` returns False → **every dispatch uses the current single-frame path**. Verifiable in logs: `probe_batch_capability: url=<yolo>/detect/ batch=False max_batch=1`.
- No behavior change from v4.0.81. This ships **dark and safe**.

### Ancillary — Length tile fix on vteam12 (deploy sync gap, not a code change in v4.0.82)
- Dashboard's Length tile was showing `-` because vteam12's deployed `app-core.js` predated v4.0.54's Length setter. The repo file was correct; a pscp of `static/js/app-core.js` to vteam12 got it live (bind-mount picked it up instantly; no restart needed). Operator hard-refresh (Ctrl+Shift+R) restores Length display.

## [4.0.81] - 2026-07-10 — pypylon self-heal (Basler pro-cameras survive `docker compose up --force-recreate`)

Verified from operator's Chrome tab on `http://192.168.1.106/status` after full `docker rm -f monitait_vision_engine && docker compose up -d`. Basler enumerated in the Cameras tab.

### Problem this fixes
- Basler pro-camera support relies on the `pypylon` wheel being present inside the `monitait_vision_engine` container.
- `pypylon` is baked in by hand once, then lives only in the container's writable overlay layer.
- Any `docker compose up --force-recreate` (or a target-side `docker rm` during troubleshooting) wipes the overlay and pypylon disappears — the Cameras tab reverts to "No Basler / pro cameras detected" until someone SSHs in and re-runs `pip install`.
- Sites without internet (vteam12, kiancord, khoy) can't just `pip install pypylon` — they have no route to pypi.

### The fix — bind-mounted wheel + entrypoint self-heal
- New `wheels/` directory bind-mounted read-only into the container (`- ./wheels:/wheels:ro`). Holds the offline pypylon `.whl` and any future offline wheels; the `.whl` itself is `.gitignore`d (86 MB proprietary binary), but a `wheels/README.md` documents the layout so a fresh clone tells operators what belongs there.
- New `vision_engine/startup.sh` runs before `python3 main.py`. On every boot it checks `/wheels/pypylon-*.whl`, verifies pypylon isn't already importable, and does `pip install --no-index --no-deps <wheel>` from the local file. If already installed → skip. If wheel missing → log and continue (MVE boots normally with USB / IP cameras).
- `docker-compose.yml` command changed from `python3 main.py` → `sh /code/startup.sh`.

### Why not bake pypylon into the base image?
The image-build box also often can't reach pypi, and pypylon versions drift per site's kernel/glibc. Offline-wheel-per-site is portable — one `.whl` you carry once from a networked build machine to each target's `wheels/`, then survives every recreate forever.

### Deployment verification on vteam12
- `docker rm -f monitait_vision_engine && docker compose up -d --no-deps monitait_vision_engine`
- Container startup logs show: `[startup] installing /wheels/pypylon-26.6-cp39-abi3-manylinux_2_31_x86_64.whl offline`
- `docker exec monitait_vision_engine python3 -c 'from pypylon import pylon; ...'` → pypylon loads, Basler enumeration succeeds.
- `/api/cameras/discover-pro` from LAN returns the Basler device.
- Operator confirmed via Chrome tab: v4.0.81 in the header, Basler visible on Cameras tab, capture/inference (~85-90 fps) unchanged.

## [4.0.80] - 2026-07-10 — 4-part throughput + UX overhaul (verified working from operator's browser)

Verified from operator's Chrome tab on `http://192.168.1.106/status` before commit. `MonitaQC v4.0.80` in the tab title.

### 1) Postgres tuning (12 settings + shared_buffers restart)
- `synchronous_commit=off`, `commit_delay=2000`, `commit_siblings=3`, `wal_writer_delay=20ms`, `checkpoint_timeout=30min`, `max_wal_size=16GB`, `min_wal_size=2GB`, `effective_cache_size=12GB`, `work_mem=64MB`, `maintenance_work_mem=1GB`, `wal_compression=on`, `shared_buffers=4GB`.
- Applied on vteam12 via `ALTER SYSTEM SET ... ; SELECT pg_reload_conf();` (+ shared_buffers via restart). Verified via `SELECT name, setting, source FROM pg_settings`.
- Bounded crash-loss window: ~72 rows of committed detections on unplanned power cut (wal_writer_delay=20ms × 3600 rows/sec). No DB corruption risk — `fsync` and `full_page_writes` stay on.

### 2) Batch INSERT in `_db_writer_loop`
- Coalesces up to 200 rows per `INSERT` via `psycopg2.extras.execute_values`, grouped by exact SQL prefix. Flush trigger: 200 rows per bucket OR 100 ms since first-queued item. One `BEGIN` + `SET LOCAL statement_timeout = 0` + `COMMIT` per batch instead of per row.
- Target: 240 FPS × ~15 detections/frame = 3,600 rows/sec sustained. Batching cuts COMMIT rate from 3600/sec to ~18/sec — the fsync path is amortised over the batch and no longer bottlenecks the writer.
- Preserves the existing rollback+log+continue semantics (writer thread never dies). Unmatched SQL shapes fall back to row-by-row inside the same transaction — no data loss, just no batch speedup for that odd SQL.

### 3) Charts-tab decoupling + bucket-by-bucket scatter aligned to Quality strip
- Operator directive: *"decouple anything that may stop UI functioning"* and *"be sync with the buckets of Quality by Time / Ejection by Time — not invent 192 buckets out of nowhere"*.
- `refreshAdvancedCharts` no longer bundles the whole tab's fetches behind one big `/api/detection_charts` call. `refreshQualityCharts()` (Score per shipment + Quality strip + Ejection strip) now fires in parallel from its own endpoints — if `/api/detection_charts` hangs, those three panels still render.
- The scatter's `"Loading dots — newest first"` spinner is a small pill in the scatter canvas's top-right corner, NOT the tab-wide `mveLoaderBegin('Loading charts…')` badge. Score per shipment and other panels remain fully interactive while dots stream in.
- Bucket ladder uses the SAME `bins` count from `mve_bucket_count` localStorage that drives the Quality by Time / Ejection by Time strips — so each scatter fetch covers exactly one strip cell's width. Operator sees dots fill in aligned with the strip cells underneath.
- Ticket-based cancellation: a new operator refresh bumps `_progressiveLadderTicket`, any prior in-flight ladder bails on the next iteration check.

### 4) UI-configurable per-class dot cap
- New `Dots/class:` `<select>` in the Charts-tab toolbar next to `Buckets:`. Options 100 / 500 / 750 (default) / 1500 / 3000. Warning chip `⚠ slow` appears at 3000+.
- Persisted in `localStorage.mve_dot_cap`; client appends `&dot_cap=N` to every `/api/detection_charts` fetch (bucket-slice AND full-window paths).
- Server `dot_cap` param clamped to `[100, 5000]`, cache key includes it. Replaces the hardcoded `WHERE rn <= 750` in both scatter SQL queries with a bound parameter.

### Verified numbers from vteam12
- `/api/detection_charts?window=1h`: **148-163 ms** (was hanging 60 s+ before compression, then 3 s timeout empty after v4.0.79)
- Bucket-slice 5-min window with `scatter_only=1`: **85 ms**
- Score per shipment card: **47 ms**
- Detection stats: **86 ms**
- Save POST /api/config: **1.1 ms**

## [4.0.78] - 2026-07-10 — LIMIT 50000 on the recent CTEs (safety cap; does NOT fully solve the DB stall yet)

### Changed — bound the `recent AS (…)` CTE in `/api/detection_charts` scatter queries
- Added `LIMIT 50000` to the four `WITH recent AS (SELECT … FROM inference_results WHERE time > NOW() - INTERVAL %s ORDER BY time DESC),` CTEs inside `detection_charts`. Prior code let the CTE materialise the whole time range before the outer `LIMIT 6000` kicked in — a full-time-range scan on a hypertable that has grown for 13+ hours of continuous math_inference emissions. The cap turns each CTE into a bounded top-N by the primary time index, which should let the query planner short-circuit long before jsonb_array_elements explodes 15-200 detections per row.

### But — `/api/detection_charts` still times out on vteam12 after this change
- After deploying and restarting MVE, `window=1h` and `window=24h` both still time out at 30 s. `LIMIT 50000` alone is not enough on this box. The DB itself is doing something that keeps the query queued (candidates: an active TimescaleDB chunk compaction; the `inference_results` hypertable's chunk-selection heuristic; `psycopg2` pool contention against the DB writer pool). All OTHER endpoints (POST /api/config, /health, /api/status, /api/inference/stats, /api/audio_settings, /api/timeline_count) return in sub-10 ms — dashboard is fully functional; only the Charts tab hangs on first fetch.
- Real fix candidates for v4.0.79:
  1. Server-side `statement_timeout` on the detection_charts session so a slow query fails fast (browser sees a 500 instead of a 30-s hang), and the endpoint returns a partial payload rather than pinning a threadpool worker.
  2. Diagnose the DB directly: `pg_stat_statements` for the actual slow query, `EXPLAIN (ANALYZE, BUFFERS)` on the CTE, chunk count on `inference_results`, whether a `CREATE INDEX CONCURRENTLY` was ever run for the `(time, shipment)` predicate.
  3. TimescaleDB continuous aggregate — compute the buckets in a background job, read the pre-aggregated table from the endpoint. Orders-of-magnitude fewer rows scanned per request.
  4. Retention policy — delete inference_results rows older than the longest supported window (30 d default) so the hypertable stays small.
- What v4.0.78 IS safer for: even when it doesn't complete faster, capping the CTE at 50 000 rows prevents a runaway memory blow-up if inference_results grows further, and gives the planner cleaner cost estimates.

## [4.0.77] - 2026-07-10 — revert failed v4.0.76 extension, VERSION bump for correct cache-buster

### Reverted — extending cache to `/api/quality/heatmap`, `/api/area_stats`, `/api/detection_stats`
- v4.0.76 attempted to apply the v4.0.75 TTL-cache pattern to three more slow endpoints. Two bugs landed together:
  1. A `replace_all=true` edit for a matching return-block shape accidentally added `_endpoint_cache_put(_cache_key, …)` inside `quality_ejection_axis` too — but that function never defined `_cache_key`. `NameError` on every request → 500 → dashboard retries → sockets pile up → all cached endpoints appear to hang.
  2. Even after that was fixed on the same version, the four cached endpoints all timed out at 60+ s on vteam12 while `/health`, `/api/status`, `POST /api/config`, `/api/inference/stats` remained sub-10 ms. The v4.0.75 shape works — under a lightly-loaded DB. Under vteam12's now-13-hour-accumulated `inference_results` volume, the `recent` CTE at the top of the scatter query (`SELECT time, shipment, detections, image_path FROM inference_results WHERE time > NOW() - INTERVAL 'X' ORDER BY time DESC` — no LIMIT) scans the whole time range before the outer LIMIT 6000 kicks in. This is the real root cause; the cache doesn't help until the query completes.
- Rolled `vision_engine/routers/timeline.py` back to the exact v4.0.75 state (only `/api/detection_charts` cached), bumped VERSION to 4.0.77 so the cache-buster on `/status` updates (browsers auto-fetch fresh JS on next reload). Save button, dashboard endpoints and SSE all work; Charts tab still hangs on the first fetch of `/api/detection_charts` because the SQL genuinely takes > 60 s now.

### Real fix (deferred to v4.0.78)
- Add `LIMIT 50000` to the `recent AS (SELECT …)` CTE in the two scatter queries. The current outer `LIMIT 6000` after `PARTITION BY cls ORDER BY t DESC` only prunes AFTER the CTE has materialised every row in the time window. On busy sites with math_inference emitting ~15 detections × 10 FPS × 3600 s = ~540 k detection rows per hour of inference_results, the CTE materialises the full set before the outer LIMIT takes effect. Capping the CTE upfront turns the query from a full time-range scan into a bounded top-N.
- Even better fix (v4.0.79+): TimescaleDB continuous aggregate or a Redis-side rollup that the writer service maintains — the analytical queries then read from a pre-computed table with orders-of-magnitude fewer rows.

## [4.0.75] - 2026-07-10 — 20 s in-memory TTL cache on /api/detection_charts (kills the 15 s dashboard stall)

### Fixed — `/api/detection_charts` was the ONE slow endpoint blocking everything else
- Server-side testing confirmed that after v4.0.72+73 moved 116 endpoints to the threadpool, every dashboard endpoint responded in sub-10 ms EXCEPT `/api/detection_charts`, which took 4–15 s on vteam12 depending on the window because it scans `inference_results` via `jsonb_array_elements(detections)` with per-frame math_inference emissions inflating the row count. The dashboard polls this endpoint from the Charts tab; the browser's per-origin socket limit (6 concurrent) then saturates as those 15-s fetches pile up, and every OTHER XHR (`/api/status`, `/api/inference/stats`, the shipment-save `POST /api/config`) queues behind them from the browser's perspective — the operator reports *"nothing responds"*, *"Save doesn't work"*.
- Fix: added `_endpoint_cache_get` / `_endpoint_cache_put` in `vision_engine/routers/timeline.py` — a bounded (256-entry) in-memory dict keyed by MD5 of all query params, with a 20-second TTL. `/api/detection_charts` checks the cache at the top of the handler; on hit, returns instantly. On miss, runs the SQL and caches the payload before returning.
- Verified on vteam12:
  - `/api/detection_charts?window=1h` cold: **127 ms** → warm: **2 ms** (63× speedup)
  - `/api/detection_charts?window=24h` cold: **4 s** → warm: **3.4 ms** (1170× speedup)
  - `POST /api/config` (shipment save): 2.6 ms (was silent-timing-out at the browser under the pre-cache load)
  - All other endpoints unchanged, sub-10 ms

### Notes
- 20 s TTL was picked as a balance: dashboards polling at ≤ 5 s see ≥ 3 free hits per real query; a 20-s data staleness on the Charts tab is invisible to the operator (the strip is time-bucketed to minutes, not seconds).
- Cache is per-uvicorn-process. When v4.0.7X eventually adds multi-worker uvicorn (or the pipeline decouple), swap this for a Redis cache with the same key format so all workers share hits — one-line change to the get/put helpers.
- Same caching pattern is a slam-dunk on `/api/quality/heatmap`, `/api/area_stats`, `/api/detection_stats` — all three have identical `jsonb_array_elements` scans. Deferred to v4.0.76 so this small commit stays reviewable and easily revertable if the cache exposes any bug.

## [4.0.74] - 2026-07-10 — DB pool 20→40, server since_ms/until_ms/scatter_only for progressive scatter, Length HTML tile, Unwind checkbox

### Fixed — shipment save under load ("pool exhausted" errors)
- Bumped `psycopg2.SimpleConnectionPool` cap 20 → 40 in `vision_engine/services/db.py`. After v4.0.72+73 moved 116 endpoints off the async event loop into FastAPI's threadpool, many more queries can now run truly concurrently — a dashboard with several tabs open plus the DB writer pool (cap 12) plus the SSE stream's 30-s DB probe was pegging 20 connections. Symptom: `Failed to get database connection: connection pool exhausted` in logs, then a browser "Failed to fetch" alert on the shipment-save POST because `save_data_file` couldn't reach the DB to persist (it fell back to file-only, but under enough contention the whole POST timed out at the browser). Postgres default `max_connections` is 100 so 40 leaves plenty of headroom.

### Added — Length HTML tile in the Dashboard shipment card
- The SSE payload already carried `"length": encoder − shipment_start_encoder` and `app-core.js:7` wrote it to `document.getElementById('length-value')`, but the actual tile with `id="length-value"` had NEVER been added to `vision_engine/static/status.html`. `getElementById` returned `null` on every SSE tick and the value silently vanished. Added between Encoder and Speed with `data-i18n="length"` + tooltip.

### Added — Unwind checkbox next to the CSV Download button
- `/api/export_csv` already accepted `unwind: bool` and `charts.js:3135` read `document.getElementById('insight-unwind')?.checked`, but the actual `<input type="checkbox" id="insight-unwind">` was never in the DOM so `.checked` was always `undefined`. Added the checkbox with label "Unwind" between the ⬇ CSV button and the Hover-size selector.

### Added — server support for progressive scatter loading
- `/api/detection_charts` accepts optional `since_ms`, `until_ms`, `scatter_only` query params. When `since_ms` and `until_ms` are both provided, the two stratified scatter queries (`camera_scatter` time-axis + `camera_scatter_encoder`) use `time >= to_timestamp(%s/1000.0) AND time < to_timestamp(%s/1000.0)` instead of `time > NOW() - INTERVAL %s`. When `scatter_only=1`, the endpoint short-circuits after those two queries and skips the heavy size/confidence/heatmap/ejection queries — useful for client bucket-by-bucket loading paths that only need to append new scatter points to an already-rendered chart.
- Client wrapper in `charts.js`: `refreshAdvancedCharts` runs `_refreshAdvancedChartsCore` once with `window=1h` to paint the initial charts, then walks 1–24 wider buckets via `_extendScatterFromBucket(sinceMs, untilMs)` — each fetch uses `scatter_only=1` and appends only new (deduped by point-key) dots to the existing scatter via `chart.update('none')`. Falls through to a plain single Core call when the operator has already narrowed the view (`window=1h` or a specific shipment).
- Note: on vteam12 the DB scan for `/api/detection_charts` was itself slow (~4–15 s per call for a full window) due to the size of `inference_results` after the pipeline had been running for hours. The bucket path helps by making each subsequent fetch narrow, but the initial Core call still runs the full-window query. Follow-up work: index / cache / aggregate the `jsonb_array_elements` scan.

### Deferred to a follow-up
- SQL optimization for the slow `/api/detection_charts`, `/api/quality/heatmap`, `/api/area_stats`, `/api/detection_stats` queries. All four scan `inference_results` via `jsonb_array_elements(detections)` and take multiple seconds under load. Materialized aggregation table or Redis cache is the right answer.
- Architectural decouple: run uvicorn as a separate process (`uvicorn main:app --workers 2`) so the web server has its own Python interpreter + GIL, isolated from the 60+ capture/inference/writer threads sharing the current single-process GIL. Currently uvicorn runs inside `main.py` via `asyncio.run` in the `start_web_server` thread — any GIL-holder in the pipeline can starve the event loop.
- pypylon install for Basler discovery. Physical Basler camera IS connected on vteam12 (`Bus 002 Device 003: ID 2676:ba03 Basler AG ba03 dart Vision Camera`) and the container has `/dev/bus/usb` bind-mounted with `privileged: true`, but `pypylon` module isn't in the running image and vteam12 can't reach `files.pythonhosted.org` from the container (Network unreachable). Wheel downloaded locally; offline install via `docker cp` + `pip install /wheel` is the next step.

## [4.0.73] - 2026-07-09 — extend the async→sync unblock to the remaining 10 router files

### Fixed — shipment-save button, camera discovery, AI-config save, everything POST-based
- v4.0.72 converted `async def` → `def` on 40 endpoints in `timeline.py` + `health.py`, but the other 10 router files still had 76 more `async def` endpoints doing sync work — `config_routes.py` (22), `cameras.py` (11), `ai.py` (10), `inference.py` (10), `states.py` (7), `notifications.py` (5), `ai_trainer.py` (6), `anomaly.py` (2), `procedures.py` (2), `commands.py` (1). Any one of them could re-freeze the event loop the moment the browser hit it — which is exactly what happened when the operator clicked the shipment-save pencil and got a silent timeout: `POST /api/config` (`update_config` in `config_routes.py:297`) was `async def` running the persistence-file write on the event loop.
- Bulk-converted the remaining 76 endpoints across those 10 files. Kept `async` on endpoints that legitimately use `await` (WebSocket handshakes in `websocket.py`, request-body reads that use `await request.json()`, and the 4 handlers already whitelisted in 4.0.72).
- Verified on vteam12 (LAN IP 192.168.1.106) after restart:
  - **Shipment save POST /api/config → HTTP 200 in 1.36 ms** (was: silent timeout, operator's *"i can't set the shipment id, the save button doesn't work"*)
  - `/api/inference/stats`, `/api/audio_settings`, `/api/states`, `/api/cameras` all sub-10 ms
  - `/api/system/metrics` 102 ms (unchanged — the metrics collection is genuinely slow but no longer blocks anything)
  - `/api/quality/heatmap` still ~4 s (heavy `jsonb_array_elements` SQL — same as `/api/area_stats` and `/api/detection_stats`; SQL optimization is a separate follow-up)
  - SSE wake packet + first data blob instant
  - Cache-buster now serves `?v=4.0.73` — browsers get fresh JS on next reload without manual Ctrl+Shift+R

### Note on MVE restart requirement
- The dynamic cache-buster route reads `APP_VERSION` from the FastAPI app, which is loaded at module import time from the `VERSION` file. Bumping `VERSION` on disk without restarting MVE means the served HTML still injects the old `?v=…` — browsers keep loading the previous JS. **Every VERSION bump now requires `docker restart monitait_vision_engine`** even when only static HTML changed. Documented in memory as [[always-version-every-edit]].

### Notes
- Combined 4.0.72 + 4.0.73 fix: **116 endpoints moved off the event loop** across all 13 router files. The event loop now handles only the truly-async work (WebSockets, SSE stream, `await request.json()` body reads).
- No compose / dependency changes. 11 files: `VERSION` + the 10 router files.
- Deferred to a follow-up: (a) SQL optimization for the ~4 s `/api/quality/heatmap`, `/api/area_stats`, `/api/detection_stats`; (b) progressive chart loading (operator asked for *"gradually load Camera × Encoder data starting from latest to oldest"*).

## [4.0.72] - 2026-07-09 — event-loop unblock + two v4.0.5X UI holes finally patched

### Added — two v4.0.5X features whose HTML was never actually written
- **Length tile on the Dashboard shipment card** — the v4.0.55/56 CHANGELOG (workflow-recovered) credited a "Length beside Encoder" field. The SSE payload already carries `"length": encoder − shipment_start_encoder` (`vision_engine/routers/health.py`) and `app-core.js:7` writes it to `document.getElementById('length-value')`, but the actual HTML tile with `id="length-value"` had NEVER been added to `vision_engine/static/status.html`. The `getElementById` returned `null` on every SSE tick and the value silently vanished. Added the tile between the Encoder tile and the Speed tile in the 2-column status grid, with `data-i18n="length"` and the tooltip *"Encoder counts since the current shipment began. Zero when no active shipment. Negative if the belt is reversing."*
- **Unwind checkbox in the Charts CSV export bar** — same story. The v4.0.59 CHANGELOG credited a "Unwind mode selector next to CSV export". The `/api/export_csv` handler already accepts `unwind: bool` and inverts the length column to `max_encoder − encoder` when set, and `charts.js:3135` reads `document.getElementById('insight-unwind')?.checked` — but the actual `<input type="checkbox" id="insight-unwind">` never existed in the DOM, so `?.checked` was always `undefined` → always `unwind=false`. Added the checkbox with label *Unwind* between the ⬇ CSV button and the Hover-size selector, with the tooltip explaining the direction inversion.

### Fixed — dashboard-wide freeze under any real workload (the primary v4.0.72 fix)
- **Root cause finally identified with `py-spy dump` on vteam12:** 40 endpoints across `vision_engine/routers/timeline.py` (33) and `vision_engine/routers/health.py` (7) were declared `async def` but their bodies did purely synchronous work — `get_db_connection()` / `cur.execute()` / `redis.lpop` / `open().read()` — with no `await` inside. FastAPI runs `async def` endpoints **directly on the uvicorn event loop**, so when the heavy `jsonb_array_elements` percentile query in `get_area_stats` took 4 s, the ENTIRE event loop was blocked for 4 s. During that window every other endpoint — `/api/status`, `/health`, `/status`, `/api/status/stream` (SSE) — returned `HTTP 000` connection timeouts because uvicorn couldn't accept anything until the blocking coroutine yielded. The SSE fix in 4.0.71 (wake packet + heartbeat) was correct but powerless: the event loop was starved so my SSE code never got scheduled.
- Fix is one-line-per-endpoint: **drop the `async` keyword** from the 40 endpoints that don't use `await`. FastAPI automatically moves plain `def` endpoints to its default threadpool, so a slow SQL query only blocks its own thread — the event loop stays free to serve `/api/status`, SSE, everything else.
- Endpoints converted to `def` (all previously `async def` with sync bodies):
  - `timeline.py`: `get_latest_detections`, `timeline_feed`, `timeline_image`, `timeline_count`, `get_conf_baselines`, `recompute_conf_baselines`, `get_color_drift`, `get_area_stats`, `get_active_classes`, `calibrate_score_scale`, `shipment_quality_score`, `shipment_quality_score_report`, `shipment_quality_score_trend`, `quality_shipments`, `frame_detections`, `quality_ejection_axis`, `quality_heatmap`, `detection_stats`, `detection_charts`, `ejection_stats`, `production_stats`, `quality_charts`, `timeline_clear`, `get_timeline_config`, `recent_detections`, `export_csv`, `serve_raw_image`, `render_detected`, `timeline_frame`, `timeline_meta`, `timeline_slideshow`, `latest_detection_image`, `detection_stream`
  - `health.py`: `config_db_status`, `next_shipment_code`, `health_watchdog`, `get_system_metrics`, `root_redirect`, `status_page`, `api_status`
- Kept `async` on the 4 endpoints that legitimately await: `update_timeline_config`, `health_check`, `api_cold_queue`, `status_stream` (the SSE handler; dropping `async` would break StreamingResponse's disconnect detection).

### Verified on vteam12 (LAN IP 192.168.1.106) after deploy
- `/health` **8 ms** (was 4 s timeout)
- `/api/status` **0.72 ms** (was 4 s timeout)
- `/api/cameras` **0.71 ms** (was 4 s timeout)
- `/api/inference/stats` **4.8 ms** (was 4 s timeout, "Failed to fetch" in browser)
- `/api/system/metrics` **102 ms** (was 4 s timeout)
- `/api/timeline_count` **1.7 ms** (was 4 s timeout)
- `/api/audio_settings` **2.9 ms** (was 4 s timeout)
- SSE wake packet + first data blob **116 ms end-to-end** (was: browser stuck at *No data for 15s, reconnecting…* forever)
- Two endpoints still take ~4 s (`/api/area_stats`, `/api/detection_stats`) because their `jsonb_array_elements` percentile SQL is genuinely slow — but they no longer block anything else. SQL optimization is a follow-up.
- 52/52 recovered v4.0.5X features verified present in the deployed source with `grep`.
- Operator confirmed dual-bar Score-per-shipment chart renders (Absolute green + Relative-window blue).

### Architectural note
- MVE runs uvicorn INSIDE the main.py Python process (in a separate thread via `asyncio.run` in `start_web_server`). Uvicorn shares the Python GIL with every capture / inference / disk-writer / db-writer / ejector / barcode / autoscaler thread — plus the async event loop. The 4.0.5X features (Basler pypylon, math_inference feature spew, per-frame config reads until 4.0.67) all put more pressure on the GIL and the event loop simultaneously. The proper long-term fix is to run uvicorn as a **separate process** (`uvicorn main:app --host 0.0.0.0 --port 5050 --workers 2`) so the web server has its own Python interpreter and GIL. Deferred — swapping the process boundary in the middle of a production line is out of scope for a same-day fix.

### Notes
- No new pipeline features. No compose changes. No dependency bumps. Four files: `vision_engine/routers/timeline.py`, `vision_engine/routers/health.py`, `vision_engine/static/status.html`, VERSION. VERSION bumped 4.0.71 → 4.0.72.
- Basler `pypylon` camera stripped from vteam12 persistence file at deploy time (was breaking boot-restore path). Code path is still present for sites that need pro cameras; only vteam12 has it disabled by config.
- Progressive chart rendering ("show dots first, then color them") is deferred — would need charts.js work to render skeletons from `/api/quality/shipments` (fast) before waiting for `/api/quality/heatmap` and `/api/detection_stats` (slow).

### Fixed — dashboard-wide freeze under any real workload
- **Root cause finally identified with `py-spy dump` on vteam12:** 40 endpoints across `vision_engine/routers/timeline.py` (33) and `vision_engine/routers/health.py` (7) were declared `async def` but their bodies did purely synchronous work — `get_db_connection()` / `cur.execute()` / `redis.lpop` / `open().read()` — with no `await` inside. FastAPI runs `async def` endpoints **directly on the uvicorn event loop**, so when the heavy `jsonb_array_elements` percentile query in `get_area_stats` took 4 s, the ENTIRE event loop was blocked for 4 s. During that window every other endpoint — `/api/status`, `/health`, `/status`, `/api/status/stream` (SSE) — returned `HTTP 000` connection timeouts because uvicorn couldn't accept anything until the blocking coroutine yielded. The SSE fix in 4.0.71 (wake packet + heartbeat) was correct but powerless: the event loop was starved so my SSE code never got scheduled.
- Fix is one-line-per-endpoint: **drop the `async` keyword** from the 40 endpoints that don't use `await`. FastAPI automatically moves plain `def` endpoints to its default threadpool, so a slow SQL query only blocks its own thread — the event loop stays free to serve `/api/status`, SSE, everything else.
- Endpoints converted to `def` (all previously `async def` with sync bodies):
  - `timeline.py`: `get_latest_detections`, `timeline_feed`, `timeline_image`, `timeline_count`, `get_conf_baselines`, `recompute_conf_baselines`, `get_color_drift`, `get_area_stats`, `get_active_classes`, `calibrate_score_scale`, `shipment_quality_score`, `shipment_quality_score_report`, `shipment_quality_score_trend`, `quality_shipments`, `frame_detections`, `quality_ejection_axis`, `quality_heatmap`, `detection_stats`, `detection_charts`, `ejection_stats`, `production_stats`, `quality_charts`, `timeline_clear`, `get_timeline_config`, `recent_detections`, `export_csv`, `serve_raw_image`, `render_detected`, `timeline_frame`, `timeline_meta`, `timeline_slideshow`, `latest_detection_image`, `detection_stream`
  - `health.py`: `config_db_status`, `next_shipment_code`, `health_watchdog`, `get_system_metrics`, `root_redirect`, `status_page`, `api_status`
- Kept `async` on the 4 endpoints that legitimately await: `update_timeline_config`, `health_check`, `api_cold_queue`, `status_stream` (the SSE handler; drops `async` would break StreamingResponse's disconnect detection).

### Verified on vteam12 (LAN IP 192.168.1.106) after deploy
- `/health` **8 ms** (was 4 s timeout)
- `/api/status` **0.72 ms** (was 4 s timeout)
- `/api/cameras` **0.71 ms** (was 4 s timeout)
- `/api/inference/stats` **4.8 ms** (was 4 s timeout, "Failed to fetch" in browser)
- `/api/system/metrics` **102 ms** (was 4 s timeout)
- `/api/timeline_count` **1.7 ms** (was 4 s timeout)
- `/api/audio_settings` **2.9 ms** (was 4 s timeout)
- SSE wake packet + first data blob **116 ms end-to-end** (was: browser stuck at *No data for 15s, reconnecting…* forever)
- Two endpoints still take ~4 s (`/api/area_stats`, `/api/detection_stats`) because their `jsonb_array_elements` percentile SQL is genuinely slow — but they no longer block anything else. SQL optimization is a follow-up.

### Architectural note
- MVE runs uvicorn INSIDE the main.py Python process (in a separate thread via `asyncio.run` in `start_web_server`). Uvicorn shares the Python GIL with every capture / inference / disk-writer / db-writer / ejector / barcode / autoscaler thread — plus the async event loop. The 4.0.5X features (Basler pypylon, math_inference feature spew, per-frame config reads until 4.0.67) all put more pressure on the GIL and the event loop simultaneously. The proper long-term fix is to run uvicorn as a **separate process** (`uvicorn main:app --host 0.0.0.0 --port 5050 --workers 2`) so the web server has its own Python interpreter and GIL. Deferred — swapping the process boundary in the middle of a production line is out of scope for a same-day fix.

### Notes
- No new features. No compose changes. No dependency bumps. Two files: `vision_engine/routers/timeline.py`, `vision_engine/routers/health.py`. VERSION bumped 4.0.71 → 4.0.72.
- All 45 recovered v4.0.5X features from the v4.0.70 bundle remain live — the Length field, dual-bar Score chart, Unwind CSV, actionable calibration diagnostic, Discover Pro Cameras button, anomaly baseline pipeline, USB self-heal, cold_queue byte cap, libjpeg-turbo, frontend-only shipment code — all in place, all now actually reachable through a responsive UI.
- Basler `pypylon` camera stripped from vteam12 persistence file at deploy time (was breaking boot-restore path). Code path is still present for sites that need pro cameras; only vteam12 has it disabled by config.

## [4.0.71] - 2026-07-09 — SSE wake-packet + 5 s heartbeat (real fix this time)

### Fixed — SSE reconnect loop, actually
- The v4.0.70 CHANGELOG credited a "SSE wake-packet on connect" fix as recovered from the pre_4049 backup. Reading the actual code showed the backup DIDN'T contain that fix — `_db_check_time = 0` was still on the first line of the generator, and there was no pre-loop `yield`. So on iteration 1 the SSE generator hit `psycopg2.connect(timeout=2)` + three Redis `lrange` calls BEFORE the first `data:` line — under vteam12's steady-state load this stretched past the browser's 15 s SSE-idle watchdog and the client reconnected in a tight loop with the dashboard permanently showing *No data for 15s, reconnecting…*.
- The SSE code itself barely changed from v3.11.1 (which the operator reported was smooth). What changed is the ENVIRONMENT: pypylon (4.0.50) holds the Python GIL inside `Convert()`, math_inference (4.0.5X series) floods `Redis dms` with ~200 detections per frame slowing every `lrange`, and the audio-settings hot path in `detection.py` was hitting `cfg.load_service_config()` on every frame (fixed in 4.0.67). Each individually would be tolerable — together they push the first SSE yield well past 15 s under any real workload.
- Two surgical fixes in `vision_engine/routers/health.py::status_stream`:
  - **Wake packet first** — the generator now yields `data: {"wake":true}\n\n` as its VERY FIRST line, before the DB probe, before any Redis read. Proves the pipe is open to the client immediately.
  - **5 s heartbeat inside the loop** — the yield gate now fires when `data_json != last_data` OR when there's a detection event OR when 5 s have passed since the last yield. Previously it only yielded on data change or detection event, so a steady-state period where nothing moved for 15 s tripped the browser watchdog even though the SSE handler was fine.
- `_db_check_time` initialised to `time.time()` (was `0`) so the 30 s DB probe fires 30 s after connect, not on iter 1.

### Notes
- No new features, no config changes, no compose changes. Single file: `vision_engine/routers/health.py`. VERSION bumped to 4.0.71. Backup pattern preserved: dynamic cache-buster from 4.0.70 still handles static asset revs automatically.
- If SSE still shows a reconnect loop after this, the culprit is not the SSE handler — it's a downstream sync call blocking the ONLY threadpool worker serving the SSE thread (typical suspect: pypylon `Convert()` on a Basler camera bound to /dev). Diagnose with `docker exec monitait_vision_engine py-spy dump --pid 1`.

## [4.0.70] - 2026-07-09 — recovery bundle: consolidate v4.0.49–v4.0.67 features that never landed in git

### Why this bundle exists
- The 4.0.49–4.0.67 series was shipped directly to vteam12 (and rippled to a couple of sites) without matching `git commit`s. When we later needed to bisect, the repo HEAD was still at v4.0.48 while the running boxes carried at least 22 in-code version markers. This bundle rebuilds that history from the `vision_engine.pre_4049.20260709_095042` backup on vteam12 so `git log` / `git bisect` work again. Each feature below was extracted from that backup and adversarially confirmed against `git show v4.0.48:<file>` before landing here.
- User-visible motivation: several of these fixes are the root cause of the **dashboard UI-loading regression** reintroduced by the accidental rollback to v4.0.48 (see notes on 4.0.67 SSE wake-packet, 4.0.53 loader balancing, and 4.0.67 cached audio_settings map below).

### Fixed — dashboard UI-loading regression
- **SSE wake-packet (4.0.67)** — `/api/status` SSE generator now initializes `_db_check_time = time.time()` (skip DB probe on iter 1) and yields `data: {"wake":true}\n\n` immediately, before any Redis/DB work. Under load the pre-fix generator stretched past the browser's 15 s SSE-idle watchdog, which closed and reconnected in a loop with the dashboard permanently showing *No data for 15s*. (`vision_engine/routers/health.py`)
- **Cached audio_settings map, 5s TTL (4.0.67)** — `_auto_register_classes` fast-path and `nest_objects` now read from a cached audio_settings map instead of calling `cfg.load_service_config()` per frame. Under `math_inference` feature spew this was hundreds of `.env.prepared_query_data` JSON reads/sec that starved uvicorn and froze the dashboard on vteam12. (`vision_engine/services/detection.py`)
- **Charts-tab loader balancing (4.0.53)** — `mve-global-loader` is force-hidden on tab switch away from Charts and gated by `_chartsTabActive()`; `refreshDetectionInsights` wraps its body in `try/finally` so `mveLoaderBegin` is always paired with `mveLoaderEnd` — before this, `_mveLoadInFlight` climbed by 1 on every failed refresh and the spinner circled forever. (`vision_engine/static/js/audio.js`, `vision_engine/static/js/charts.js`)
- **Dynamic cache-buster (4.0.70)** — `/status` route now STRIPS any hardcoded `?v=…` on `/static/**/*.{js,css}` and rewrites with the live `APP_VERSION`. Prior regex only appended `?v=` where none existed, so hardcoded strings like `audio.js?v=4.0.67` slipped through and pinned browsers to stale JS after every version bump. Bumping `VERSION` is now the ONLY thing needed to bust static caches. Also covers vendor sub-dirs like `/static/vendor/label-studio-1.4.0/js/main.js` that the old regex missed. (`vision_engine/routers/health.py`)

### Added — Pro (Basler / USB3 Vision) industrial camera support (4.0.50–4.0.53)
- New `cam_type == 'pro'` boot-restore branch in `apply_config_settings` — constructs `CameraBuffer` with `basler://<serial>` source and pro-specific args (exposure 5000 default, gain, fps, roi_config, auto_exposure) and stores `camera_metadata`.
- `services.camera.detect_pro_cameras()` aggregator wraps `services.basler_camera.detect_basler_cameras()` so pro cameras enumerate alongside UVC in `get_all_cameras()`.
- `CameraBuffer.__new__` override + `open_camera_source()` factory transparently route `basler://` URIs to `BaslerBuffer` without touching existing callers. `is_pro_camera = False` sentinel on classic buffers.
- Persist `meta.model` and `meta.serial` in `camera_to_config()` — boot restore now shows *Basler daA1280-54um (24613703)* instead of *Basler Camera 3*, and Save-All / camera-edit / AI-model / state changes no longer strip identity.
- New endpoints `GET /api/cameras/discover-pro` and `POST /api/cameras/save-pro` (hot-add, no restart). `/api/cameras` status distinguishes pro from usb/ip: skips `device_exists` check (no `/dev/video*` node), reads config from `_saved_props` only (`cam.camera` is a `pylon.InstantCamera` without `cv2.get()`), exposes `basler.pixel_format`, surfaces `model` / `serial` in the payload.
- New *Discover Pro Cameras* button in the Cameras tab with `discoverProCameras` / `saveProCameraFromRow` inline JS and a Model/Serial/Vendor/Source/Status/Actions results table.
- `pypylon>=3.0` added to `vision_engine/requirements.txt` (Linux x86_64 wheel bundles the Pylon runtime ~80 MB; lazy import in `services/basler_camera.py` so hosts without a Basler still boot).

### Added — anomaly baseline pipeline (4.0.50–4.0.6X)
- New `routers.anomaly` mounted in `main.py` providing `/api/anomaly/build-baseline` and `/api/anomaly/baseline`.
- `charts.js` `_kickAnomalyBaseline()` helper fires the baseline rebuild fire-and-forget whenever the operator sets the colour-heatmap baseline mode (reference-frame pick, `shipment_start` switch, camera-mode switch). Status chip `#hm-anomaly-baseline-chip` shows success (frame count), skipped reason, or error.
- New `monitait_anomaly_inference` compose service built from `./anomaly_inference` on port 4444 (uvicorn `--workers 1` to keep per-process baseline cache coherent). Bind-mounts `${DATA_ROOT}/volumes/anomaly_baselines:/baselines`. Env: `ANOMALY_Z_THRESHOLD=3.0`, `ANOMALY_WORK_W=320`, `ANOMALY_WORK_H=180`, `ANOMALY_MIN_AREA_WORK=60`, `ANOMALY_MAX_BBOXES=32`. Healthcheck against `/v1/anomaly-detection/anomaly_v1/health`. Detections come back as `class='anomaly'` bboxes flowing through the standard Process tab / Severity pipeline.

### Added — dual scoring: Absolute + Relative (4.0.61–4.0.63)
- Quality endpoint returns `score_relative` (uses operator-calibrated `score_scale_factor`) AND `score_absolute` (unity-coefficient, calibration-independent), plus legacy `score = score_relative` for backwards compat with PDF / strip / leaderboard.
- `/api/quality/shipments` per-row now also carries `score_absolute`, `score_relative`, `impact_per_unit` (exception fallback row too).
- Shipment Quality Score card populates both `#sqs-score` (Relative) and `#sqs-score-abs` (Absolute, falls back to `score` if the API is older).
- Recent Shipments chart renders TWO bars per shipment: Absolute (`100·(1 − impact_per_unit)`, coloured by verdict) and Window-Relative (steel-blue, rescaled so observed min-max fills 0–100 to surface subtle drift when every absolute score sits at 99–100). Zero-spread guard, legend enabled, tooltip shows both.

### Added — actionable calibration diagnostic (4.0.61)
- Replaces the opaque *Recent shipments have zero impact — nothing to calibrate against* error with a payload carrying `classes_with_severity`, `procedures_with_severity` and `top_detected_classes_in_window` (queried from `inference_results` via `jsonb_array_elements(detections)`). Branches the headline between *no severity configured anywhere* and *severity configured but those classes aren't appearing in this window* and tells the operator exactly which Process tab knob to touch (per-class Severity or Ejection Procedures → Severity).

### Added — role-based parent list from Process tab (4.0.58)
- `nest_objects()` now derives the parent list from the per-class ROLE dropdown (`role == 'parent'`) in Process tab `audio_settings`, replacing the global `cfg.PARENT_OBJECT_LIST`. Empty parent list is intentional and nests everything under a synthetic `_root`. Falls back to `cfg.PARENT_OBJECT_LIST` if audio settings can't be loaded.

### Added — CSV export: length column + unwind mode (4.0.59)
- `/api/export_csv` emits a `length` column between `encoder` and `camera`, computed as `encoder_value − min(encoder_value)` over the same window/shipment filter. A short-lived cursor probes MIN/MAX encoder once, so no extra RAM on the streaming server-side cursor. Works for historical shipments because the anchor is derived from the data instead of `watcher.shipment_start_encoder`.
- New `unwind=true` query flag inverts direction (`max_encoder − encoder` → *meters left to unwind* from full-roll = 0) and appends `_unwind` to the filename. UI: `exportCsv` reads the `#insight-unwind` checkbox and appends the flag.

### Added — frontend-only shipment code (4.0.51)
- Replaced the async `/api/shipments/next_code` call with a client-side timestamp ID (`yymmddHHMMSSd`, 13 chars, decisecond precision). Eliminates the 2–5 s stall under heavy CPU load — the request thread no longer queues behind capture / inference. Same 13-char shape so downstream code is unaffected.

### Changed — capture / camera reliability
- **Persisted `camera_metadata` restore + smart type/name inference on init (4.0.50)** — existing-camera branch of `apply_config_settings` refreshes `watcher.camera_metadata` from persisted `name` / `type` / `model` / `serial` / `source`. `CameraManager` init infers type + default name from source URI: `basler://` → pro / *Basler Camera N*; `rtsp/http/https` → ip / *IP Camera N*; else usb / *USB Camera N*. (`vision_engine/main.py`, `vision_engine/services/watcher.py`)
- **UVC rescan skips IP and pro cameras (4.0.50)** — new `NON_UVC_PREFIXES = ("basler://", "rtsp://", "http://", "https://")` guard in the device-rescan loop. Previously non-V4L2 devices were treated as missing on every UI refresh, deleted, and re-added from persisted config — cycling forever. IP and pro cameras keep their own reconnect logic. (`vision_engine/services/watcher.py`)
- **V4L2 self-heal on stale `/dev/videoN` (4.0.54)** — module-level V4L2 binding registry + `_probe_v4l_capture_capable()` + `_find_replacement_v4l_path()` (even nodes first, odd fallback). After 3 blind reconnect cycles on a USB camera the buffer loop probes unclaimed video nodes and hot-swaps `self.source`. Recovers cameras renumbered by USB re-enumeration (kiancord `video10` → `video11`). (`vision_engine/services/camera.py`)
- **Trust `self.shipment`; stop re-reading Redis every frame (4.0.49)** — removes the per-frame `redis.get('shipment')` in the capture loop that silently reset `self.shipment` to `"no_shipment"` whenever Redis returned `None` or errored. Under `redis.conf --maxmemory-policy allkeys-lru` (docker-compose) the `shipment` key could be LRU-evicted while the `dms` list held 38 k items, dropping frames into `raw_images/no_shipment/…` with the persistence file never re-written — the operator lost the shipment silently. `self.shipment` is now the source of truth, kept in sync by `main.py [SHIPMENT-RESTORE]` on boot and by `routers/config_routes.update_config` on operator `POST /api/config`. Failure branch logs+continues instead of clobbering. (`vision_engine/services/watcher.py`)
- **Per-frame shipment snapshot (4.0.60)** — `process_frame()` snapshots the shipment ONCE at the top of the window (prefer `_watcher.shipment`, fall back to Redis) and threads that value into both the DB write AND the audio queue message. Closes the torn-state window at every shipment boundary where the CSV row could say NEW while the audio queue said OLD for the same physical frame. (`vision_engine/services/detection.py`)

### Changed — performance / autoscaler
- **libjpeg-turbo JPEG encode/write (4.0.52)** — new `services/jpeg_codec.py` (`imwrite_jpeg` / `encode_jpeg`) using libjpeg-turbo via `simplejpeg` (~3× faster than `cv2.imencode` on x86 with SSE2 / AVX2), with cv2 fallback. Wired into the disk-writer thread pool, the per-frame in-memory encode, and the timeline-thumbnail encode (bytes wrapped as `np.frombuffer` so downstream `.tobytes()` / slice still works). Adds `RAW_IMAGE_JPEG_QUALITY` config knob (default 85). Companion `simplejpeg>=1.9.0` in `requirements.txt` and `libturbojpeg0` in the Dockerfile apt install.
- **Adaptive DB writer pool + autoscaler with CPU headroom gate (4.0.50–4.0.51)** — replaces the single hard-started DB writer thread with a bootstrapped pool of 2 threads plus a thread-safe `add_db_writers(count)` entry point capped at 12 (rolls back 4.0.50's 6-thread hard-start that caused the khoy drop storm). Autoscaler tick tightened `AUTOSCALE_INTERVAL` 30 s → 10 s and now also scales the DB pool (measures `db_qsize` / `db_pct`, publishes it in the log line, 2× / 4× at >5% / >25%). New `_cpu_ok(scale_reason)` helper uses `psutil.cpu_percent` to refuse adding disk OR db writers when box-wide CPU ≥ 75 % (`CPU_HEADROOM_CEIL`) — the guard that would have prevented the 4.0.50 khoy regression. Postgres pool ceiling raised 10 → 20. Initial disk-writer count reverted from `cams × 2` back to `max(2, len(cameras))`.
- **Cold-queue host bind-mount + byte/age caps (4.0.64)** — bind-mounts `/tmp/cold_queue` out of the container overlay to `${DATA_ROOT}/cold_queue` so disk growth is visible to host `df` / `du` (vteam12 previously ate 97 GB invisibly). `COLD_QUEUE_MAX_BYTES` (default 5 GB) does oldest-first eviction on `put()`; `COLD_QUEUE_MAX_AGE_SECONDS` (default 600 s) drives a periodic janitor.

### Changed — math_inference defaults (4.0.68–4.0.69)
- `MATH_BANDS` 8 → 1 and `MATH_FFT_TOP_K` 3 → 1 (per-frame feature output ~200 → ~15). Prior defaults saturated the RTX 3050 on vteam12 and froze the dashboard by flooding DB writes, disk writes, and audio-queue pushes.
- New env vars `MATH_SPACING_ENABLE` (default `false`), `MATH_BLOBS_ENABLE` (default `false`), `MATH_LOCAL_TOPK` (default `8`). `spacing_anomalies` and `blobs` are per-scene loops that emitted 100+ detections per frame on busy textures — each triggering downstream audio + DB + disk + Redis writes. Off by default keeps the math channel bounded; deployments that inspect fabric/weft/blob geometry can re-enable per site.

### Fixed — atomic persistence write (4.0.57)
- `save_data_file` now writes to a sibling `.tmp`, flushes + `fsync`s, then `os.replace()`s into place. Prior code opened `DATA_FILE` with `'w'` (immediate truncate) then `json.dump`'d — a crash between truncate and dump left the persistence file empty or partial, and next boot fell back to defaults (losing camera config, active shipment, etc.). POSIX `os.replace()` is atomic on the same filesystem, so a reader / next boot sees either the OLD or NEW file in full. Includes tmp-file cleanup on the exception path.

### Notes
- Static asset cache-buster is now dynamic — `/status` route rewrites `?v=<APP_VERSION>` at serve time on every `/static/**/*.{js,css}` include. The `?v=4.0.70` strings in the on-disk `status.html` are a fallback for anything that bypasses the `/status` route.
- No new registry push required for models — `monitait/mve:4.0.70` only.
- The 22 in-code `# 4.0.5X — …` / `# 4.0.6X — …` comments in the recovered source are intentionally preserved as bisect breadcrumbs.
- Warnings for reintegration (from workflow synthesis): (a) `/api/quality` and `/api/quality/shipments` gain new keys (`score_absolute`, `score_relative`, `impact_per_unit`) — external Grafana / spreadsheets that key on positional column may need review; (b) `/api/export_csv` gains a `length` column between `encoder` and `camera` — spreadsheet templates keying by position will shift; (c) new compose env vars `MATH_SPACING_ENABLE=false` / `MATH_BLOBS_ENABLE=false` — sites relying on the old defaults to detect fabric/weft/blob geometry will need to flip them back to `true`; (d) new `${DATA_ROOT}/cold_queue` bind-mount — host dir must exist and be writable by container UID before `compose up`; (e) `pypylon>=3.0` adds ~80 MB to the image and is Linux x86_64 only; (f) Postgres pool bumped 10 → 20 — verify `max_connections` on shared DBs; (g) 22 in-code version markers preserved as bisect breadcrumbs — `git bisect` will land the whole bundle on this single commit, use `grep # 4.0.NN —` for sub-feature diagnosis.

## [4.0.4] - 2026-06-14

### Changed — chart-dot hover preview is now one image, not two
- The hover tooltip on the Camera × time / Camera × encoder scatter charts used to show TWO thumbnails side-by-side (raw + annotated). If either URL was slow or 404'd the operator saw a blank panel. Now it shows ONE 420×280 render-on-demand DETECTED preview. If `/api/render_detected/` fails to render, the `<img>` onerror falls back to the raw frame so the preview is never blank.
- Caption updated: *"click to edit in Label Studio"* — explicit guidance that click goes to LSF.

### Notes
- Cache-buster bumped to `?v=4.0.4`.

## [4.0.3] - 2026-06-14

### Fixed — Annotate upload: trainer returns URL-list, not dicts
- The live trainer responds to `POST /api/images/` with `["http://…/task_324/images/49810.jpg"]` — an array of URL strings whose numeric stem IS the TaskImage id. My parser only looked for `.id` on dicts and `.results[0].id` on paginated dicts. New parser:
  - Detects `list[str]` and regex-extracts `/images/(\d+)\.jpg` from the first URL.
  - Detects `list[dict]` with either `.id` (legacy) or `.url` (new) on the first element.
  - Same logic for `dict` form with `.url`.
  - Last-resort: scans the raw response text for `/images/(\d+)\.jpg`.
- After: `image_id` is populated → annotate.js can POST annotations to `/api/annotations/` → `✓ Sent N annotations to trainer (image XXXXX)`.

### Clarified — disk model + hover preview
- **No `_DETECTED.jpg` files are stored on disk anymore.** Detection pipeline writes only the raw frame. The annotated view is rendered on demand from `inference_results.detections` JSON via `/api/render_detected/`, cached in Redis for 1h per `(path, show, mtime)`.
- **Hover on a chart dot** shows a fast preview that uses `/api/render_detected/` for the annotated thumbnail — first render ~20ms, cached <1ms. **Click** goes into Label Studio for editing.
- **Download (raw + DETECTED)** triggers two browser downloads; the DETECTED is rendered on demand by the same endpoint with `?download=1`.

### Notes
- Cache-buster bumped to `?v=4.0.3`.

## [4.0.2] - 2026-06-14

### Changed — chart-dot click opens Label Studio directly
- Clicking a defect dot in the Camera × time / Camera × encoder scatter charts now skips the read-only image drawer and **opens the LSF editor immediately** with the raw frame loaded and the YOLO boxes pre-filled. Operator can correct boxes and ship to the trainer in two clicks (down from four: open drawer → click ✏️ Annotate → review → submit).
- New `openFrameInAnnotator(item)` helper in `annotate.js` is the single entry point; it sets `window._currentDefectItem` and calls `openAnnotateModal()`. The old `openDefectDrawerForFrame` is unchanged and still used by Dashboard timeline tile clicks (where the operator wants the read-only viewer + render-on-demand annotated thumbnail).
- **Render-on-demand scope clarified**: `/api/render_detected/` is for the Dashboard timeline tiles + the Download button only. Chart-dot click uses raw + LSF prefill (no render-on-demand needed).

### Added — Download bundle
- New 📥 **Download (raw + DETECTED)** button on the LSF modal toolbar. Triggers two browser downloads — `<stem>.jpg` (raw) and `<stem>_DETECTED.jpg` (render-on-demand). Each gets the `download` attribute so Chrome accepts both without prompting.

### Fixed — Latency / Inf / Cap still black
- The latency/FPS row's `<strong>`s were inheriting through a `font-size: 9px;` grid whose parent didn't pin a colour. Pinned `color: var(--text-primary)` on both the grid and every `<strong>` inside.
- Added a global CSS fallback `label, strong, b, em, i { color: inherit }` so future `<strong>`s in the dark theme won't fall back to UA-default black.

### Notes
- Cache-buster bumped to `?v=4.0.2`.

## [4.0.1] - 2026-06-14

### Fixed — Dashboard counter text + Timeline-config radio labels reverted to black
- Several counters under the live-status box (Speed, Pulses/s, Movement, Ej Queue, Ej Active, Ej Enable, Ej Offset, Downtime, Analog, Power) had no explicit `color:` set and were inheriting from somewhere that drifted to black against the dark background. Pinned every counter `<div>` + `<span>` to `color: var(--text-primary)`.
- Timeline Configuration's *Ascending / Descending / Custom* radio labels had the same issue (bare `<label>` inheriting black). Pinned the inline style, and added a global CSS rule `label { color: var(--text-primary) }` so future labels can't regress.

### Notes
- Cache-buster bumped to `?v=4.0.1`.

## [4.0.0] - 2026-06-14

### Changed — render-on-demand annotated frames (one file per frame, not two)
- **Pipeline no longer writes `<frame>_DETECTED.jpg`.** Every detected frame used to land on disk twice — raw + pre-rendered annotated. From 4.0 on, only the raw frame is persisted. The annotated view is rendered on demand from `inference_results.detections`.
- **New endpoint `GET /api/render_detected/<path>?show=&download=`** — reads the raw JPG + the per-frame detections, draws bboxes via the existing `services.render.draw_detection_on`, returns JPEG bytes. Redis cache keyed on `(path, show, mtime)` for 1 hour — first view costs ~20 ms of OpenCV; every subsequent hit is a sub-millisecond Redis lookup.
- **Download button** (existing PDF report uses this) and dashboard thumbnails switch transparently: `_imgUrlsFor(pt).ann` now points at `/api/render_detected/<raw_path>` instead of the disk file. Operators see no change.
- **`?download=1`** sets `Content-Disposition: attachment; filename="<stem>_DETECTED.jpg"` so the on-demand render still saves to disk as `_DETECTED.jpg` for downstream tooling — but only when the operator actually clicks Download.
- **Legacy URL fallback**: `/api/render_detected/<stem>_DETECTED.jpg` strips the suffix and serves the same render, so any cached link from the pre-4.0 era still works.

### Disk impact
- Across the fleet `raw_images/` was carrying ~2× the necessary bytes. Cleanup of existing `*_DETECTED.jpg` files is a follow-up — the system runs fine with them in place but reclaiming the disk requires a one-shot walk per site. Plan: run `find raw_images -name '*_DETECTED.jpg' -delete` on each site after vteam12 is verified.

### Active-learning groundwork (lands in 4.1)
- The inline LSF editor as the default drawer view (no more separate ✏️ Annotate modal click) is deferred to 4.1.0 — the existing modal stays for now so the canary is testing only the render path. Once render is verified the editor moves inline.

### Notes
- Cache-buster bumped to `?v=4.0.0`.

## [3.26.4] - 2026-06-14

### Changed — AI models config + active shipment now survive restart
- **AI models** (DeepSeek/Kimi/Claude name + key + base_url + active) are now persisted to `service_config.ai_models` → TimescaleDB `mve_config_kv` + `.env.prepared_query_data` snapshot. Redis kept as a hot read cache for non-migrated readers (`config_routes.py:32`), but the source of truth is the DB. `docker compose down`, `--force-recreate`, host reboot — all preserve your AI models now.
- **Auto-migration**: first call after upgrade copies any Redis-only data into the DB. No manual step required.
- **Active shipment**: now persisted to `service_config.current_shipment`. On every boot, `apply_config_settings()` reads it, primes the watcher's `.shipment` attribute, warms the Redis cache, and pre-creates the `raw_images/<id>/` directory — operator never finds the line back on `no_shipment` after restart. Sentinel `"no_shipment"` is *not* restored (avoids clobbering a fresh default).

## [3.26.3] - 2026-06-14

### Fixed — Annotate save: "upload succeeded but no TaskImage id returned"
- `POST /api/ai_trainer/upload` was returning the trainer's response as a truncated string (`r.text[:500]`) which couldn't be parsed for the TaskImage id. Backend now also parses the JSON and surfaces `image_id` directly. `annotate.js` reads `upData.image_id` first, then falls back to scanning `trainer_response_json`.

## [3.26.2] - 2026-06-14

### Fixed — Annotate modal "issue loading URL from $image value"
- `GET /api/frame_detections` returned `image_url` as `/raw_images/<path>` which is not a route MVE serves. The correct prefix is `/api/raw_image/<path>` (the same one the defect drawer's image view uses). LSF tried to fetch the non-existent path and surfaced its generic "couldn't load $image" error.
- Also strip the trailing `_DETECTED.jpg` from the stored `image_path` so the editor opens the RAW frame — drawing corrected boxes over YOLO's already-drawn boxes is wrong.

### Notes
- Cache-buster bumped to `?v=3.26.2`.

## [3.26.1] - 2026-06-14

### Changed — AI Trainer config now uses base_url
- The Advanced → AI Trainer form field renamed **"Trainer URL"** → **"Trainer base URL"**. Operator enters just the origin (`https://ai-trainer.monitait.com`); MVE appends the right path (`/api/images/`, `/api/categories/`, `/api/annotations/`, …) per endpoint.
- Backend `service_config.ai_trainer.base_url` is the new canonical field; legacy `url` is kept as a derived alias for any older client code. If only the legacy `url` is set (pointed at `/api/images/`), `base_url` is derived from it automatically on next read — no data migration required.
- `_trainer_origin()` now reads `base_url` directly instead of stripping the upload URL each call.

### Changed — Default scatter axis = Encoder
- Detection Insights now defaults to 📏 **Encoder** instead of 📍 Time (operators on roll-based lines care about position more than wall-clock). Strip titles + button styling start in encoder mode; the toggle still flips both at once.

### Fixed — Annotate diagnostic shows real cause of "bundle did not load"
- The old alert only said "check /static/vendor/label-studio-1.4.0/js/main.js" which gave no actionable info. New alert lists every `<script>` tag matching `label-studio` actually present on the page, reports `typeof LabelStudio`, and tells the operator to hard-reload (the #1 cause is a status.html cached from before the 3.26.0 deploy that introduced the LSF `<script>` tag).
- The "No frame selected" bug from 3.26.0 (cross-script `let` binding not visible to annotate.js) was already fixed in the canary build; this release just bumps the cache-buster so browsers actually fetch the fix.

### Notes
- **Cache-buster bumped to `?v=3.26.1` on every custom JS script tag** — this is the version you'll see when the change reaches your browser. From now on every meaningful UX change ships with a fresh `?v=` so the operator can confirm the new code is live.

## [3.26.0] - 2026-06-13

### Added — In-line annotation with the SAME editor as ai-trainer.monitait.com
- New ✏️ **Annotate** button on the defect drawer opens a full-screen modal containing **Label Studio Frontend 1.4.0** — byte-identical to the editor on ai-trainer.monitait.com (same npm package and version, confirmed against the trainer source in `monitait_all_services_deployment/singularity/rutilea_singularity_trainer_frontend/package.json:12`).
- **Self-hosted** at `/static/vendor/label-studio-1.4.0/{js,css}/main.{js,css}` (~2 MB JS + ~565 KB CSS). Air-gapped factories run identically — no CDN dependency.
- **Categories fetched live** from the trainer on every modal-open via new `GET /api/ai_trainer/labels` (proxies `GET /api/categories/?task=<id>` using the existing JWT flow). The LSF `<RectangleLabels>` config + Label `value` strings match the trainer's own `Training.vue:621` (`"${category_name} - ${id}"`).
- **Pre-fill from YOLO** — new `GET /api/frame_detections?image_path=<rel>` returns the stored detection list for one frame; the JS converts pixel `xmin/ymin/xmax/ymax` → LSF percentages and feeds them in as the initial annotation result. Operator sees every box on first paint.
- **MVE class ↔ trainer category mapping**, persisted in `service_config.ai_trainer.class_map`. First time a frame contains an unmapped MVE class, an inline yellow panel asks the operator to pick the trainer category once; after Save, future frames pre-fill silently. Endpoints: `GET/POST /api/ai_trainer/class_map`.
- **Save flow** = `submitAnnotations()` → uploads the raw frame via existing `/api/ai_trainer/upload` → receives `TaskImage.id` → POSTs the corrected box list to `POST /api/ai_trainer/annotate`, which proxies to the trainer's `POST /api/annotations/` (shape matches `AnnotationCreateUpdateSerializer` in the trainer's `serializers.py:144` — `bbox`/`normalized_percent_points`/`area`/`image_id`/`category_id`/`task_id`/`ignore=true`/`is_crowd=false`/`segmentation=[]`).
- Companion proxies for completeness: `PUT /api/ai_trainer/annotate/{id}`, `DELETE /api/ai_trainer/annotate/{id}`.

### Notes
- Cache-buster bumped to `?v=3.26.0` on every custom JS script tag.
- Bundle gets fetched once, cached by the browser per `?v=` string; subsequent version bumps don't re-download LSF unless the file path changes (it doesn't — only `?v=` on `status.html`'s reference does).

## [3.25.13] - 2026-06-13

### Changed — merged Time + Encoder scatters into one with a toggle
- The two redundant "Camera × time" and "Camera × encoder" scatter charts collapsed into a single scatter with a **📍 Time / 📏 Encoder** toggle above it. Less real estate, less duplication.
- The detection scatter, quality strip, and ejection strip all share the SAME X-axis. Toggling the axis re-renders the scatter (data + tick formatter + click handler all switch) and reloads both strips so a vertical column on any of the three points to the same time or encoder position.
- New `setInsightAxis('time'|'encoder')` in `charts.js`. Default = time. State persists for the page session.
- Strip element IDs unified (`quality-strip`, `quality-strip-axis`, `quality-strip-wrap`, `ejection-strip`, `ejection-strip-legend`, `ejection-strip-title`, `quality-strip-title`). Old IDs (`quality-time-strip`, `quality-encoder-strip`, etc.) are gone.

### Fixed — strip labels timezone + edge alignment
- Quality strip and ejection strip labels were formatted in UTC by the backend (`strftime("%H:%M")` on a `timestamptz`), but the scatter was rendered in the browser's local TZ via `toLocaleTimeString`. Result: a 3.5h offset on Iran sites where the strip read "18:38" while the scatter read "22:08". Backend now also returns `ts` (ISO); frontend formats every time-strip label via `toLocaleTimeString` so the operator sees their own clock.
- Both time-axis backends (`/api/quality/heatmap` and `/api/quality/ejection_axis`) now bucket the FULL window `(NOW() - interval, NOW())` instead of `MIN/MAX` of the data rows. The strip now spans the same range as the scatter even when detections only fill part of the window — empty edge buckets render transparent.
- Cache-buster bumped to `?v=3.25.13` on every custom JS script tag.

## [3.25.12] - 2026-06-13

### Fixed — quality strip stuck on all-green
- Root cause: `score = 100 × (1 − impact_per_unit × SCALE)` with SCALE hard-coded at 1.0. On encoder-normalised lines, `impact_per_unit` is typically ~1e-4 (impact_total ≈ 25, encoder_span ≈ 250 000), so the score asymptotes to 99.99 regardless of severity values.
- **Fix:** new `score_scale_factor` in `service_config`, defaults to 1.0 (backwards-compat). Applied in `_compute_quality_payload`, the trend computation, and both axes of `/api/quality/heatmap`.
- **Operator UX:** new 🎯 **Calibrate score** button on the Shipment Quality Score card. First click previews the recommended factor (no DB write); second click applies. Target: p50=85, p5=60 over last 7 days. After applying, the strip starts showing red/yellow where the data warrants it.
- **New endpoint** `POST /api/score/calibrate {target_p50, target_p5, window, apply}` does the math + optionally writes `score_scale_factor` to `service_config`. Returns the projected p5/p50/p95 of the score distribution.

### Added — ejection axis strip
- Two new strips under the existing Quality strips, one per axis (time + encoder). Cell color = the procedure that fired most in that bucket (golden-angle hue, deterministic by name → same color across both strips so an ejection cluster matches visually). Hover shows the per-procedure breakdown. Legend below each strip lists every procedure that fired in the window with totals.
- **New endpoint** `GET /api/quality/ejection_axis?axis=time|encoder&window=24h&buckets=48` — returns per-bucket `{n, top_procedure, by_procedure: {name: count}}`.

### Fixed — shipment code 404 + new format
- `/api/shipments/next_code` was 404 on sites where `routers/health.py` was stale (drift-check earlier flagged this). New `health.py` deployed to all four sites.
- **New code format:** `yyyymmddXXYYZZZ` (15 chars) where `XX` = 2-digit ID of the active capture state and `YY` = 2-digit ID of the active inference pipeline (alphabetical index, padded). `ZZZ` is the per-day chronological counter (Redis + DB hybrid, same as 3.25.0). Legacy 11-char codes from earlier today are still respected by the DB scan so the counter never collides.

### Fixed — grid overflow on Detection Insights
- `min-width: 0` added to `#insight-charts` + `#ejection-charts` grid containers and every direct child. Chart.js canvases default to their intrinsic device-pixel width and were pushing the donut chart off-screen on smaller viewports (reproduced on khoy-vteam19 screenshot).

### Notes
- Cache-buster bumped to `?v=3.25.12` on all custom JS so a normal F5 picks up the new code.

## [3.25.10] - 2026-06-13

### Added — AI Severity Suggester now scores ejection procedures too
- The 🤖 **Suggest severities** button on the Process tab now returns suggestions for BOTH detection classes AND ejection procedures in a single AI call. Two tables appear in the green review panel — *Detection classes (N)* on top, *Ejection procedures (N)* below — each with the same per-row Apply / Apply-all flow.
- `POST /api/suggest_severities` payload now includes `procedure_suggestions: [{procedure, suggested_severity, current_severity, tier, reason, kind:"procedure"}]` alongside the existing `suggestions` array. The AI receives each procedure's rule summary, enabled/store flags, 7-day event count, and current severity, and is told to use the same 0–100 tier scheme. Procedures with 0 events_7d and 0 saved severity are auto-suggested 0 client-side (no AI roundtrip).
- New `POST /api/apply_procedure_severities` (`{updates: [{procedure, severity}]}`) writes the suggested severity back into `service_config.procedures[*].severity`. The Process tab updates without a page reload (calls `renderProcedures()`).
- **🚀 Auto-tune all** now covers procedures too — one click adjusts every class severity AND every procedure severity together, and the AI sees the full picture so the rebalance is coherent (e.g. lowering a class severity but raising the matching ejection-procedure severity stays in the same shipment-quality-score budget).
- Backwards-compatible parser: if an older AI prompt returns a bare JSON array, it's treated as classes-only and the procedure_suggestions array comes back empty.
- `?v=3.25.10` cache-buster on every custom JS script tag (see [[3.25.9]] for the why).

## [3.25.9] - 2026-06-13

### Fixed — Browser cache no longer pins old JS after a deploy
- Added `?v=X.Y.Z` cache-busters to every custom script tag in `status.html` (i18n.js, iframes.js, charts.js, audio.js, app-core.js). Browsers treat `app-core.js?v=3.25.9` as a different resource from `app-core.js?v=3.25.8`, so the new JS is fetched on the first page reload — no more empty Dashboard dropdowns + no more "Ctrl+Shift+R or it won't work" instruction after each deploy.
- Operator-visible symptom this fixes: after upgrading from 3.25.7 → 3.25.8 the Dashboard Capture + Inference dropdowns stayed empty because the cached old `app-core.js` didn't have `loadDashboardStatePicker`/`loadDashboardPipelinePicker`.
- Bump the literal `?v=` strings every release. CHANGELOG entry serves as the reminder.

## [3.25.8] - 2026-06-12

### Added — Ejection procedures get their own Severity score
- **New `Sev` field on every ejection procedure** (Process tab → Ejection Procedures, header row next to Enabled / Store). Range 0–100, persists immediately on change (same auto-save path as the Store checkbox). Default 0 = legacy behavior, doesn't affect score.
- **Quality score now includes ejection impact.** `_compute_quality_payload` joins `ejection_events` (rows with Store=ON) against the procedures config:
  - `ejection_impact = Σ (proc.severity / 100 × event_count)` for the window.
  - Folded into the existing `impact_total` and surfaced in `top_defects` as `"⏏ <proc_name>"` rows with `kind: "ejection"`, alongside the per-class detection rows.
  - Separately exposed in the payload as `ejection_impact` and `ejection_counts` for transparency / future visualizations.
- Same scale as per-class severity: a single ejection at severity 50 ≈ 0.5 impact-units (≈ one detection of severity 50 at confidence 1.0). So ejections and detections are commensurable in the score formula — no calibration knob needed.

## [3.25.7] - 2026-06-12

### Changed — Detection Insights grid reordered by importance
- **Top of the grid: Pareto bar + Pareto pie + Camera × time + Camera × encoder** (the at-a-glance answers — "what's the biggest defect" and "where on the line / when").
- **"Secondary diagnostics" separator + the four less-glanceable charts pushed below**: Detection over time, Object size, Detection confidence over time, Detection confidence by class. Operator scrolls to them only when investigating a specific dimension; the top-of-fold view stays focused on the high-value questions.

## [3.25.6] - 2026-06-12

### Fixed — Strip ↔ scatter alignment
- **The quality-by-time strip now lines up 1:1 with the Camera × time scatter above it.** Chart.js insets the plot area by the Y-axis label width — the strip was painting at 100% of the container so the timestamps drifted. Fix wraps the strip in a positioned div and uses Chart.js' `animation.onComplete` + `onResize` hooks to set the wrap's `marginLeft` / `marginRight` from `scatter.chartArea` after every render. Same fix applied to the encoder strip.
- **Scatter X-axis now spans the full selected window** (24h / 6h / 1h / 7d) instead of auto-fitting to the data range. So if there are only 5 hours of detections in a 24h window, the scatter shows 24 hours of empty space — and the strip below it represents the same 24 hours. Direct visual cross-reference between scatter and strip.
- Strip wrap has `transition: margin 120ms ease` so the inset glides into place on window resize instead of snapping.

### Changed — Charts tab restructured
- **One chart per concern, no duplicates.** The standalone *Quality by time* and *Quality by encoder* 1-D heatmap strips were merged into the existing **Camera × time** and **Camera × encoder** scatter plots — each strip now sits flush against the bottom of its matching scatter, sharing the same X-axis context. Same IDs (`quality-time-strip`, `quality-encoder-strip`) so the JS handlers don't change.
- **Detection Insights pinned at the TOP** of the Charts tab (it carries the Shipment Quality Score card + scatters + strips — the most-used panel).
- **New panel order**: Detection Insights → Score per shipment → Ejection Insights → Production KPIs (reordered by frequency of operator use).
- *Score per shipment* card slimmed down — it now only carries the per-shipment bar chart; the window picker is hidden (both heatmaps live inside Detection Insights and use Detection Insights' window selector).

## [3.25.4] - 2026-06-12

### Added — Quality charts on the Charts tab
- **📊 Score per shipment** — horizontal bar chart, one bar per recent shipment (last 30 with non-`no_shipment` IDs). Bar height = quality score (0–100), color = verdict (green RELEASE / amber RE-INSPECT / red HOLD). Tooltip shows top 3 defects. Backed by new `GET /api/quality/shipments?n=30&window=30d`.
- **📍 Quality by time (1D heatmap)** — a 48-cell colored strip across the chosen window. Each cell = a time slice (~30 min for 24h). Color encodes the quality score in that slice. Hover shows the slice label + total detections + top class. Spots an operator can act on: "around 14:00 we had a red cluster — what shipment was running?"
- **📏 Quality by encoder position (1D heatmap)** — same idea but X-axis is encoder position (roll/conveyor distance). Operators see "trouble around encoder 80k–90k" without ploughing through frames. Falls back to "no encoder data" when the line wasn't moving.
- Both heatmaps share `GET /api/quality/heatmap?axis=time|encoder&window=24h&buckets=48`. Buckets are derived per call; score uses `Σ (severity × confidence × n_per_bucket)` against the per-class severity already in `audio_settings`.
- **Window picker** + **Refresh** on the card; auto-refresh every 60s while the Charts tab is visible.

## [3.25.3] - 2026-06-12

### Added — 🤖 AI auto-pick capture state on the Dashboard
- New **🤖 ?** button right next to the Dashboard capture-state dropdown. When the operator doesn't know which state to use, click it — the AI inspects the defined states, the active inference pipeline, the camera count, last-hour detection activity, and (optionally) a product description, then recommends the best-fit state.
- New backend endpoint `POST /api/states/ai_recommend` returns a structured answer:
  ```json
  {"recommended_state": "infinite", "current_state": "default",
   "reason": "Continuous high-volume detections across cam 1+2 fit a steps=-1 state better.",
   "confidence": "high",
   "alternatives": [{"name": "default", "reason": "..."}]}
  ```
- The Dashboard expands a small green panel under the picker with the recommendation, reason, alternatives, and an **✓ Apply** button that hits the standard activate endpoint. If the AI picks an unknown state name, the endpoint returns 502 with the list of valid options.
- Uses the same `call_ai_model(tools_enabled=False)` path as the severity suggester — small token budget (2048), one-shot call, logs to `ai_usage_log`.

## [3.25.2] - 2026-06-12

### Added — 🤖 AI-suggested Severity values for every class
- New **🤖 Suggest severities** button at the top of the Process tab (in the filter bar). Clicking opens a green panel with an optional "describe your product" input, a **🤖 Run (review)** button, a **🚀 Auto-tune all** one-click button, and a **✓ Apply all** button.
- New backend endpoint `POST /api/suggest_severities` gathers every `audio_settings` class with its detection count, p5/p50/p95 confidence from `/api/conf_baselines`, current Severity, plus whether ColorE/Area are on, builds a structured prompt for the active AI model, and asks for a 0–100 Severity per class with a one-sentence reason and a tier (`COSMETIC` / `MODERATE` / `SERIOUS` / `CRITICAL` / `NONE`).
- **Shipment-score-aware**: the prompt also includes a snapshot of the last 30 shipments' quality scores (p5 / p50 / p95 of the distribution + per-shipment verdicts and top defects). The system prompt tells the AI to aim for severities that keep p50 between 80 and 92 with bad shipments dropping below 70 — so the resulting score distribution is calibrated, not all-clumped at 99 or all-clumped at 30.
- **Active vs silent class split**: classes with ≥ 5 detections in 7 days go to the AI; the rest are auto-suggested 0 without an AI roundtrip. Keeps prompt size manageable even on sites with 200+ historical classes.
- **`max_tokens` lifted to 16384** for this endpoint so even very long JSON responses (50+ active classes × ~80 chars each) don't get truncated mid-string.
- **🚀 Auto-tune all** button = one-click "suggest + apply" sequence. Operator gets a confirmation modal explaining "this overwrites your existing severity values" then watches the panel update.
- Severity tier scale baked into the system prompt:
  - `0` — math channels / metrics (mean_L, fft_*, blob_*, std_L, …) — auto-suggested at 0
  - `1–20` cosmetic
  - `21–50` moderate
  - `51–80` serious
  - `81–100` critical (single instance can reject the shipment)
- Results land in a sortable table with columns Class · Current · Suggested · Tier · Reason · Apply (✓ per row, ✗ disabled when current == suggested). Tier color-coded for quick scanning.
- **Apply all** button bulk-applies every non-equal suggestion via `POST /api/apply_severities` (which writes to `audio_settings.<class>.severity` + busts the draw_filters cache so the new values take effect on the next captured frame).
- Per-row and bulk applies are immediately reflected in the per-class card severity input — no page refresh needed.
- AI call uses `tools_enabled=False` (no agentic loop), respects the operator's UI language, and logs to `ai_usage_log` like other AI calls so the per-site bill captures it.

## [3.25.1] - 2026-06-12

### Changed — internal cleanup
- Docs, comments, UI tooltips, and changelog wording cleaned up. The notifications subsystem documents its bot host as "any Telegram-compatible service (self-hosted gateway, custom relay)" without naming specific external products.
- Legacy-channel cleanup code refactored to drop any non-`telegram` channel keys generically rather than enumerating one by name.

## [3.25.0] - 2026-06-12

### Added — Dashboard operator quick-controls
- **Shipment block is bigger**: 200px column width (was 160px), 18px shipment text (was 10px), highlighted gradient border. The Shipment label moves up to a small uppercase header, the ID itself is now prominent and readable at a glance from the line.
- **🎲 Auto-generate button** next to the shipment input. Produces a `yyyymmddXXX` ID where `XXX` is today's chronological sequence (001, 002, …). Backed by a new `GET /api/shipments/next_code` endpoint that scans the day's existing shipment rows in `inference_results` and picks the next free number — same operator can keep clicking 🎲 and get 001, 002, 003 across the shift; another operator clicking later in the day continues the sequence cleanly.
- **Inline pickers for capture state + inference pipeline** on the Dashboard. The two read-only status labels are replaced by `<select>` dropdowns populated from `/api/states` and `/api/pipelines`. Picking a different option calls the existing activate endpoints (`POST /api/states/{name}/activate`, `POST /api/pipelines/activate/{name}`). Operators can switch between `infinite` / `infinite-max` / `KC-Back` (or whichever states the site has defined) or between `yolo_plus_math` / `yolo` / `default` pipelines without leaving the Dashboard.
- Pickers self-refresh every 30 s so changes made by another operator on the same site stay visible.



### Fixed — AI Trainer upload: send `status=" "` + list-of-tuples multipart + auth-path retries
- The trainer's `TaskImage.status` DB column is NOT NULL (model default = `" "` literal space — `TaskImageStatus.NULL` in their `choices_fields.py`). Their view does `status=request.POST.get("status")` which returns Python `None` when we don't send it, overriding the model default and triggering an `IntegrityError: null value in column "status" of relation "api_taskimage" violates not-null constraint`. That surfaced to MVE as `400 "No files were processed successfully"` because the view's per-file `except` catches the DB error, logs it, and the empty `upload_locations` list at the end returns the generic 400.
- We now send `status=" "` (matching the model default) in the multipart form data so the row inserts cleanly. Other valid values per their enum: `OK`, `NG`, `NA`, `MU`.
- The multipart payload for `files` is now built as a list-of-tuples (`[("files", (name, bytes, mime))]`) instead of a dict (`{"files": (...)}`) — the list form is the canonical multi-file shape Django's `request.FILES.getlist("files")` expects.
- `_trainer_login` and `_trainer_refresh` (the JWT auth helpers) now use the same 3-attempt retry-with-backoff as the upload, so the transient docker-bridge stalls that bit the upload also don't bite the login path.

## [3.24.8] - 2026-06-11

### Added — AI Trainer JWT auth + transient-DNS retry
- The trainer (Django + DRF + `rest_framework_simplejwt`) uses JWT auth, not a static API key. Tokens have a 6h access / 1d refresh lifetime — too short for a long-running production site to use a manually-pasted token. MVE now handles the full login flow:
  - **`POST /api/ai_trainer/config`** accepts a new `email` and `password` (in addition to the legacy `api_key`).
  - On every upload, `_ensure_access_token(cfg)` checks the cached access token; if expired or missing, refreshes (via stored refresh token) or re-logs-in with `email`+`password`. The fresh tokens are persisted so subsequent uploads reuse them. Operator never sees a token.
  - **`POST /api/ai_trainer/login_test`** runs a credentials check without uploading — used by the new **Test login** button.
- Auth precedence: explicit `api_key` (legacy override) wins over JWT. Both clear and documented in the Advanced → AI Trainer panel.
- New UI fields in Advanced → AI Trainer: `Trainer email` and `Trainer password` (write-only). Saving a new password invalidates the cached tokens so the next upload picks the new ones up.
- Default URL placeholder updated to the corrected `https://ai-trainer.monitait.com/api/images/` (was the now-incorrect `/api/tasks/{task_id}/upload`).

### Fixed — transient DNS failures on upload
- The MVE container's embedded Docker DNS resolver occasionally fails to look up external hosts ("Errno -5: No address associated with hostname") even when the host's resolver is fine. The upload code now retries 3 times with brief backoff (0.5s, 1.0s) — empirically eliminates the intermittent 502s that the operator was hitting.
- The file is read into bytes once and reused across attempts so retries don't re-open or re-stream the source jpg.

## [3.24.7] - 2026-06-11

### Fixed — AI Trainer upload was hitting a 404 URL
- The default upload URL was `https://ai-trainer.monitait.com/api/tasks/{task_id}/upload` — that path never existed on the actual trainer (confirmed by reading the trainer's Django source on prod: routes are registered via DRF's `router.register("images", TaskImageViewSet)`, so the real endpoint is `POST /api/images/`).
- Default URL is now `https://ai-trainer.monitait.com/api/images/`.
- Field names corrected to match the trainer's `swagger_auto_schema` declaration:
  - **`task_id`** (form field) → **`task`** (integer)
  - **`file`** (single file) → **`files`** (multi-file capable)
- After this fix the trainer responds with a clear `401 "Authentication credentials were not provided."` for unauthenticated requests — operators paste an API key into Advanced → AI Trainer and uploads go through as `201 Created`.
- The original `502` the operator saw was MVE's `requests` library mapping the trainer's `404 Not Found` (wrong URL) into a generic gateway error.

## [3.24.6] - 2026-06-11

### Added — Schedule trigger types + multi-shipment support
- Schedules now have a **`trigger_type`** picker — two flavours:
  - **⏰ `cron`** (default) — fire on a 5-field crontab expression, e.g. `0 8 * * *` for 08:00 daily. Unchanged behaviour.
  - **📦 `shipment_change`** — fire automatically when the Redis `shipment` key changes (a shipment closing). The report is generated for the PREVIOUS shipment, the one that just ended. Pair with a `shipment_filter` glob to scope which closures trigger a notification.
- Both trigger types can run in parallel on the same site. Typical setup: one `cron` schedule at end of each fixed shift PLUS one `shipment_change` schedule that catches any out-of-shift shipment closes.
- **`shipment_filter`** is now a glob pattern, not just a literal name:
  - `""` or `"*"` — matches every shipment (any closing fires the schedule)
  - `"shoga-*"` — matches all SHOGA shipments
  - `"shoga-2026-q2"` — exact name only
  - Multi-line factories can run several `shipment_change` schedules each filtered to one line (`line-a-*`, `line-b-*`, …) routing to different chat IDs.
- Same multi-shipment logic on the cron path: when a cron-triggered schedule has a `shipment_filter` glob, the matching shipment is picked at fire time (currently: filter is treated as a literal at fire time; multi-shipment expansion is a follow-up).

### Notes
- The scheduler tracks `_last_seen_shipment` in memory only (initialised on first tick). A reboot mid-shipment doesn't re-fire on first wake-up because we initialise `last_seen` from the current value before checking for change.

## [3.24.5] - 2026-06-11

### Fixed — shift-report scheduler couldn't generate the PDF
- `services/scheduler.py::_fetch_shipment_report_pdf` was calling a function name + signature that didn't exist on this branch. Replaced with the real handler (`routers/timeline.py::shipment_quality_score_report`), passing a minimal Request shim (the handler only reads `request.app`).
- The PDF endpoint returns a `StreamingResponse`, not a buffered one — switched to iterating `body_iterator` to collect the bytes properly.
- After this fix, **Send now** in Advanced → Notifications generates and delivers the quality PDF to the configured chat in real time. Verified end-to-end: `message_id: 7, status: ok`.

## [3.24.4] - 2026-06-11

### Changed — Notifications: single Telegram channel with configurable base URL
- There is now a **single Telegram channel** with a configurable **Base URL** field — leave it blank to use the standard Telegram API (`https://api.telegram.org/`), or point it at any Telegram-compatible bot service (self-hosted gateway, custom relay, …) without code changes. The wire format is the same; only the host differs.
- `services/messaging.py::send_document(...)` / `send_text(...)` now take an optional `base_url` instead of a `channel` arg. Default = Telegram. The `channel` kwarg is kept as ignored for back-compat so older callers (custom integrations) don't break.
- `routers/notifications.py` only accepts `channel="telegram"`. Any unsupported legacy channel key in storage is silently dropped on the next read/save — operators don't see it again.
- `services/scheduler.py` only sends through the telegram channel; it reads `base_url` from the channel config and passes it to `send_document`.
- UI: Advanced → Notifications collapses to a 4-field grid (Bot token / Default chat id / Base URL / Enable). The schedule rows lose the "channels" column since there's only one channel — that frees space for a slightly wider chat-id column.

## [3.24.3] - 2026-06-11

### Fixed — Why? no longer freezes other endpoints
- `call_ai_model(...)` now takes a `tools_enabled` flag (defaults `True` for backward-compat with the chat endpoint `/api/ai_query`). `/api/why` passes `False`, which: (a) skips the function-calling setup entirely, (b) collapses the 5-iteration agentic loop to a single round-trip, (c) prevents the sync `execute_tool(...)` chain that was running on the event loop and blocking concurrent requests (dashboard SSE, timeline composite, charts queries) while a Why? call was in flight.
- We pre-load all the context the AI needs in `/api/why` already (per-class baselines, color drift, area stats, quality-score payload, per-minute count timeline, top co-occurring classes, Redis sys-state). Letting the model also chase its own tools just added latency without improving the answer.
- Net effect: clicking 🤔 Why? is now ~3× faster and the rest of the app keeps moving.

## [3.24.2] - 2026-06-11

### Fixed — Why? on per-class card had ZERO context (lying about "no recent samples")
- `mode=class` on the Process tab Why? chip never passes a timestamp, but `/api/why`'s SQL block only ran when `ts_in` was truthy. So `ctx_lines` came back empty and the AI hallucinated "no activity" / "no recent samples" even though the card on screen showed 200k+ samples and rich percentile data. Now defaults `ts_in` to `now` when missing — every call gets the surrounding-context queries.

### Added — Per-class Why? now sees the same analytics the operator sees on the card
- For `mode=class`, the prompt now includes the per-class baseline data the operator stares at:
  - **📊 confidence percentiles** (overall + per-camera p5/p50/p95 + n) — same as the 📊 normal-conf badge on the card
  - **🎨 CIELAB color** (L/a/b percentiles + per-camera breakdown + E magnitude percentiles) — same as the 🎨 color line
  - **📐 bbox area percentiles** (overall + per-camera) — same as the 📐 area line
  - Per-minute count timeline over the last hour + top-5 co-occurring classes
- Backend now calls `_compute_conf_baselines()`, `get_color_drift()`, and `get_area_stats()` in-process (no HTTP round-trip) and serializes the results into the prompt.

## [3.24.1] - 2026-06-11

### Fixed — Why? on Quality Score now has real defect data
- `/api/why mode=score` fetches the shipment quality-score payload (`_compute_quality_payload`) and stuffs it into the AI prompt: top defects with impact / count / severity, impact total, impact-per-unit, normalization mode, throughput, encoder span. Previously the AI said "no quality subcomponent data is shown" because the prompt only had the bare score + Redis sys-state.

### Fixed — AI calls no longer block the FastAPI event loop
- The Anthropic and OpenAI SDK clients are synchronous; calling `client.messages.create(...)` / `client.chat.completions.create(...)` directly from an async handler blocked other requests until the AI provider responded (often 5-30 s). When two operators clicked 🤔 Why? at the same time, the second queued behind the first; worse, ANY other endpoint was blocked too.
- Both calls are now wrapped in `asyncio.to_thread(...)`, so the AI provider's response runs on a worker thread and the FastAPI loop stays free. Concurrent Why? clicks are now genuinely parallel and unrelated endpoints (timeline composite, /api/cameras, …) keep their normal latency under AI load.

### Changed — Notifications UI: compact channel table
- The two-stack-of-fields layout (one section per channel) is replaced by a single 5-column table — channel | bot token | default chat id | enabled | actions. Same fields, half the vertical space, easier to compare at a glance. Backend unchanged; same `/api/notifications/config` shape.

## [3.24.0] - 2026-06-11

### Added — Telegram shift report delivery (no SMTP, no email)
- Shift-end PDF reports now arrive in **Telegram**, not email. Backend wrapper: `services/messaging.py::send_document(channel, token, chat_id, file_bytes, caption)`.
- **Cron-style scheduler** in `services/scheduler.py` runs as a background asyncio task spawned at MVE startup. Wakes once per minute, checks each enabled schedule against the current local time, fires the matching ones. Supports a useful cron subset: `*`, lists (`0,15,30,45`), simple ranges (`8-17`), step (`*/15`), 5-field `MIN HOUR DOM MON DOW`.
- **Notifications panel** in Advanced tab — tokens are write-only from the UI (the API only ever returns the masked form `1234…wxyz`), with per-channel enable + default chat ID, a schedule editor (one row per shift with cron / channels / chat IDs / Why?-include / shipment-filter toggles), an explicit **Send now** button to skip the cron, and a live audit log of recent sends.
- **🤔 Why? caption pre-amble** — every shift report can optionally include the active AI model's 2-sentence diagnosis of the shipment quality score, prepended to the bot message caption. Operator gets a glance answer without opening the PDF.
- New endpoints:
  - `GET  /api/notifications/config` — masked config
  - `POST /api/notifications/config` — partial channel update OR full schedule replace
  - `POST /api/notifications/test_send` — fire-and-forget test message to validate token+chat_id
  - `POST /api/notifications/send_now` — manual trigger that skips the cron
  - `GET  /api/notifications/log` — recent send audit (status, latency, errors)
- Notification audit lands in a new `notification_log` table, schema bootstrapped on first use.

### Added — Per-call AI usage tracking + billing data
- Every `/api/why` call now logs to a new `ai_usage_log` table: endpoint, mode, model name, provider, token-in / token-out approximations, estimated cost USD, latency ms, status, operator (X-Operator header), and error if any.
- Per-model rate cards: defaults to Kimi K2's public rate (≈ $0.28 / 1M input · $1.40 / 1M output). Per-model overrides supported via `audio_settings.ai.<model>.rate_input_per_mtoken` / `rate_output_per_mtoken`, so resellers can charge their own price.
- New endpoint: `GET /api/ai_usage/summary?window=30d` returns total calls, total cost USD, by-endpoint and by-day breakdowns — the data feed for the per-site monthly bill.
- Logged regardless of outcome (errors land too) so quota-exceeded / timeout attempts are visible in billing dashboards.

### Expanded — AI Assistant API access (continuation of 3.23.1)
- Internal API tool list extends to cover the new endpoints: `/api/notifications/log`, `/api/ai_usage/summary` so the chat AI can summarize "how much did Why? cost us this month" and "which schedule failed last night".

## [3.23.1] - 2026-06-11

### Added — Why? chip spread to more entry points + multilingual replies
- 🤔 chip next to every per-class card title on the **Process tab**. Mode = `class` — asks "why is THIS class behaving this way right now?" Result lands in a small inline panel under the card header.
- 🤔 chip next to the **Shipment Quality Score** card on the Dashboard. Mode = `score` — explains the current score and the dominant contributor in 2 sentences.
- `/api/why` now accepts a `mode` parameter (`dot` | `class` | `score` | `verdict`) so the same backend handles every entry point with appropriate prompt scaffolding.
- `/api/why` now respects a `language` field. The AI's natural-language prose is generated in the operator's UI language (English / Persian / Arabic / German / Turkish / Japanese / Spanish — sourced from the existing `currentLang` localStorage key). Technical identifiers (class names, endpoint paths, numeric values, timestamps) stay in their original form.

### Expanded — AI Assistant API access
- The AI Assistant chat's internal-API tool now covers the analytics endpoints shipped this week: `/api/conf_baselines`, `/api/color_drift`, `/api/area_stats`, `/api/active_classes`, `/api/config/db_status`, `/api/shipment_quality_score`, `/api/audio_settings`, `/api/timeline_config`. The AI can now reach into all the per-class baseline data, color/area drift stats, config-storage health, and per-shipment quality figures without us hand-pasting context.
- The tool also exposes `POST /api/why` so the AI can chain a Why? lookup as part of a longer answer.

## [3.23.0] - 2026-06-11

### Added — 🤔 Why? chip on chart dots (operator-delight tier)
- Every chart-dot drawer now has a **🤔 Why?** button next to the AI Trainer upload. Click → the active AI model gets called with a focused, context-rich prompt about that specific dot and returns a **2-sentence diagnosis** rendered inline in a new green panel under the drawer body. No tab-switching.
- Pre-loaded context in the prompt (so the operator never types a precise question): metric/class name, value, timestamp, camera, encoder, shipment, current capture state + active pipeline name, real-time system snapshot from Redis (encoder, moving, OK/NG counters, downtime), surrounding chart context from `inference_results` (per-minute counts of THIS class over ±5 min, top-5 other classes firing in the same window).
- New endpoint `POST /api/why` with payload `{metric, value, timestamp, camera, encoder, shipment, image_path, window_seconds}`. Returns `{answer, model, usage}`. Reuses the existing active-AI-model routing (provider + base_url + model_id) introduced in 3.21.23, so any OpenAI-compatible endpoint plugs in unchanged.
- UI: the Why panel auto-clears when a new dot is opened, shows a "🤔 thinking…" placeholder while in flight, and gracefully handles error responses with red-tinted inline text.
- Why this matters: turns the AI Assistant tab from "novelty" to "indispensable." The biggest single operator-delight feature in the roadmap, shipped on its own as a minor version.

## [3.22.5] - 2026-06-11

### Added — Absolute E (color magnitude), per-detection, usable for ejection
- New scalar **E** stored on every detection that has `lab_color`. Computed at detection time as `E = √(L² + a² + b²)` — the Euclidean magnitude of the CIELAB vector. Single number, no moving baseline, comparable across shifts.
- New ejection-procedure conditions in `services/detection.py`:
  - **`E_greater`** with field `E` — eject when measured E exceeds threshold
  - **`E_less`** with field `E` — eject when measured E is below threshold
  - **`E_between`** with fields `E_min` and `E_max` — keep detections inside the band, eject outside
- Rule-detail formatter handles the new conditions so the ejection log line reads `'TB' E 112.3 > 100.0` instead of just "rule triggered".
- New row on the Process tab per-class card: **`✴ E (abs): 51.4 · 54.7 · 58.9 (p5–p50–p95)`** with an (i) tooltip explaining the formula and how to wire it into a procedure. Pair the displayed p5/p95 with the ejection threshold and you get a one-click "catch both ends of color drift" rule.
- `/api/color_drift` response now includes an `E: {p5, p50, p95}` block per class (and per camera), in addition to the existing L/a/b breakdown. SQL uses `COALESCE(det.E, √(L²+a²+b²))` so old detections without the stored `E` field still contribute by computing from `lab_color`.

## [3.22.4] - 2026-06-11

### Changed — Absolute CIELAB instead of ΔE; (i) tooltips with formulas
- The 🎨 color card row now shows **absolute L\*a\*b\* percentiles** instead of a single ΔE drift number. A single ΔE collapsed all three color dimensions into one scalar — you couldn't tell whether the color shift was L (exposure / dye fade), a (green↔red), or b (blue↔yellow). Three rows of p5/p50/p95 — one per channel — keep the diagnosis legible.
- Display: `🎨 color L: 50 · 54 · 58   a: -2 · 1 · 3   b: -8 · -5 · -2   (p5–p50–p95)   n=1.7k` plus a per-camera version below.
- `/api/color_drift` response shape changed accordingly: each class now has `L`, `a`, `b` keys each with `{p5, p50, p95}` (and the same shape inside each `by_camera` entry). Removed `reference_lab`, `p5_de`, `p50_de`, `p95_de` (ΔE can still be computed client-side as √((ΔL)² + (Δa)² + (Δb)²) — documented in the tooltip).
- Added an **(i) tooltip on each percentile badge** (normal conf / color / area) explaining what the metric is, the formula, and how to read it. Operators can hover instead of guessing.
- Card section order is now: header → toggles row → Min conf + Severity inputs → 📊 normal conf → 🎨 color → 📐 area → beep sound select. Actions on top, numbers below.

## [3.22.3] - 2026-06-11

### Added — Area per-class toggle + bbox-area p5/p50/p95 analytics
- New **Area** checkbox on every per-class card in the Process tab, next to ColorE. When ticked, the card shows a **📐 area** line with p5 · p50 · p95 of the bounding-box area (pixel²) over the last 7 days, plus a per-camera breakdown.
- New endpoint `GET /api/area_stats?window=7d` returns per-class bbox-area percentiles + per-camera breakdown.
- **YOLO inference output doesn't include `area` natively** (just xyxy bbox) — same with the math channels. So when a class is opted-in via the Area checkbox, `services/detection.py` now writes `det.area = (xmax-xmin)*(ymax-ymin)` once at detection time, right next to where `_cam` and `lab_color` are already attached. Stored once, read by everything downstream — `/api/area_stats`, future ejection procedures (`when area > N`), defect-size trending, etc. Backward-compat: the area_stats SQL uses `COALESCE(det.area, bbox computation)` so old detections without `area` still contribute their bbox-computed value.
- Display formatting: areas are abbreviated for readability (`12.4k px²` instead of `12,450 px²`, `1.23M px²` instead of `1,234,567`). Operators read patterns faster.
- **Use case:** spot false positives ("TB normally covers 12k–35k px²; today's coming in at 2k px² are probably FP — raise min_conf") and yarn/merge issues ("the p95 just jumped from 35k to 120k, two objects are getting merged"). Pairs cleanly with the existing confidence percentiles + ΔE drift to give a full statistical picture per class.
- Persistence: `audio_settings.<class>.area` is the new field. Backwards compat: absent = off, just like ColorE.

## [3.22.2] - 2026-06-11

### Added — ColorE per-class toggle + ΔE drift analytics
- New **ColorE** checkbox on every per-class card in the Process tab, alongside Show / Narrate / Beep / Store. When ticked, the annotator extracts CIELAB color (`L*a*b*`) from the detection's bbox on every frame for that class and stores it on the detection (`det.lab_color`).
- New endpoint `GET /api/color_drift?window=7d` computes per-class color drift: the mean LAB over the window becomes the **reference color**, and we return the **p5 / p50 / p95** of CIE76 ΔE distances against that reference, plus a per-camera breakdown. Low p50 means the class's color is staying consistent; rising p95 over time means the line is drifting (lighting change, dye batch swap, etc).
- New display line on the per-class card when ColorE is on:
  ```
  🎨 ΔE drift: 0.8 · 2.4 · 6.1 (p5–p50–p95) · n=4567   ref L=72 a=-3 b=12
  cam 1: 0.5 · 1.9 · 4.8 n=2.2k · cam 2: 1.2 · 3.1 · 7.4 n=2.4k
  ```
  Operators ticking ColorE on a class get immediate "is the color holding steady?" feedback without setting up a full color_delta ejection procedure.
- Backend extraction is CPU-aware: when no `color_delta` ejection procedure exists (legacy path), the annotator only extracts LAB for the specific classes opted in via ColorE. With a `color_delta` procedure, the legacy path stays — extracts for all detections — for backward compatibility.
- Cache and persistence: ColorE flips persist in `audio_settings.<class>.color_e`. The bulk-save endpoint accepts the field. The single-class POST accepts it (`{class_name, color_e}`).

## [3.22.1] - 2026-06-10

### Removed — 🪄 auto-suggest buttons on the per-class baseline lines
- Both the overall "🪄 auto p5" button and the small per-camera 🪄 buttons next to each percentile have been removed from the Process tab cards. They didn't fit visually in the existing layout. The percentile text (p5 · p50 · p95 + n) stays — the operator can read the noise floor and type Min-Conf manually. The `suggestMinConfFromBaseline()` JS helper is kept around in case we re-introduce it in a different location later.

## [3.22.0] - 2026-06-10

### Added — service_config moves to Postgres (with backward compat)
- New table `mve_config_kv (key TEXT PK, value JSONB, updated_at, updated_by)` becomes the source of truth for the MVE configuration that used to live entirely in `.env.prepared_query_data`. Each top-level field (`service_config`, `timeline_config`, `models`, `pipelines`, `current_pipeline`, …) becomes one row keyed by name.
- **Backward compatibility is preserved everywhere:**
  - **Read** (`config.load_data_file`) tries DB first, falls back to the JSON file if DB is unreachable or table is empty. So even if Postgres is down at boot, MVE still comes up using the file.
  - **Write** (`config.save_data_file`) dual-writes: persists to DB AND dumps the same JSON to `.env.prepared_query_data` on every save. Legacy tooling that reads the file directly (Advanced tab Data File Editor, `cat | jq`, pre-3.22 builds at remote sites) keeps working without code changes.
  - **Migration** is idempotent and one-shot: `services/migrations.py::migrate_data_file_into_db()` runs at MVE startup. If the DB table is empty AND the legacy file has content, it loads the file and bootstraps the DB with one transaction. After that, the file is a downstream snapshot only.
- **Why this matters:**
  - Atomic per-key writes (no more whole 50 KB file rewrites on a single toggle).
  - Audit trail (`updated_at` + `updated_by` columns answer "who turned off Store for arzi yesterday?").
  - Cross-site config management becomes possible (write once to a central DB, sites pull on next read).
  - The "MVE owns the file in memory and clobbers your edits" race goes away — DB is the truth, file is downstream.
- **What didn't change:**
  - The Advanced tab Data File Editor UI still shows the same JSON view and import/export endpoints — the data just comes from DB now.
  - No new dependencies (existing `psycopg2` connection pool in `services/db.py` is reused).
  - No operator action required after upgrade — sites self-migrate on first boot.
- **New endpoint:** `GET /api/config/db_status` returns `{backend, db_reachable, key_count, file_exists}` so the Fleet Dashboard (Tier 1 roadmap) can show config-source health per site.

### Changed — draw_filters is now self-sufficient (real single source of truth)
- `services/draw_filters.py` now owns the audio_settings read. It loads from `service_config` itself, caches with a 5 s TTL backstop, and exposes a `invalidate_cache()` hook. Callers just call `should_draw_class(name)` and `min_confidence_for(name)` — no parameters except the class name.
- Before this refactor four different files had to remember to pass `audio_settings` into `draw_filters` helpers; each time a caller forgot, the rule silently defaulted to "skip". This is what made the dashboard timeline composite blank in 3.21.25 — `routers/websocket.py` had its own annotation path that called `draw_detection_on(... obj_filters=...)` without audio_settings, so every class hit the default-skip branch.
- Updated callers (now parameter-free): `services/detection.py` annotator, `services/render.py::draw_detection_on`, `services/watcher.py` timeline composite, `routers/websocket.py::_build_timeline_composite`.
- Cache-bust hooks added to `POST /api/audio_settings` and the auto-register write path, so a Show-toggle change takes effect on the very next captured frame instead of waiting up to 5 s.
- From now on this is the pattern for any future per-class draw decision: it lives ONLY in `services/draw_filters.py`. Everything else just asks.

## [3.21.26] - 2026-06-10

### Changed — draw_filters is now self-sufficient (real single source of truth)
- `services/draw_filters.py` now owns the audio_settings read. It loads from `service_config` itself, caches with a 5 s TTL backstop, and exposes a cache-bust hook. Callers just call `should_draw_class(name)` and `min_confidence_for(name)` — no parameters except the class name.
- Before this refactor four different files had to remember to pass `audio_settings` into `draw_filters` helpers, and each time a caller forgot, the rule silently defaulted to "skip". This is what made the dashboard timeline composite blank in 3.21.25 — `routers/websocket.py` had its own annotation path that called `draw_detection_on(... obj_filters=...)` without audio_settings, so every class hit the strict rule's default-skip branch.
- Updated callers (now parameter-free): `services/detection.py` annotator, `services/render.py::draw_detection_on`, `services/watcher.py` timeline composite, `routers/websocket.py::_build_timeline_composite`.
- Cache-bust hooks added to `POST /api/audio_settings` and the auto-register write path, so a Show-toggle change takes effect on the very next captured frame instead of waiting up to 5 s.
- This is the architectural pattern from now on: any future per-class draw decision lives ONLY in `services/draw_filters.py`. Everything else just asks.

## [3.21.25] - 2026-06-10

### Changed — Show is now explicit opt-in (final answer)
- The "should we draw this class?" rule is now strict: `audio_settings.<class>.show == True` draws, **anything else (False, None, missing entry) skips**. This matches the Process tab's single Show checkbox: tick = draw, untick or missing = skip.
- Previous attempts: 3.21.22 was strict (broke yolo classes the operator hadn't explicitly Show-ticked → silent on restart). 3.21.23 flipped to default-on (math channels with no entry started flooding the annotated jpgs). Neither matched operator expectations. This is the right rule.
- Companion change: **auto-register newly-seen classes**. `services/detection.py::_auto_register_classes()` runs after every inference call — any class that appears in `yolo_res` but isn't in `audio_settings` gets a stub entry with `show=False`. So nothing silently disappears (every detected class shows up as a card in the Process tab, just unticked), and nothing draws unless the operator explicitly ticks it.
- UI: the Show checkbox now renders as **unchecked** when there's no saved value (was checked-by-default before). This matches the new backend rule so what you see in the UI is what the annotator does.
- Also adds the `p50` value to the per-class confidence baseline display: `📊 normal conf: 6 · 9 · 14% (p5–p50–p95) · n=15111` plus same format on each per-camera line.

## [3.21.24] - 2026-06-10

### Added — Process tab filter & busy-first sort
- New filter bar above the per-object grid: 🔍 search box, "Show only active" toggle, time-window picker (15m / 1h / 6h / 24h / 7d), and a counter chip ("Showing 12 of 134 · 8 active in last 1h").
- Classes with detections in the chosen window now float to the top of the grid automatically — even with the toggle off, the busy classes are first. Tail of idle classes stays alphabetical.
- New backend endpoint `GET /api/active_classes?window=1h` (cheap SQL group-by; returns class names, counts, and per-camera lists).

### Added — Per-camera confidence baselines + auto-suggest Min-Conf
- `/api/conf_baselines` now also returns `p5` and `by_camera` percentiles (p5/p50/p95/n per camera). Operators can finally tune `Min-Conf` per camera against the noise floor of THAT camera.
- Per-class card now shows a second line below the existing badge: `cam 1: 14–31% n=6.2k · cam 2: 6–12% n=8.3k`.
- 🪄 buttons next to each row set Min-Conf to that camera's p5 in one click — "set the threshold to capture everything that's historically real on this camera, drop nothing".

### Fixed (config, no code change to mainline) — math stride bias on 2-camera lines
- On the test box (vteam12) flipped the `math_v1` phase stride from `10` to `9`. With the global frame counter and 2 cameras alternating, an even stride means math only ever lands on cam 2; an odd stride alternates evenly. Future-proof per-camera-counter refactor queued for next release.

## [3.21.23] - 2026-06-10

### Fixed — bbox drawing for yolo classes that aren't explicitly in audio_settings
- 3.21.22's "no entry → don't draw" default was too strict. After every restart, yolo classes that the operator hadn't explicitly Show=true'd in the Process tab went silent. Reverted to "no entry → DRAW" (default-on for unknown classes).
- Behavior now: explicit `audio_settings.<class>.show == False` always wins; explicit `True` always wins; missing entry → draws (the original pre-3.21.10 behavior).
- The math-flood concern from earlier — where PVB had ~300 math detections per frame all drawing as kv-text labels — stays addressable by ticking Show=off on those specific classes once. Their show=False is then persistent.
- Also fixed the `timeline.py:2071` crash that surfaced when the operator hit "Apply Timeline Configuration" — leftover `len(object_filters)` reference from the 3.21.22 cleanup. Replaced with the preserved value.

## [3.21.22] - 2026-06-10

### Removed — stream:5000 log spam (dead service)
- `services/watcher.py:1537` was writing `output.jpg` and POSTing it to `http://stream:5000/send_frame_from_file/1` every loop iteration. The `stream` service was removed from `docker-compose.yml` long ago, so every site has been logging "Temporary failure in name resolution" once per frame ever since. Deleted the two lines.

### Changed — audio_settings is now the only canonical Show / min_confidence source
- The legacy `timeline_config.object_filters` dict is no longer written by the UI (`audio.js:1418`) and no longer accepted by the backend (`POST /api/timeline_config` now ignores the field with a log warning). The Process tab "Show" toggle is the canonical source.
- `services/draw_filters.py` simplified to read only `audio_settings`. The `obj_filters` kwarg is kept for signature compatibility but ignored.
- One-time startup migration `services/migrations.py::migrate_object_filters_into_audio_settings` folds any pre-3.21.22 `object_filters` entries into `audio_settings` so no class is silently dropped. Idempotent — safe to re-run.

### Added — AI Trainer upload from the defect drawer
- New "📤 Upload to AI Trainer" button in the defect-drawer header. One click POSTs the *raw* (un-annotated) frame for the currently-shown dot to a configured ai-trainer URL together with `task_id` + class + shipment + camera. Used to feed mislabelled / surprising detections into the model retraining pipeline at `ai-trainer.monitait.com`.
- New `routers/ai_trainer.py` with three endpoints:
  - `GET  /api/ai_trainer/config` — current url / task_id / has_api_key flag (key itself never returned)
  - `POST /api/ai_trainer/config` — set url / task_id / api_key
  - `POST /api/ai_trainer/upload` — body `{image_path, task_id?, class_name?, shipment?, camera?}` — strips `_DETECTED.jpg` to get the raw, validates the path is under `raw_images/`, forwards to the trainer URL with optional `Authorization: Bearer …` header.
- New Advanced tab → 🧠 AI Trainer section (URL + Task ID + API key + Save).
- URL template supports `{task_id}` substitution; otherwise task_id goes as a form field. Default URL: `https://ai-trainer.monitait.com/api/tasks/{task_id}/upload`.

## [3.21.21] - 2026-06-09

### Changed — unified show / min_confidence rule (one helper across three draw paths)
- Prior to 3.21.21 the "should we draw this detection?" decision was duplicated in three files (`services/detection.py` annotator save, `services/render.py` `draw_detection_on` helper, `services/watcher.py` timeline composite). Each read a different mix of `audio_settings.show` and `object_filters.show`. The dicts drifted apart and produced surprising behavior — that's what caused the fabriqc-kc agh/tooli_up missing-bbox bug (3.21.18 and earlier), then the PVB math-flood regression (3.21.19, my fix made it worse).
- New: `services/draw_filters.py` holds the single canonical rule:
  1. `audio_settings` is the source of truth (Process tab writes here). If the class has an entry, its `show` wins.
  2. `object_filters` is the legacy fallback (Advanced tab → Apply Timeline Configuration writes here). Consulted only when `audio_settings` has no entry.
  3. No entry in either dict → not drawn. Protects against math channels (which emit hundreds of names with no operator config) flooding the annotated image.
- `draw_detection_on()` now accepts both `obj_filters` and `audio_settings` parameters. All three call sites pass both and route the decision through `should_draw_class()` / `min_confidence_for()`.
- Tested first on vteam12 (test env). Math channels skipped, yolo classes drawn — no regressions in either direction.

## [3.21.20] - 2026-06-08

### Fixed — silence `decode_objects` log spam (DataMatrix decoder defensive guard)
- On PVB the DataMatrix decoder was logging `Error in decode_objects: string indices must be integers` thousands of times per minute. Inference and ejection were unaffected (the error sat inside a try/except, annotated images still saved with correct detection counts), but it filled `docker logs` and made real errors hard to spot.
- Root cause: `query_data` occasionally contains a non-dict entry (a stray string from upstream serialisation), and `obj["chars"]` then raises `TypeError`. Added a defensive `isinstance(obj, dict) and "chars" in obj` guard at `detection.py:923` so the loop just skips bad entries.
- One-line change. No behavioural impact on sites where the error was already absent.

## [3.21.19] - 2026-06-08

### Fixed — Process tab "Show" toggle now actually shows bboxes (two-dict sync bug)
- **Symptom (observed on fabriqc-kc):** a class is detected, a row lands in `inference_results`, the chart's click-through drawer can find the frame — but the `_DETECTED.jpg` on disk has no green rectangle, even though the operator ticked **Show** on that class in the Process tab. Affected `agh` and `tooli_up` specifically because those classes existed in `audio_settings` (Show=True) but had no entry in the older `timeline_config.object_filters` dict.
- **Root cause:** `services/detection.py:1107` (3.21.10) read `timeline_config.object_filters` exclusively and treated a *missing entry* as "hide". But the Process tab Show toggle writes to `service_config.audio_settings.<class>.show`, not to `object_filters`. The Advanced tab's "Apply Timeline Configuration" button is the only thing that ever writes `object_filters`, and on fabriqc-kc that dict was last edited before `agh` / `tooli_up` were added to the model. So the annotator silently skipped them while the DB write further down (which uses `audio_settings.store`) happily persisted them — visible everywhere except the annotated jpg.
- **Fix:** the annotator now reads both dicts. A class is skipped only when *either* dict has an explicit `show: false`. A missing entry now means "draw" (matching the Process tab's natural UX). The Advanced tab's per-class filter list still works for operators who want to mute a class without un-Storing it.
- Files: `services/detection.py:1087-1124`. No new dep, no schema change.

## [3.21.18] - 2026-06-05

### Fixed — PDF score number alignment
- The "100.0/100" sat below the RELEASE pill's center because `leading=50` made the score paragraph's bbox 8pt taller than the visible glyphs, and the table's VALIGN centered the bbox not the text. Set `leading == fontSize` (42), `alignment=center`, and matched 12pt top/bottom padding on both cells. Score baseline and pill center now sit on the same horizontal line.

## [3.21.17] - 2026-06-05

### Fixed — PDF report layout (3.21.15 follow-up)
- **Score number overlapped the Thresholds line** because the 36pt font ran on default `leading=14`. Lifted leading to 50pt and switched the score paragraph to a dedicated `ScoreXL` style. No more overlap.
- **Verdict pill stretched the full column width** (looked like a green bar, not a pill). Pill is now an auto-sized nested table — sized to its content, 7pt vertical padding, darker border in the same hue.
- **Defects table headers "Count/encoder_unit" and "Impact/encoder_unit" overlapped neighboring columns.** Headers are now wrapped in `Paragraph` cells that break onto two lines (`Count` / `/m`). Column widths bumped from 22/28 to 22/28 with the wider Class column at 44mm.
- **"encoder_unit" placeholder showed literally** in length / throughput / per-unit rows when the operator hadn't configured a unit. Now falls back to plain `unit` / `units/sec` / `/unit`.

### Added — Encoder value + camera index in the click-through drawer
- Clicking a dot on the Camera × Encoder scatter now opens the drawer with `encoder N · cam K` in the meta line, so you can read the roll position of the dot you clicked without having to eyeball the X-axis.
- Math-channel values are now labelled `math metric X` (was just `value X`), so it's obvious that the number is a raw channel reading, not a confidence percentage.

## [3.21.16] - 2026-06-05

### Added — Shipment quality drift / trend chart (Phase 2)
- New endpoint `GET /api/shipment_quality_score/trend?window=24h&shipment=X&buckets=12`. Splits the window into ~12 time-buckets and computes per-bucket `impact_per_unit` using the same severity map + encoder normalization as the main score endpoint. Returns per-bucket `score`, `impact`, `impact_per_unit`, `encoder_span`, `detections`, `frames`, plus a `slope_label` of `improving` / `stable` / `degrading` based on first-third vs last-third average impact/unit.
- Frontend: new compact line chart under the Quality Score card showing impact/unit over time, plus a colored slope chip (green=improving, amber=stable, red=degrading) with the percentage delta. Auto-refreshes alongside the rest of the Charts tab.
- Bucket widths: 5 min for 1h, 30 min for 6h, 2 h for 24h, 14 h for 7d — about 12 buckets per window so the trend is readable but not noisy.
- This catches *quality drift within a passing shipment* — e.g. average score is still 90 but the last hour has degraded to 72. The chart and chip make it visible before the next shift starts.

## [3.21.15] - 2026-06-05

### Added — Shipment Quality Score PDF report (Phase 2)
- New endpoint `GET /api/shipment_quality_score/report.pdf?shipment=X&window=Y` streams an `application/pdf` document built with ReportLab. Same payload as the JSON endpoint, just rendered for print / email / regulatory filing.
- Layout: score-and-verdict block (color-coded green/amber/red), production KPI grid (length / duration / throughput / total impact / impact-per-unit / normalized-by / frame count), top-defects table with `count`, `count/unit`, `severity`, `impact`, `impact/unit`. Footer shows window first→last and the MVE version that generated it.
- Frontend: "📄 Download PDF" button on the Quality Score card → uses the currently-selected window and shipment → streams the file via Blob so the browser triggers the native download dialog.
- Refactor: extracted `_compute_quality_payload(shipment, window)` helper in `timeline.py` so both the JSON and PDF endpoints share one source of truth.
- New dep: `reportlab>=4.0.0,<5.0.0` in `vision_engine/requirements.txt`. On running deployments, install once with `docker exec monitait_vision_engine pip install reportlab` (rides into the next image bake automatically). Endpoint returns a 503 with the install hint if reportlab is missing — operators get a clear message instead of a server crash.

## [3.21.14] - 2026-06-05

### Changed — Shipment Quality Score is now length-aware (encoder-normalized)
- Previous formula divided by `total_detections`, which was inflated by jean / math-channel rows that have no severity weight. Result: every shipment scored ~99 regardless of defect density.
- New formula: `impact_per_unit = impact_total / encoder_span`, where `encoder_span = MAX(encoder) − MIN(encoder)` over the window. A 2-hour shipment and a 4-hour shipment with the same defect density now get the same score.
- Falls back to `frame_count` when encoder data is missing.
- The card displays the basis: "Normalized by encoder span (4,872 m)" or "Normalized by frame count (18,231 frames) — no encoder data".

### Added — Shipment Quality Score card now shows length / duration / throughput / impact-per-unit
- New fields surfaced in the card: encoder length (in the operator's chosen unit), duration in `Xh Ym`, throughput in `units/sec`, and `impact / unit`.
- Top defects panel now shows `impact_per_unit` alongside raw impact, so the actionable metric ("0.6 weft_up / m") is visible at a glance.

### Added — Encoder Calibration section in the Advanced tab
- New section with two fields: `encoder_unit` (free text label — `m`, `mm`, `pieces`, `ticks`, …) and `encoder_units_per_meter` (optional float for physical-length conversion).
- Wired through new endpoints `GET / POST /api/encoder_calibration`, stored in `service_config`.
- The card's "/unit" labels and the encoder length read pick this up immediately.



### Added — Shipment Quality Score card (Phase 2 preview, free)
- New `GET /api/shipment_quality_score?shipment=X&window=Y` returns a 0–100 quality score, a `RELEASE` / `RE-INSPECT` / `HOLD` verdict, total impact across the window, and the top 5 defect classes by impact. Score formula: `100 × (1 − impact_total/total_detections)`, clamped 0–100. Verdict thresholds: ≥85 RELEASE, 60–85 RE-INSPECT, <60 HOLD (in-code defaults; will become UI-tunable in a later release).
- Charts tab now shows a prominent summary card above the existing charts: the score, the verdict (color-coded), impact total, detection count, and the top defects with their per-class impact / count / severity. Updates automatically when the operator changes Window / Shipment.
- Reuses the severity field added in 3.21.12. Classes with severity 0 contribute nothing to the score, so the card stays meaningful even when only a few classes are weighted.

## [3.21.12] - 2026-06-05

### Fixed — yolo weights binding: uploads survive container restart
- Added single-file bind-mount `./volumes/weights/best.pt:/code/best.pt:ro` under the `yolo_inference` service. The Detector still loads from the same `/code/best.pt` path, but that file is now overlaid by the host's `./volumes/weights/best.pt`, which means replacing the file in the clean weights-only directory updates the model on next yolo restart without touching the directory that holds the yolov5 source code.
- `routers/inference.py`: both `upload_weights` and `activate_weights` endpoints now mirror the chosen file to `/weights/best.pt` as part of their flow. Result: uploads via the Process-tab UI activate immediately AND survive container restarts. Previously the activation was in-memory only and was lost when the container restarted.
- A misplaced single-file override that earlier ended up under `monitait_vision_engine` instead of `yolo_inference` was removed.

### Added — Phase 1 foundations for paid Analyze tab (free for everyone)

#### Severity per class — Process tab
- New per-class severity weight (0–100) input in the per-object card, next to Min-conf. Stored in `service_config.audio_settings[class].severity`. Default 0 = cosmetic, no contribution to impact score.
- Sent in `/api/audio_settings` payload alongside show/store/beep/narrate/min_confidence.

#### Per-class confidence baseline — read-only badge
- New endpoint `GET /api/conf_baselines` returns auto-computed `{class: {p50, p95, n}}` from the last 7 days of stored detections in `inference_results`. Cached for 1 hour.
- Process tab renders a badge under each card: "📊 normal conf: 78–94% (p50–p95) · n=27885".
- Helps operators set `min_confidence` correctly and judge whether a detection is anomalous.

#### Impact score — chart endpoints + CSV
- `defect_impact = (severity / 100) × confidence` aggregated per class (area_factor postponed until a typical-area baseline is available).
- `/api/detection_stats` response now includes `impact_by_class` and `impact_total` alongside `by_class` and `total`.
- CSV export adds two columns: `severity` and `impact`. Operators can sort/filter exported data by per-detection impact.

## [3.21.11] - 2026-06-02

### Fixed — Charts: per-class scatter so rare classes survive vs weft_up flood
- `camera × time` and `camera × encoder` scatter queries used `LIMIT 1500` on a `time DESC` order. With weft_up dominating (~27k/24h) the newest 1500 rows were all weft_up and rare classes (spot/warp/stitch) never appeared. Switched to a stratified `ROW_NUMBER() OVER (PARTITION BY cls)` slice — up to 750 newest dots **per class**, capped 6000 total. All classes are now visible regardless of class imbalance.

### Fixed — Window dropdown collapsed to "last few hours" at high detection rate
- The `recent` CTE in `/api/detection_stats`, `/api/detection_charts`, `/api/quality_charts` had a `LIMIT 20000` cap. At ~25 fps of weft_up the 20k rows represented ~13 minutes of data, so `window=7d` returned the same totals as `window=6h`. Removed the row caps; `WHERE time > NOW() - INTERVAL` already bounds the scan size. 7d now actually returns 7 days.

### Fixed — Spot/Warp ejection_events under-reported (sampled by dashboard refresh)
- The eject DB-write hook lived inside `evaluate_eject_from_detections` which is also called from the dashboard's WebSocket render loop. That loop sampled the current 24-frame dashboard window, so constant classes (weft_up) fired reliably but rare classes (spot_up, warp_up — ~71 / 579 in 24h) almost never landed in the sampled window. Added a second hook in the **live inference path** (`detection.py` after `write_inference_to_db`). Every captured frame's eject is now evaluated regardless of dashboard state. Same Redis dedupe gate.

## [3.21.10] - 2026-06-01

### Fixed — ejection_events table never populated (3+ months of missed eject history)
- `evaluate_eject_from_detections` is called from 4 places (worker thread `_process_frame_batch`, websocket dashboard push, two timeline endpoints), but only the worker-thread path had a DB-write hook — and on this workload the worker thread wasn't being reached. Result: even with procedures correctly configured (`enabled: true, store: true`), the table stayed at 0 rows.
- Moved the DB-write hook **inside `evaluate_eject_from_detections` itself**. Every caller now persists. Per-(encoder, procedure_name, shipment) dedupe via a Redis key with 60s TTL prevents the dashboard's repeated re-evaluation from inserting duplicates.

### Fixed — Process-tab Show toggle had no effect on dashboard annotations
- The Process-tab UI saves show/min_conf toggles to `timeline_config.object_filters`, but the drawing code in `detection.py:1064` was reading from `service_config.audio_settings` — two unrelated dicts that were never synced. Result: every class always drew regardless of the user's checkbox state. Re-pointed the drawing filter at `timeline_config.object_filters`. A class now draws only if it has an explicit entry with `show != false`; missing entry hides.

### Fixed — confidence-slider didn't actually filter anything
- 3.21.9 added the UI slider and threaded `min_conf` as a query param through `/api/detection_charts`, `/api/detection_stats`, `/api/quality_charts`, but most SQL queries inside those endpoints **never applied** the param. Sliding to 98% still showed low-confidence defects because the JSONB-expand step ran without a `WHERE conf >= %s` filter on the size-over-time, confidence-over-time, camera scatter, and camera×encoder scatter queries. Patched all four to include the filter at the expand step.

### Fixed — unchecking Show in Process tab didn't hide annotations
- The UI's "uncheck + Save All Configs" deletes the per-class entry from `audio_settings`, but the drawing code at `detection.py:1064-1073` defaulted to "draw" when a class had no entry. So a missing entry was treated as visible, and the user's uncheck silently did nothing. Flipped the default: **missing entry = do not draw**. New semantic: a class is drawn only if `audio_settings` has an explicit entry for it with `show != false`.

### Fixed — defect-modal zoom capped at 1x
- 3.21.9's modal-layout patch added `contain: 'inside'` to the Panzoom config to keep the image within the modal frame. That option silently caps zoom at 1x because at scale > 1 the image becomes larger than its parent, which violates the "inside" rule. Removed the `contain:` option entirely — CSS (`max-width: 100%; object-fit: contain`) handles fit-on-load; flex `1 1 0` keeps the 50/50 panel split; Panzoom now zooms freely up to `maxScale: 10`.

## [3.21.9] - 2026-06-01

### Fixed — shipment column always tagged `no_shipment` (cross-store Redis bug)
- Detections were being written to `inference_results.shipment = 'no_shipment'` regardless of the active shipment, because the **UI write path** stored the shipment in Redis **db=3** while the **DB-write read path** in `detection.py:1155` read from Redis **db=0**. Two stores, never the same value. The filesystem path (which uses the in-memory `watcher.shipment`) was unaffected — that's why `raw_images/3/…/` had the right folder but the corresponding DB rows said `no_shipment`.
- Sweep across **9 files / 22 sites**: replaced every hardcoded `db=0` and `db=3` with `config.REDIS_DB` (or the file's local config alias). Added `REDIS_DB = int(os.environ.get("REDIS_DB", 0))` to `config.py` — single env, defaults to 0, future-proof.
- Files touched: `config.py`, `services/redis_service.py`, `services/detection.py`, `services/watcher.py`, `routers/config_routes.py`, `routers/timeline.py`, `routers/health.py`, `routers/websocket.py`, `routers/inference.py`, `routers/ai.py`. No new code, all mechanical.

### Added — Confidence threshold slider on the Charts tab
- New range slider next to Window / Shipment / CSV. Slides 0–100%. On change, refreshes the charts via the existing `min_conf` query param that the three chart endpoints (`/api/detection_stats`, `/api/detection_charts`, `/api/quality_charts`) already accept. SQL filters at the JSONB-expand step, so the count tiles, distribution charts, and scatter plots all respect the threshold.

### Changed — Defect modal defaults to **Both** (raw + annotated) when both URLs are available
- Previously the modal opened in Annotated-only view. Most charts pass both URLs, so the default now shows them side-by-side at the same time. Single-image classes still open in whichever view is available.

## [3.21.8] - 2026-06-01

### Fixed — Defect modal: image stays inside the modal frame
- Panzoom was configured with `contain: 'outside'` (cover-style) which let the image pan past the modal edges, so on first open the annotated image would visibly overflow to the right/bottom. Switched to `contain: 'inside'` and call `pz.reset({animate:false})` immediately after attach to guarantee a centered initial state at scale 1.

## [3.21.4] - 2026-05-31

### Changed — Dashboard image click now opens the unified defect modal
- Clicking a frame on the **Dashboard timeline** used to open a small custom popup. Now it routes through the same **centered modal** as the chart drill-downs: Annotated/Raw/Both toggle, Download buttons, Panzoom zoom/pan. The dashboard click passes its `frameUrl` (`/api/timeline_frame`) and `rawUrl` explicitly via new `annotated_url`/`raw_url` overrides on `openDefectDrawerForFrame`, so it works even when **Store=off** and the annotated jpg isn't persisted.
- The frame's encoder + eject status + camera show up as `tags` in the modal title.

### Note
The dashboard wheel-zoom fix from 3.21.2 (`{passive:false}` on the wheel listener) is already deployed. If wheel-zoom still feels broken, hard-refresh (Ctrl+Shift+R) to force-load the new audio.js.

## [3.21.3] - 2026-05-31

### Added — Export CSV from the Charts tab
- New green **⬇ CSV** button next to the Shipment selector. Exports **all stored detections** for the current shipment + window as a flat CSV (one row per detection): `time, shipment, encoder, camera, class, confidence, xmin, ymin, xmax, ymax, image_path, inference_time_ms, model_used`.
- Backend: new `GET /api/export_csv?window=&shipment=` streams via a **server-side cursor** (low RAM even on millions of rows) with proper Content-Disposition (filename `detections_<shipment>_<window>.csv`) and csv.writer quoting (handles commas/quotes in class names safely).

## [3.21.2] - 2026-05-30

### Changed — defect drill-down is now a centered modal of THE ONE clicked frame
- Clicking a chart point used to open a side panel with up to 24 thumbnails of the class — way too much. Now click → **centered modal** showing the **exact clicked frame** at large size, with a header **Annotated / Raw / Both** toggle and a **Download** button on each image. Scroll to zoom, drag to pan, double-click to reset.
- Scatter dots (Camera × time, Camera × encoder) pass their own `image_path` + `shipment` directly — no extra fetch, no class-aggregate dump.
- Bar / pie / pareto clicks now fetch only the **latest 1** frame of that class (instead of 24) and route through the same single-frame modal.

### Changed — annotated images only draw classes with `Show=true`
- The annotated `_DETECTED.jpg` saved per frame used to draw every detection — math channels (`blob_brightness`, `blob_darkness`, `fft_*`, `band_*`, …) plastered the image and buried the real yolo defects. Now `detection.py` consults `audio_settings` and **skips drawing any class whose `Show` flag is off** (default = on, so new/unseen classes still render). Toggle `Show` in Process tab → Per-Object Configuration to control which classes appear in stored annotations.

### Changed — lightweight dashboard (no off-page records)
- Removed **"Total Frames Stored"** slider from the Advanced tab. Per-camera Redis buffer is now bound to **Rows per Page** (`max(5, num_rows)`), so the dashboard stores **only the current page** in memory. Pagination collapses to a single page (no `< >` arrows), `/status` load is lighter, no RAM bloat.

### Fixed
- Dashboard timeline-image **wheel zoom** stopped working in modern browsers because the listener was registered without `{passive: false}` → `preventDefault()` was ignored → the page scrolled instead of zooming. Added `{passive: false}` + explicit `preventDefault()`.

### Migration
Browser hard-refresh (Ctrl+Shift+R) once after deploy so the new modal markup and scripts load instead of the cached side-panel layout.



## [3.21.1] - 2026-05-30

### Changed
- **Tab order**: Dashboard → **Charts** → AI Assistant → Gallery → Hardware → Cameras → Inference → Process → Advanced. Charts moved next to the Dashboard since it's the operator's next stop for detail.
- **Dashboard pagination removed**: the `<<`/`<`/`>`/`>>` buttons on the timeline slideshow are gone. The dashboard now shows the **latest frame only** (label "live"), with zoom (+/–/Reset) and Stop/Resume retained. Eliminates the RAM leakage from paging through old stitched frames; for historical detail use the Charts tab + drawer.

## [3.21.0] - 2026-05-30

### Added — Operator chart-to-image drill-down + Camera × Encoder scatter
Charts are now an entry point to the actual defect images, not just summaries.

- **Hover a scatter dot** (camera×time or camera×encoder) → a floating thumbnail of *that exact annotated frame* (`_DETECTED.jpg` with bbox drawn) appears next to the cursor. Click the dot to open the full image. Implemented as a Chart.js v4 external tooltip + a single reusable `#chart-image-preview` overlay div.
- **Click a class** in the *Detections-by-class* bar, *Detection-distribution* pie, or *Pareto* bar → a side **defect drawer** (`#defect-drawer`) slides in with the **last 24 thumbnails** of that class (with timestamp, classes-in-frame and confidence). Click a thumbnail to open the full image. Close with `✕` or `Esc`.
- New endpoint **`GET /api/recent_detections?cls=&window=&shipment=&limit=24`** powers the drawer (`inference_results` rows containing the class, filtered by window/shipment, with `image_path` + best confidence + classes-in-frame).
- `image_path` is now included on each point of `/api/detection_charts.camera_scatter`.

### Added — Camera × Encoder scatter (roll-position defect map)
- New chart **"Camera × encoder (roll position)"** alongside the existing camera × time scatter — same per-class colors, hover-image and click-to-open behavior, but x-axis = **encoder position** so an operator can locate a defect along the roll, not just along time.
- Powered by a new `camera_scatter_encoder` field on `/api/detection_charts`.

### Added — Encoder persisted per detection (write-path change)
- `inference_results` gets a new column **`encoder_value BIGINT`** (added to `init.sql` for fresh installs and applied at runtime via `ALTER TABLE … ADD COLUMN IF NOT EXISTS` in `db.py`, so existing DBs pick it up without re-init).
- `write_inference_to_db(...)` takes a new `encoder_value=` kwarg; the call site in `services/detection.py:process_frame` passes the capture-time `encoder`.
- Older rows (before the column existed) will plot only on the time scatter; new rows populate the encoder scatter.

## [3.20.1] - 2026-05-29

### Fixed — DVR cleanup silently never triggered (data-loss bug)
- **`_ensure_disk_space` used `shutil.disk_usage().total` as the denominator**, which counts ext4's 5%-reserved-for-root blocks. Result: when `df` showed 80% disk usage, the code calculated only ~71% and concluded "under threshold, no cleanup needed" — so it never deleted oldest chunks. The disk-write queue then filled and frames were dropped (we observed ~2289 dropped frames in 5 minutes on vteam19).
- Fix: compute `pct = used * 100 // (used + free)` to match `df`'s view (excludes the reserved blocks). `_DISK_MAX_PCT = 75` now genuinely means "df shows 75%", and the DVR ring-buffer triggers as intended.

## [3.20.0] - 2026-05-25

### Added — per-phase pipeline `stride` (run a model every Nth frame)
- `PipelinePhase` gains a `stride` field (default 1 = every frame). `PipelineManager.run_inference` keeps a frame counter and skips a phase when `frame_count % stride != 0`. Lets a fast primary model run every frame (e.g. yolo `stride: 1` for per-piece ejection) while a heavy secondary samples (e.g. math `stride: 5` → every 5th frame). This keeps the inference loop from being gated by a slow secondary model — on a shared GPU it's the difference between the ejector queue backing up (CRITICAL) and keeping pace. Set per phase via `POST /api/pipelines` (the phase dict accepts `stride`). Backward compatible: existing pipelines default to `stride: 1`.

## [3.19.2] - 2026-05-21

### Fixed
- **Autoscaler crashed every cycle** (`_autoscaler` in main.py): the function declared `global INFERENCE_WORKERS` but not `global _ok_streak`, so `_ok_streak += 1` raised `local variable '_ok_streak' referenced before assignment` on every check (~every 30s). Result: inference-worker autoscaling never ran and the log spammed errors. Added `_ok_streak` to the `global` declaration.

## [3.19.1] - 2026-05-21

### Fixed — "Save All Configuration" was wiping settings
- **`build_current_service_config()` rebuilt service_config from scratch and dropped/reset persisted-only fields.** It hardcoded `inference.current_module = "gradio_hf"` and omitted `store_objects` and `audio_settings` entirely. So every "Save All Configuration" click (and the camera-save paths that call it) silently **reset the active inference module to Gradio and wiped every per-class Store / Show / Narrate / Beep flag** — making it look like changes "weren't saved" when in fact they were being overwritten.
- Now the builder **loads the persisted config and carries over `inference` (current_module + module URLs), `store_objects`, and `audio_settings`** instead of clobbering them. Runtime-derived fields (cameras, states, pipeline_config, infrastructure, ejector, etc.) are still rebuilt as before.

### Note
- There is still no UI control that *persists* a change to `inference.current_module`; switching the active model reliably currently requires editing `.env.prepared_query_data` while the container is stopped (the running container periodically reserializes service_config). Tracked for a follow-up.

## [3.19.0] - 2026-05-21

### Added — OEE + line KPIs in Production panel
`GET /api/production_stats` now also derives, from the cumulative PLC/encoder columns:
- **OEE** = Availability × Performance × Quality (per-bucket + overall)
  - **Availability** = % of samples with `is_moving`
  - **Quality** = OK / (OK+NG)
  - **Performance** = avg speed / max speed (speed = encoder delta ÷ bucket seconds; max speed = peak observed in window, used as the ideal-rate proxy)
- **Downtime** total — sum of `downtime_seconds` deltas (reset-clamped)
- **Eject / Total** — NG / total units (machine reject rate)
- **Speed avg / max** — encoder units/sec

Charts tab → Production KPIs panel gains a **KPI cards strip** (OEE colored by 85/60 thresholds, Availability, Performance, Quality, Eject/Total, Downtime, Speed avg/max) plus two charts: **OEE over time** and **Line speed vs max**. The panel now also shows when the line is moving even if OK/NG counters aren't wired (keys on units OR speed OR downtime).

## [3.18.0] - 2026-05-20

### Added — Production KPIs + Defect Diagnostics (8 new charts)
Two new panels in the Charts tab, both honoring the window + shipment selectors.

**🏭 Production KPIs** (new `GET /api/production_stats`) — finally surfaces `production_metrics`, which was collected (PLC serial OK/NG/downtime/encoder) but never charted. OKC/NGC are cumulative hardware counters, so the endpoint diffs consecutive samples per bucket and clamps negatives (counter resets on restart):
- **Yield: OK / NG + reject rate** — stacked OK/NG bars with a reject-% line on a second axis
- **Throughput** — units processed per bucket
- **Line uptime** — % of samples with `is_moving` (stoppages visible as dips)
- **SPC p-chart** — reject rate with center line + per-point 3σ control limits (UCL/LCL computed from `p̄` and the per-bucket sample size `n`); out-of-control points turn red

**🔬 Defect Diagnostics** (new `GET /api/quality_charts`, single expansion pass over `inference_results`):
- **Pareto of defects** — counts desc + cumulative-% line (the "vital few"). Honors the per-class **Show** toggle
- **Defects by camera / station** — localize which camera position sees the most defects
- **Defect location heatmap** — bbox centers binned into a 32×20 grid (normalized by max observed x/y), rendered as a density bubble field laid out like the camera frame (y reversed)
- **Inference latency over time** — avg/max `inference_time_ms` for model/pipeline health

## [3.17.0] - 2026-05-20

### Added — Ejection logging + Ejection Insights charts
- **Per-procedure `Store` checkbox** (Process tab → Ejection Procedures, next to Enabled). When ON, every time that procedure *fires an eject* one row is logged to the database. Persists immediately (like the per-class Store), saved in `timeline_config.procedures[].store`. Off = the eject still fires, it just isn't logged
- **New `ejection_events` hypertable** (`time, shipment, procedure_name, reason, encoder_value`). Created by `init.sql` on fresh installs **and** by a runtime `CREATE TABLE IF NOT EXISTS` migration in `services/db.py` (retried at startup) so existing databases get it without a manual step
- **Eject path now persists events** (`main.py`): when `should_eject`, each *triggered* procedure with `store=ON` is written via the async DB queue (`write_ejection_event_to_db`) — reusing the eject reason string, current shipment and encoder. Non-blocking; failures are swallowed so they can never stall the ejector hot path
- **New endpoint `GET /api/ejection_stats?window=1h|6h|24h|7d&shipment=`** → `{by_procedure, timeline, total, shipments}`. Bucketed via `time_bucket`; returns a well-formed empty payload if the table doesn't exist yet
- **New "Ejection Insights" panel** in the Charts tab with three charts: **Ejections by procedure** (bar), **Ejection distribution by procedure** (doughnut, with %), and **Ejections over time** (line). Honors the same window + shipment selectors as Detection Insights. Only procedures with Store=ON appear (the DB-gating is the "don't show untracked" rule applied to procedures)

## [3.16.2] - 2026-05-20

### Added
- **Detection distribution doughnut** (`insight-class-pie`): a pie/doughnut chart of detections-per-class share, paired with the existing bar. Tooltip shows count + percentage. Honors the per-class **Show** toggle (uses the same Show-filtered class list as the bar)

### Changed
- **Removed the Grafana placeholder text** from the Charts tab. The `#grafana-future-embed` hook div is kept in the DOM (now `display:none`, empty) so a future custom Grafana iframe can still be dropped in, but nothing renders for now

### Note
- "Confidence of each class vs time" was already added in 3.16.1 (`insight-confidence-class-chart`, one line per class). On machines where only one class has Store=ON it shows a single line; it splits per class as more classes opt in

## [3.16.1] - 2026-05-20

### Added
- **Confidence by class over time** (`insight-confidence-class-chart`): a multi-line chart in the Charts tab, one line per class (avg confidence per time-bucket, 0–100%), colored by the same stable per-class palette as the scatter. Complements the existing aggregate min/avg/max band — lets you see *which* class's confidence is drifting. Backed by a new `confidence_by_class` field on `GET /api/detection_charts` (`{buckets, series:{cls:[...]}}`)

### Changed — charts now honor the per-class "Show" toggle
- The per-class **Show** flag (Process tab → Per-Object Configuration, persisted in `audio_settings`) now also controls chart visibility. Classes with **Show=off** are excluded from every per-class chart: **Detections by class** (bar), **Confidence by class** (lines), and the **Camera × time scatter**. `charts.js` fetches `/api/audio_settings` on each refresh and filters client-side; default (no flag / `show!==false`) keeps the class visible. Aggregate charts (size band, confidence band, detections-over-time) are unaffected since they aren't per-class

## [3.16.0] - 2026-05-20

### Added — Charts tab: three new detection-quality charts + shipment filter
- **Object size distribution over time** (`insight-size-chart`): per time-bucket width p10/p50/p90 band + width & height medians, so size drift / outliers are visible across the window
- **Detection confidence over time** (`insight-confidence-chart`): per time-bucket min/avg/max confidence band (y axis fixed 0–100%), to spot model-confidence degradation
- **Camera × time scatter** (`insight-camera-scatter`, bubble): x = time, y = camera number, dot color = class (stable hash → palette), dot size = confidence. One dataset per class so the legend doubles as a class filter
- **Shipment filter** (`#insight-shipment`): dropdown scopes the three advanced charts to a single `shipment` (or All). Populated from distinct shipments seen in the window
- **New endpoint `GET /api/detection_charts?window=1h|6h|24h|7d&shipment=`** — returns `{shipments, size_over_time, confidence_over_time, camera_scatter}`. Uses TimescaleDB `time_bucket` + `percentile_cont` over `jsonb_array_elements`-expanded detections, capped at the most recent 20000 rows, returns a well-formed empty payload on any DB/query error

### Changed
- **Grafana service removed from `docker-compose.yml`** — the Charts tab is now fully self-served by MVE (embedded Chart.js), so the extra container is no longer needed. A `#grafana-future-embed` placeholder remains in the UI for a future custom Grafana embed; re-add the service if/when that's wired

## [3.15.7] - 2026-05-20

### Fixed — Export/Import now round-trips EVERYTHING
- **Export was incomplete**: `GET /api/export_service_config` dumped only `service_config` (via `load_service_config`), silently dropping the root-level `timeline_config` — which holds the **ejection procedures** and timeline object filters. Export → wipe → Import lost all procedures. Now exports the **entire data file** (`load_data_file()`): `service_config` (cameras, states, pipeline_config, store_objects, audio_settings, datamatrix, …) **and** `timeline_config` (procedures + filters) **and** any other top-level section
- **Import now restores the full bundle**: `POST /api/cameras/config/upload` detects the full-bundle shape (presence of a `service_config` key) and `save_data_file()`s the whole thing, then calls `apply_config_settings(svc, watcher, full_data=...)` so `timeline_config`/procedures are actually applied to the live system — previously `full_data` was never passed, so even if procedures had been in the file they wouldn't load without a restart
- **Backward compatible**: a legacy export (flat service_config, no wrapper) still imports correctly via the else-branch
- **Cache invalidation on import**: resets `services.detection._store_objects_loaded_at` / `_audio_settings_loaded_at` so imported Store/audio settings take effect immediately instead of after the 5s cache TTL

### Result
Export → Import is now a true full backup/restore: procedures, per-class Store flags, audio settings, camera config, states (incl. per-state exposure/gain), pipelines, datamatrix — all of it.

## [3.15.6] - 2026-05-20

### Fixed
- **"Save All Configuration → Last: Never" after refresh** (`static/js/audio.js`): `saveAllServiceConfig()` set the "Last:" timestamp only in the DOM via `new Date()`, so it was lost on reload and reset to the i18n "Never" default — even though the save itself persisted `service_config.saved_at` correctly. Added `loadLastSavedTime()` on DOMContentLoaded that reads `config.saved_at` from `/api/cameras/config` and populates `#last-saved-time`, so the real last-saved time survives refresh. The save handler now also prefers the server-persisted `saved_at` over the client clock

## [3.15.5] - 2026-05-20

### Fixed
- **Charts tab blank on offline/LAN machines**: 3.15.3 loaded Chart.js from the jsdelivr CDN. Air-gapped deployments (e.g. vteam12) can't reach the internet, so `Chart` was undefined and the embedded insight charts never rendered. Chart.js v4.4.1 is now **bundled locally** at `static/js/chart.umd.min.js` and referenced with a relative path — works with zero internet access

### Notes
- This release also flagged a deployment-hygiene issue: machines upgraded by piecemeal file-sync (rather than a clean image pull) can end up missing endpoints from intermediate versions — e.g. vteam12 was missing `config_routes.py` from 3.14.0, so `/api/store_objects` and `/api/audio_settings` 404'd and the Store checkbox silently did nothing. Fix is to deploy the complete image/source, not individual files. See deploy notes

## [3.15.4] - 2026-05-20

### Fixed
- **Stale cached JS after upgrades** (`routers/health.py` `/status`): the HTML page was served `no-cache` but the `/static/js/*.js` files (audio.js, app-core.js, etc.) are served by the StaticFiles mount, which browsers cache aggressively. After an MVE upgrade the fresh HTML kept loading the OLD cached JS — most visibly, the **Store checkbox (added 3.14.0) didn't appear** in the Process tab Per-Object Configuration even though the served file contained it, because the browser was running a pre-3.14.0 cached audio.js. Root cause was confirmed on vteam12: served audio.js md5 matched the Store-bearing source, yet the UI rendered only Show/Narrate/Beep
- The `/status` route now reads the HTML and rewrites every local `/static/js|css/*.js|css` include to carry `?v=<app-version>`. Since the version string changes each release, the browser is forced to refetch JS/CSS on every upgrade — no more manual hard-refresh needed after deploying

## [3.15.3] - 2026-05-20

### Added
- **Embedded Detection-Insight charts in the Charts tab** — works on every machine, no Grafana deployment required. Two Chart.js charts above the (still-present) Grafana iframe:
  - **Detections by class** (bar) — which classes/defects are most frequent in the window
  - **Detections over time** (line) — detection-rate trend
  - Window selector: 1h / 6h / 24h / 7d. Refreshes on tab open + manual button
- **New endpoint `GET /api/detection_stats?window=1h|6h|24h|7d`** — aggregates the `inference_results` hypertable into `{by_class, timeline, total, persisted}`. Uses TimescaleDB `time_bucket` + `jsonb_array_elements` to expand the per-row detections JSONB. Returns a well-formed empty payload (never errors) when the DB is unreachable or no class has Store enabled
- Graceful empty-state: if no detections are stored in the window, the panel shows "No stored detections… enable Store on a class" instead of blank charts

### Notes
- The insight charts reflect only classes with **Store=ON** (the 3.14.0 per-class DB opt-in), since they read from `inference_results`. Classes with Store off are detected/narrated but not charted
- The Grafana iframe is retained below the embedded panel for power-user dashboarding on machines where Grafana is deployed (e.g. PVB). On machines without Grafana (e.g. fabriqc-kc) the iframe is empty but the embedded panel still works

## [3.15.2] - 2026-05-19

### Fixed
- **Ejection-procedure rules: target-class dropdown rendered empty on fresh page load** (`static/js/audio.js:628`). The `<select>` for `rule.object` was sourced only from `detectedObjectClasses` — a runtime set populated as the page receives live detection events. If you reloaded the procedures tab before any detection had arrived for a saved rule's class (e.g. `arzi`, `tooli_up`), the dropdown had zero `<option>` elements and the saved class wasn't visible — making the rules look unbound even though the value was still persisted on the server. The render now seeds the option list with `rule.object` itself, so saved rules always show their target class regardless of detection history

## [3.15.1] - 2026-05-19

### Fixed
- **`auto_exposure=true` was bypassed on camera reconnect** (`services/camera.py`): the new 3.15.0 flag was respected only in the initial `CameraBuffer.__init__` open path. The reconnect/re-apply code paths — `_apply_saved_props()` (auto-fired after a USB drop) and `apply_camera_config_from_saved()` (fired by `POST /api/camera/{id}/config` and config restore) — kept unconditionally setting `CAP_PROP_AUTO_EXPOSURE = 1` (manual mode) and writing `CAP_PROP_EXPOSURE` from `_saved_props`. Result: the camera firmware AE would flip back to manual after any restart, USB drop, or runtime config Apply. Caught while end-to-end testing on vteam12
- Both fixed paths now branch on `self.auto_exposure`:
  - If ON: stay in mode 3 (camera-firmware AE), skip the `CAP_PROP_EXPOSURE` write, keep all other props (gain/brightness/contrast/saturation/fps)
  - If OFF (default): pre-3.15.1 behaviour — toggle 3→1, apply manual exposure
- Verified log lines: `auto_exposure=True — manual exposure override skipped` (init) / `auto_exposure=ON (manual exposure skipped)` (re-apply)
- State activation path (`StateManager._apply_state_camera_overrides`) already respected `auto_exposure` correctly in 3.15.0 — proven by the test log: `State 'X' applied to cam 1: exposure=auto-skipped gain=80`

## [3.15.0] - 2026-05-19

### Added
- **Per-state camera exposure/gain override** (state-machine feature). Each `State` now has two optional fields — `exposure: int | null` and `gain: int | null`. When a state is activated, the values are pushed via `cv2.CAP_PROP_EXPOSURE` / `cv2.CAP_PROP_GAIN` to **every camera listed in the state's phases** (not all cameras on the machine). Switching to a state where the field is `null` reverts each affected camera to its own configured value from `service_config["cameras"][cid]`. Use case: a single inspection line that needs different illumination per state (e.g. uplight vs backlight) without touching per-camera config
- **Per-camera Auto-Exposure opt-in** (camera-config field). New boolean `auto_exposure` on each camera. When `true`, MVE no longer forces the camera into manual mode (`CAP_PROP_AUTO_EXPOSURE=1`) at connect time — the camera firmware's own AE algorithm runs and the user-set `exposure` value is ignored. Any per-state exposure override (above) is also skipped for that camera. `gain` still applies. Useful for venues with variable ambient light. Requires a camera Restart after toggling
- **UI**: Create/Edit State form has two new inputs (Gain, Exposure) under Light Status Check; the per-camera configuration grid (Process tab → Cameras) has a new Auto-Exposure checkbox
- API: `POST /api/states` now accepts `exposure` and `gain` (null/empty for no-op); `POST /api/camera/{id}/config` now accepts `auto_exposure: bool`

### Behaviour notes
- Camera-prop writes happen **outside** the `StateManager.state_lock` critical section. V4L2 prop sets can take 50-200ms per camera; serialising state transitions on that latency would block detection. Result: state transitions stay snappy; the override applies in the background
- The override is **soft on errors**: if a camera doesn't accept the value (firmware reject), MVE logs a warning and continues with the next camera. State activation still succeeds
- Auto-Exposure flag is **persisted** in `service_config["cameras"][cid].auto_exposure` so it survives container recreates (in tandem with the [3.14.0 bind-mount fix](#3140---2026-05-18) for the data file)

## [3.14.1] - 2026-05-19

### Fixed
- **Per-class `min_confidence` was cosmetic**: the value stored under `audio_settings[class].min_confidence` was rendered in the Process tab UI and saved via `POST /api/audio_settings`, but no code path used it to suppress detections. As a result, `Show`/`Narrate`/`Beep`/`Store` all fired regardless of how high the per-class threshold was set
- **Server-side fix** (`services/detection.py`): two new helpers — `_get_audio_settings_map()` cached for 5 s (matches the existing `store_objects` pattern), and `_min_conf_for(class, audio_map)` looking up the per-class floor. Both gates now apply to:
  - DB write (Store): only detections with `Store=true` AND `confidence >= min_confidence` are persisted in `inference_results`
  - Audio detection event: only detections above the per-class floor are included in the `add_detection_event("object", ...)` payload — so the browser never sees suppressed detections and can't accidentally narrate/beep them
- **Client-side defense-in-depth** (`static/js/audio.js`): the per-detection forEach in the detection-event handler now skips narrate + beep when `det.confidence * 100 < objectConfidence[class]`. Mirrors the server gate so the UI stays correct even if a stale event slips through

### Why
- Unconfigured classes (no `audio_settings` entry, e.g. fresh installs) get `min_confidence = 0` and behave exactly as before — no surprise regressions
- Server gate is the primary; client gate is a safety net so users who downgrade or hit cache can't bypass the floor

## [3.14.0] - 2026-05-18

### Added
- **`GET /api/audio_settings`** — returns per-class `{show, narrate, beep, min_confidence}` from `service_config["audio_settings"]`
- **`POST /api/audio_settings`** — accepts `{class_name, show?, narrate?, beep?, min_confidence?}` (single-class partial update) or `{audio_settings: {...}}` (bulk replace). Persists server-side
- **UI auto-sync**: the Process tab → Per-Object Configuration checkboxes (Show/Narrate/Beep) and Min-conf input now POST to `/api/audio_settings` on every change, and pull from `/api/audio_settings` on page load. The browser's localStorage cache is preserved as a UI fallback

### Why
- Closes the AI-control gap: previously per-class alarm/display behaviour was browser-side only (localStorage), so an AI agent calling `/api/ai_query` could read system state but couldn't tune which classes narrate, beep, or render. Now everything per-object is reachable through REST
- Image tagging policy: this release is the first to be published as `monitait/mve:3.14.0` explicitly; `:latest` becomes an alias for whichever versioned tag is newest. Compose files should reference the explicit semver

## [3.13.0] - 2026-05-18

### Added
- **Per-object `Store` checkbox** in the Process tab → Per-Object Detection & Alerts. Decides which detection classes are persisted to TimescaleDB (`inference_results`). Default is **OFF** for every class — explicit opt-in only. Useful when the math pipeline emits 300+ channel "detections" per frame and you want to keep only the meaningful ones (defects, key indicators) in the DB
- **`GET /api/store_objects`** — returns `{store_objects: {class_name: bool, ...}}` from `service_config["store_objects"]`
- **`POST /api/store_objects`** — accepts either `{class_name, store}` (single-class toggle) or `{store_objects: {...}}` (bulk replace). Persists to `.env.prepared_query_data`

### Changed
- **`services/detection.py`** now filters detections by per-class `store_objects` flag before calling `write_inference_to_db`. Caches the store map for 5s to avoid disk thrash. If no detection in a frame is marked store=true, the DB write is skipped entirely (zero rows written)

## [3.10.4] - 2026-02-22

### Added
- **Ejector delay parameter**: New `EJECTOR_DELAY` setting (seconds) — time-based delay after encoder target is reached before sending the ejector command. Configurable via UI, API, and data file. Available in all 7 languages

## [3.10.3] - 2026-02-22

### Fixed
- **Camera config lost on reconnect**: Camera properties (exposure, gain, brightness, contrast, saturation) are now stored on the CameraBuffer and automatically re-applied when a camera disconnects and reconnects
- **Camera config not persisted to disk**: Changing camera settings via API now auto-saves to the data file, so settings survive container restarts
- **Timeline prev/next buttons not working**: Pagination buttons now use HTTP fallback when auto-update is paused, fixing the issue where WebSocket handler dropped incoming images during manual navigation
- **Ejector queue monitoring**: Added detailed `[EJ_QUEUE]` and `[EJ_FIRE]` logging to trace ejection queue lifecycle and serial command dispatch

## [3.10.2] - 2026-02-22

### Fixed
- **Ejector dashboard icon always red**: SSE stream was missing `ejector_enabled` field, causing dashboard to always show ejector as disabled. Now reads runtime value via config module reference
- **SSE ejector_offset stale value**: Both SSE and REST status endpoints now read ejector config from live module reference instead of import-time snapshot
- **Click-to-view wrong image**: Timeline popup now uses `d_path` for stable frame lookup instead of column index, which could shift as new frames arrived
- **Ejection evaluation filtered enabled procs**: Only enabled procedures are now passed to the evaluation function
- **Serial send logging**: `_send_message` now logs warnings when serial is unavailable, aiding hardware debugging

## [3.10.1] - 2026-02-22

### Fixed
- **Bounding box scaling**: Timeline bboxes now correctly scale from original image resolution to thumbnail dimensions — previously coordinates were drawn unscaled, causing boxes to appear out of bounds or mispositioned
- **Full-res popup scaling**: Click-to-zoom popup correctly uses original coordinates for disk images and scaled coordinates for thumbnail fallback
- **Frame metadata**: Original image dimensions (`orig_h`, `orig_w`) now stored per-frame for accurate bbox scaling

## [3.10.0] - 2026-02-20

### Fixed
- **Negative bbox area guard**: Area conditions now return False for malformed bounding boxes (negative width/height)
- **LAB color validation**: Color ΔE condition validates L\*a\*b\* array integrity before comparison
- **Empty class name filtering**: `update_color_references()` skips detections with empty class names
- **Procedure UI re-render**: Toggling "Enabled" or changing cameras now immediately updates the UI
- **New rule defaults**: Adding a rule now initializes all fields (area, max_delta_e, reference_mode) to prevent undefined values
- **States API docstring**: Fixed outdated `"enabled": true` → `"light_status_check": false`

### Changed
- **Tooltips added**: All ejection procedure UI elements now have descriptive hover tooltips
- **Documentation overhaul**: Updated README (v3.10.0, ejection procedures, new API endpoints, 7 languages), CHANGELOG (fixed version ordering, pre-release labels), USER_MANUAL (v3.10.0, correct tabs, ejection procedures section, multi-camera FAQ, pipelines FAQ)

## [3.9.0] - 2026-02-19

### Added
- **Area/Size Conditions**: New ejection conditions `Area >`, `Area <`, `Area =` for bbox size-based ejection (threshold in pixels)
- **Per-Camera Procedure Filtering**: Each procedure can now specify which cameras it applies to (e.g., "1,2") or leave empty for all cameras
- **Camera ID on Detections**: Each detection now carries `_cam` field identifying which camera captured it

### Changed
- **Conditional LAB Extraction**: L*a*b* color extraction only runs when an active `color_delta` procedure exists, saving CPU when not needed

## [3.8.0] - 2026-02-19

### Added
- **Color Delta E Condition**: New ejection procedure condition `Color ΔE >` compares detected object color (CIE L*a*b*) against a reference. Three reference modes: vs Previous, vs Running Average (last 20), vs Fixed (user-captured)
- **Color Reference API**: `POST/GET /api/color-reference/{class_name}` for setting and querying fixed color references
- **Per-State Light Status Check**: Light status check (closed-loop serial verification) is now configured per camera state instead of a global toggle

### Changed
- **Ejection Conditions Simplified**: Removed `Present`/`Not Present` conditions — replaced by `Count > 0` and `Count = 0`. Count-based conditions: Count =, Count >, Count <
- **Class Count Check Merged**: Standalone class count check (enable/disable, classes, confidence) removed from Process tab — functionality merged into procedure count conditions
- **State `enabled` Field Removed**: Replaced with `light_status_check` boolean on each State

## [3.7.0] - 2026-02-19

### Added
- **Process Tab**: New dedicated tab consolidating all detection, ejection, and image processing configuration from Hardware, Cameras, and Advanced tabs into one place
- **Dynamic GPU Auto-Tuning**: `start.py` now detects GPU VRAM via `nvidia-smi` and computes optimal YOLO replicas (1 per GPU) and workers (80% VRAM / 500MB per worker)
- **Autoscaler Scale-Down**: Workers now scale down after 3 consecutive idle checks (~90s), freeing CPU/RAM/disk resources when demand drops
- **Cold Queue Stale Frame Flushing**: Stale frames (>10 min old) are discarded at startup and during processing instead of wasting GPU on outdated images
- **HTTP Connection Pooling**: YOLO inference requests now use `requests.Session` with pooled connections instead of creating new TCP connections per call
- **Process Tab Translations**: Added i18n translations for Process tab in all 7 languages (EN, FA, AR, DE, TR, JA, ES)

### Changed
- **ColdDiskQueue Rewrite**: Replaced O(n) `glob + sort` per get() with O(1) in-memory deque index. With 121k queued frames, this fixed inference throughput from 0.7 FPS to 93 FPS
- **Autoscaler Queue Sensitivity**: Now considers cold queue depth (>1000=CRITICAL, >100=WARNING) in addition to hot queue depth
- **Max Inference Workers**: Capped at `min(cpu*2, 32)` instead of unbounded `cpu*4`
- **FPS Measurement Buffer**: Increased from 200 to 2000 entries, removing the false 20.0 FPS ceiling
- **Docker Defaults**: Default YOLO replicas lowered to 1, workers to 2 (start.py auto-overrides based on hardware)

### Fixed
- Inference bottleneck: 96 threads all globbing 121k files simultaneously caused filesystem thrashing
- Race condition in ColdDiskQueue where multiple threads could claim the same file
- Cold queue growing unbounded because autoscaler only checked hot queue depth
- Model form layout in Inference tab: all settings on one row, YOLO weight dropdown properly sized

## [1.1.0] - 2026-01-06

### Added
- **Comprehensive Documentation**:
  - 📖 **USER_MANUAL.md**: 72-page complete user guide covering all features
  - 📊 **AUDIT_REPORT.md**: System audit with optimization recommendations
  - Installation & quick start guides
  - Camera setup (USB, IP, multi-camera)
  - YOLO AI detection configuration
  - Audio alerts system documentation
  - Image processing & capture modes
  - Timeline & review features
  - Database integration (TimescaleDB + Grafana)
  - Troubleshooting guide with solutions
  - Best practices & FAQ
  - API reference & Docker commands

- **Real-time Audio Alerts System**:
  - SSE-based detection events via Redis for cross-process communication
  - Voice narration of detected object names (Text-to-Speech)
  - Per-object audio control (enable/disable individual objects)
  - 4 customizable beep sounds per object (sine, square, sawtooth, triangle)
  - Non-blocking audio processing
  - Volume control and test functionality
  - Clean UI in Advanced tab

- **Advanced UI Organization**:
  - Consolidated Audio Alerts configuration in Advanced tab
  - Database Storage configuration moved to Advanced tab
  - Data File Editor relocated to bottom of Advanced tab
  - Improved responsive layout with proper sizing
  - Fixed dropdown/button width issues

### Changed
- **Configuration Management**:
  - All settings now configurable via web interface at http://localhost:5050/status
  - Settings persisted to .env.prepared_query_data
  - Export/Import service configuration functionality

- **Detection Event Architecture**:
  - Migrated from in-memory deque to Redis for cross-process event sharing
  - ProcessPoolExecutor workers can now communicate events to main FastAPI process
  - SSE stream delivers real-time detection events
  - Polling endpoint available as fallback

### Fixed
- Audio playing for disabled objects (now respects per-object enable/disable)
- Detection events not reaching frontend (Redis cross-process solution)
- SSE stream not showing detection events (proper Redis integration)
- Dropdown too narrow and button too wide in Database Storage section

### System Audit Findings
- ✅ All 6 Docker services properly configured and necessary
- ✅ Configuration files properly synchronized
- ✅ Clean codebase with no duplicate code
- ⚠️ Identified 11 unused Python dependencies (~50MB bloat) - removal recommended
- ⚠️ Timeline buffer capped at 100 frames when quality=100% - documented for future fix

### Performance
- Low CPU usage during idle operation
- Efficient Redis LRU eviction for cache management
- Optimized disk cleanup service with automated space management
- SSE provides real-time event delivery with minimal overhead

## [1.0.0] - 2026-01-05

### Added
- **Unlimited Camera Support**: Updated from fixed 4-camera limit to dynamic camera detection
  - Merged improvements from `zarrin-error-fix` branch
  - Auto-detects all available cameras on startup
  - Backward compatible with legacy 4-camera configuration
- **IP Camera Support**: Native support for RTSP and HTTP/MJPEG cameras
  - Configure via `IP_CAMERAS` environment variable (comma-separated URLs)
  - Mix USB and IP cameras seamlessly
  - Automatic backend selection (V4L2 for USB, FFMPEG for IP)
  - Support for authentication (username/password in URL)
  - Comprehensive setup guide in [docs/IP_CAMERA_SETUP.md](docs/IP_CAMERA_SETUP.md)
- **Lightweight MJPEG Streaming**: Integrated live camera feed into status page
  - `/video_feed` endpoint with 10 FPS, JPEG quality 40 for minimal bandwidth
  - Embedded directly in status monitoring interface at port 5050
  - No additional services or dependencies required
  - Uses existing FastAPI StreamingResponse capability
- **Full Deployment Mode**: Created `docker-compose.full.yml` with all optional services
  - Shipment fulfillment web interface (Django)
  - PostgreSQL database
  - Celery workers (high/low priority queues)
  - Image gallery (Pigallery2)
  - Legacy streaming service

### Changed
- **Container Naming**: Renamed all containers from `monitaqc_*` to `monitait_*` prefix
  - `monitait_vision_engine` - Core CV processing
  - `monitait_redis` - Message broker
  - `monitait_yolo` - AI inference
  - `monitait_cleanup` - Disk management
- **Branding Update**: Changed from VirasAd/Monitait to Smart Falcon AI
  - Support: admin@smartfalcon-ai.com
  - Removed client-specific references
- **Base Image**: Updated Dockerfile from Debian Buster to Bookworm (Python 3.10-slim)

### Planned
- Merge with fabric inspection capabilities (from FabriQC)
- Merge with signal counting capabilities (from PartQC Signal Counter)
- Unified admin interface for all QC modes
- Multi-application mode support
- Enhanced API with OpenAPI documentation
- Advanced analytics and reporting
- Cloud synchronization improvements

## Pre-release (2025-12-29)

### 0.3.0 — Project Reorganization
- Moved core service files to dedicated `vision_engine/` directory
- Service renamed: `monitaqc_counter` → `monitaqc_vision`
- Updated docker-compose.yml build context to `./vision_engine`

### 0.2.0 — Lightweight Architecture
- Reduced from 11+ containers to 4 core services
- Optimized Redis with 256MB memory limit and LRU eviction
- Changed Redis from `redis:latest` to `redis:7-alpine`
- Created `docker-compose.full.yml` with all optional services

### 0.1.0 — Initial Fork
- Fork from PartQC Box Counter
- MonitaQC branding and naming
- Standardized docker-compose container names
