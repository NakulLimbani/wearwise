INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WearWise Studio</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2128;--mut:#667085;--line:#e4e7ec;--acc:#3b5bdb;--ok:#2b8a3e;--bad:#c92a2a;--warn:#e67700}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2229;--ink:#e8ebf0;--mut:#98a2b3;--line:#2d343e;--acc:#748ffc;--ok:#51cf66;--bad:#ff6b6b;--warn:#fcc419}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 24px;border-bottom:1px solid var(--line);background:var(--card);display:flex;gap:22px;align-items:center;flex-wrap:wrap}
h1{font-size:20px;margin:0}h3{margin:18px 0 8px}nav{display:flex;gap:6px;flex-wrap:wrap}
nav button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 14px;border-radius:20px;cursor:pointer}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
main{padding:20px 24px;max-width:1200px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.row.top{align-items:flex-start}
.mut{color:var(--mut)}
.chip{display:inline-block;margin:0 4px 4px 0;padding:2px 9px;border:1px solid var(--line);border-radius:12px;font-size:12px;background:var(--bg);color:var(--ink)}
.chip.bad{border-color:var(--bad);color:var(--bad)}button.chip{cursor:pointer}
.btn{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 12px;border-radius:8px;cursor:pointer}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn.ok{background:var(--ok);border-color:var(--ok);color:#fff}.btn.no{border-color:var(--bad);color:var(--bad)}
.badge{font-size:12px;font-weight:600;padding:2px 8px;border-radius:10px;border:1px solid var(--line)}
.badge.accepted,.badge.relabeled{color:var(--ok);border-color:var(--ok)}.badge.rejected{color:var(--bad);border-color:var(--bad)}
.badge.pending{color:var(--warn);border-color:var(--warn)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--acc)}
.cut{height:120px;max-width:100%;object-fit:contain;background:repeating-conic-gradient(#0000000d 0% 25%,#0000 0% 50%) 50%/16px 16px;border-radius:8px}
.thumb{height:72px;border:2px solid transparent;border-radius:8px;cursor:pointer;background:repeating-conic-gradient(#0000000d 0% 25%,#0000 0% 50%) 50%/12px 12px}
.thumb.on{border-color:var(--acc)}.mini{height:34px;border-radius:4px}
.ov{max-height:260px;border-radius:8px}
.manq{background:var(--card);border:1px solid var(--line);border-radius:12px}
.cal{display:grid;grid-template-columns:repeat(7,1fr);gap:6px}
.day{min-height:110px;border:1px solid var(--line);border-radius:8px;padding:6px;background:var(--card);font-size:12px}
.day.empty{background:transparent;border:none}.day.today{border-color:var(--acc)}
.toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:10px;opacity:0;pointer-events:none;transition:opacity .2s}
.toast.show{opacity:1}.toast.bad{background:var(--bad);color:#fff}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
select,input[type=text]{padding:5px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
</style></head>
<body>
<header><h1>WearWise Studio</h1><nav id="nav"></nav><span id="stats" class="mut"></span></header>
<main id="main"></main><div id="toast" class="toast"></div>
<script>
const $ = (s) => document.querySelector(s);
const TABS = [["review", "Review inbox"], ["wardrobe", "Wardrobe"], ["playground", "Playground"], ["calendar", "Calendar"], ["outfits", "Outfits"], ["evidence", "Evidence"], ["privacy", "Privacy and audit"]];
const SLOT_OF = {tops: "top", knitwear: "top", outerwear: "outer", trousers: "bottom", shorts: "bottom", skirts: "bottom", dresses: "full", jumpsuits: "full"};
const SLOTS = [["outer", "Outerwear"], ["top", "Top"], ["bottom", "Bottom"], ["full", "Dress / jumpsuit"]];
let S = null, tab = "review", busy = false, lookTitle = "", sel = {};
const pending = {}, own = {};
let cal = new Date(); cal.setDate(1);

function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v !== null && v !== undefined) e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return e;
}
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid) e.append(kid);
  return e;
}
async function api(path, body) {
  const opt = body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg, bad) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (bad ? " bad" : "");
  setTimeout(() => { t.className = "toast"; }, 3500);
}
async function act(path, body, okMsg) {
  if (busy) return;
  busy = true;
  try { await api(path, body); if (okMsg) toast(okMsg); await load(); }
  catch (e) { toast(e.message, true); }
  finally { busy = false; }
}
async function load() { S = await api("/api/state"); render(); }
const cut = (p) => h("img", {class: "cut", src: "/files/" + p, loading: "lazy"});

function itemCard(i) {
  const cls = pending[i.item_id] || i.final_class;
  const sel2 = h("select", {onchange: (e) => { pending[i.item_id] = e.target.value; }},
    S.classes.map((c) => h("option", {value: c, selected: c === cls}, c)));
  const chk = h("input", {type: "checkbox", checked: !!(own[i.item_id] ?? i.ownership_confirmed),
    onchange: (e) => { own[i.item_id] = e.target.checked; }});
  const seen = new Set([i.garment_class]);
  const alts = (i.alternatives || []).filter((a) => !seen.has(a.garment_class) && seen.add(a.garment_class))
    .map((a) => h("button", {class: "chip", title: "use this label", onclick: () => { pending[i.item_id] = a.garment_class; render(); }},
      a.garment_class + " " + Number(a.score).toFixed(2)));
  const attrs = (i.attributes || []).map((a) => h("span", {class: "chip"},
    a.status === "unknown" ? a.name + ": unknown" : a.name + " " + Number(a.probability).toFixed(2)));
  const label = i.decision === "pending" ? "needs review" : (i.decision === "relabeled" ? "relabeled to " + i.final_class : i.decision);
  const accept = () => act("/api/review", {item_id: i.item_id, action: sel2.value === i.garment_class ? "accept" : "relabel",
    garment_class: sel2.value, ownership_confirmed: chk.checked}, "saved");
  return h("div", {class: "card"}, cut(i.cutout),
    h("div", {class: "row"}, h("span", {class: "badge " + i.decision}, label),
      h("span", {class: "mut"}, "model score " + i.score.toFixed(2))),
    h("div", {class: "bar"}, h("i", {style: "width:" + Math.round(i.score * 100) + "%"})),
    h("div", {}, sel2), alts.length ? h("div", {class: "mut"}, "other labels: ", alts) : null,
    attrs.length ? h("div", {}, attrs) : null,
    h("label", {class: "mut"}, chk, " This is my garment"),
    h("div", {class: "row"},
      h("button", {class: "btn ok", onclick: accept}, "Accept"),
      h("button", {class: "btn no", onclick: () => act("/api/review", {item_id: i.item_id, action: "reject"}, "rejected")}, "Reject"),
      i.decision !== "pending" ? h("button", {class: "btn", onclick: () => act("/api/review", {item_id: i.item_id, action: "reset"}, "reset")}, "Undo") : null));
}

function viewReview(m) {
  m.append(h("p", {class: "mut"}, "Nothing enters your wardrobe until you confirm it. Faces are blurred before anything is stored, and cutouts are made from the blurred copy."));
  for (const p of S.photos) {
    const items = S.items.filter((i) => i.photo_id === p.photo_id);
    const card = h("div", {class: "card"}, h("div", {class: "row"}, h("b", {}, p.photo),
      h("span", {class: "chip"}, "faces blurred: " + (p.faces_redacted ?? 0)),
      p.status === "ok" ? null : h("span", {class: "chip bad"}, "stopped: " + p.status)));
    if (p.status === "ok") card.append(h("div", {class: "row top"}, h("img", {class: "ov", src: "/files/overlays/" + p.photo_id + ".jpg"}), h("div", {class: "grid"}, items.map(itemCard))));
    m.append(card);
  }
}

function viewWardrobe(m) {
  const byId = Object.fromEntries(S.items.map((i) => [i.item_id, i]));
  const open = S.suggestions.filter((s) => !s.status);
  m.append(h("h3", {}, "Possible duplicates (" + open.length + ")"),
    h("p", {class: "mut"}, "A suggestion is not a verdict: similar-looking items are shown, and you decide. Nothing is merged automatically."));
  if (!open.length) m.append(h("p", {class: "mut"}, "No open suggestions. Accept garments from different photos in the Review inbox first."));
  for (const s of open) {
    const dec = (d, msg) => () => act("/api/duplicate", {item_a: s.a, item_b: s.b, decision: d}, msg);
    m.append(h("div", {class: "card row"}, cut(byId[s.a].cutout), cut(byId[s.b].cutout),
      h("div", {}, h("div", {}, byId[s.a].final_class + " / " + byId[s.b].final_class),
        h("div", {class: "mut"}, "similarity " + s.similarity.toFixed(2)),
        h("div", {class: "row"}, h("button", {class: "btn ok", onclick: dec("same", "marked as the same garment")}, "Same garment"),
          h("button", {class: "btn", onclick: dec("different", "marked as different")}, "Different")))));
  }
  const decided = S.suggestions.filter((s) => s.status);
  if (decided.length) {
    m.append(h("h3", {}, "Decided"));
    for (const s of decided) m.append(h("div", {class: "row"}, h("span", {class: "chip"}, s.status), s.a + " and " + s.b,
      h("button", {class: "btn", onclick: () => act("/api/duplicate", {item_a: s.a, item_b: s.b, decision: "reset"}, "undone")}, "Undo")));
  }
  m.append(h("h3", {}, "Wardrobe (" + S.wardrobe.length + " garments)"));
  if (!S.wardrobe.length) m.append(h("p", {class: "mut"}, "Empty: confirm some garments first."));
  m.append(h("div", {class: "grid"}, S.wardrobe.map((g) => h("div", {class: "card"}, h("div", {class: "row"}, g.cutouts.map(cut)),
    h("b", {}, g.classes.join(" / ")), h("div", {class: "mut"}, g.members.length + " photo" + (g.members.length > 1 ? "s" : ""))))));
}

function problems() {
  const s = Object.keys(sel).filter((k) => sel[k]);
  return (s.includes("full") || (s.includes("top") && s.includes("bottom"))) ? [] : ["a look needs a dress/jumpsuit or a top and a bottom"];
}
function pickSlot(slot, gid) {
  if (sel[slot] === gid) delete sel[slot];
  else {
    sel[slot] = gid;
    if (slot === "full") { delete sel.top; delete sel.bottom; }
    if (slot === "top" || slot === "bottom") delete sel.full;
  }
  render();
}
function randomLook() {
  const by = {top: [], bottom: [], outer: [], full: []};
  for (const g of S.wardrobe) { const s = SLOT_OF[g.classes[0]]; if (s) by[s].push(g.group_id); }
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const canSep = by.top.length && by.bottom.length, canFull = by.full.length;
  if (!canSep && !canFull) { toast("Confirm a top and a bottom (or a dress) first", true); return; }
  sel = {};
  if (canFull && (!canSep || Math.random() < 0.3)) sel.full = pick(by.full);
  else { sel.top = pick(by.top); sel.bottom = pick(by.bottom); }
  if (by.outer.length && Math.random() < 0.4) sel.outer = pick(by.outer);
  render();
}
function mannequin(byGroup) {
  const img = (slot, x, y, w, hh, op) => (sel[slot] && byGroup[sel[slot]])
    ? sv("image", {href: "/files/" + byGroup[sel[slot]].cutouts[0], x, y, width: w, height: hh, preserveAspectRatio: "xMidYMid meet", opacity: op || 1}) : null;
  return sv("svg", {viewBox: "0 0 300 520", width: 260, class: "manq"},
    sv("circle", {cx: 150, cy: 38, r: 26, fill: "#b8bec9"}), sv("rect", {x: 138, y: 60, width: 24, height: 22, fill: "#b8bec9"}),
    sv("rect", {x: 70, y: 80, width: 160, height: 190, rx: 40, fill: "#cfd4dc"}),
    sv("rect", {x: 90, y: 255, width: 56, height: 230, rx: 22, fill: "#c3c9d2"}),
    sv("rect", {x: 154, y: 255, width: 56, height: 230, rx: 22, fill: "#c3c9d2"}),
    img("full", 55, 75, 190, 400), img("bottom", 80, 255, 140, 230), img("top", 60, 78, 180, 190), img("outer", 45, 70, 210, 220, 0.95));
}
function viewPlayground(m) {
  const byGroup = Object.fromEntries(S.wardrobe.map((g) => [g.group_id, g]));
  for (const k of Object.keys(sel)) if (sel[k] && !byGroup[sel[k]]) delete sel[k];
  const chosen = Object.keys(sel).filter((k) => sel[k]);
  const need = problems();
  const pickers = SLOTS.map(([slot, label]) => {
    const opts = S.wardrobe.filter((g) => SLOT_OF[g.classes[0]] === slot);
    return h("div", {class: "card"}, h("b", {}, label + " (" + opts.length + ")"),
      h("div", {class: "row"}, opts.length ? opts.map((g) => h("img", {class: "thumb" + (sel[slot] === g.group_id ? " on" : ""),
        src: "/files/" + g.cutouts[0], title: g.classes.join(" / "), onclick: () => pickSlot(slot, g.group_id)})) : h("span", {class: "mut"}, "none confirmed yet")));
  });
  const title = h("input", {type: "text", placeholder: "name this look", value: lookTitle, oninput: (e) => { lookTitle = e.target.value; }});
  const actions = h("div", {class: "row"}, title,
    h("button", {class: "btn", onclick: randomLook}, "Random valid look"),
    h("button", {class: "btn", onclick: () => { sel = {}; render(); }}, "Clear"),
    h("button", {class: "btn ok", disabled: need.length > 0, onclick: () => act("/api/look", {action: "save", title: lookTitle, item_ids: chosen.map((k) => sel[k])}, "look saved")}, "Save look"));
  m.append(h("div", {class: "row top"},
    h("div", {}, mannequin(byGroup), h("p", {class: "mut"}, "2D mannequin preview of the combination (not a 3D model and not a try-on).")),
    h("div", {style: "flex:1;min-width:300px"}, need.length ? h("p", {class: "mut"}, need.join("; ")) : null, actions,
      h("p", {class: "mut"}, "Random valid look follows the structural rules only; it is not a style recommendation."), pickers)));
  m.append(h("h3", {}, "Saved looks (" + S.looks.length + ")"));
  for (const l of S.looks) m.append(h("div", {class: "card row"}, l.cutouts.map(cut), h("b", {}, l.title),
    l.valid ? null : h("span", {class: "chip bad"}, "a garment changed or was removed"),
    h("button", {class: "btn no", onclick: () => act("/api/look", {action: "delete", look_id: l.look_id}, "look deleted")}, "Delete")));
}

const iso = (d) => d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
const daysBetween = (a, b) => Math.round((new Date(b + "T00:00:00") - new Date(a + "T00:00:00")) / 86400000);
function viewCalendar(m) {
  const looks = S.looks.filter((l) => l.valid);
  const byLook = Object.fromEntries(S.looks.map((l) => [l.look_id, l]));
  const today = iso(new Date());
  m.append(h("div", {class: "row"},
    h("button", {class: "btn", onclick: () => { cal.setMonth(cal.getMonth() - 1); render(); }}, "<"),
    h("b", {}, cal.toLocaleString("default", {month: "long", year: "numeric"})),
    h("button", {class: "btn", onclick: () => { cal.setMonth(cal.getMonth() + 1); render(); }}, ">")),
    h("p", {class: "mut"}, "A plan is only a plan: nothing counts as worn until you mark it. Looks use confirmed garments only."));
  if (!looks.length) m.append(h("p", {class: "mut"}, "Save a look in the Playground first."));
  const cells = [];
  for (let i = 0; i < new Date(cal.getFullYear(), cal.getMonth(), 1).getDay(); i++) cells.push(h("div", {class: "day empty"}));
  const n = new Date(cal.getFullYear(), cal.getMonth() + 1, 0).getDate();
  for (let d = 1; d <= n; d++) {
    const date = iso(new Date(cal.getFullYear(), cal.getMonth(), d));
    const p = S.plan[date], look = p ? byLook[p.look_id] : null;
    const wornHere = S.worn.filter((w) => w.day === date);
    const recent = look ? S.worn.find((w) => w.look_id === look.look_id && daysBetween(w.day, date) > 0 && daysBetween(w.day, date) <= 3) : null;
    cells.push(h("div", {class: "day" + (date === today ? " today" : "")}, h("b", {}, d),
      look ? h("div", {}, h("span", {class: "chip"}, look.title), h("div", {class: "row"}, look.cutouts.slice(0, 3).map((c) => h("img", {class: "mini", src: "/files/" + c})))) : null,
      recent ? h("div", {class: "chip bad"}, "worn " + daysBetween(recent.day, date) + " day(s) before") : null,
      wornHere.map((w) => h("div", {class: "chip"}, "worn: " + (byLook[w.look_id] ? byLook[w.look_id].title : "look #" + w.look_id))),
      look ? h("div", {class: "row"}, h("button", {class: "btn", onclick: () => act("/api/plan", {day: date, look_id: null}, "plan cleared")}, "Clear"),
        date <= today ? h("button", {class: "btn ok", onclick: () => act("/api/worn", {day: date, look_id: look.look_id}, "marked as worn")}, "Mark worn") : null)
        : (looks.length ? h("select", {onchange: (e) => { if (e.target.value) act("/api/plan", {day: date, look_id: Number(e.target.value)}, "planned"); }},
          h("option", {value: ""}, "plan..."), looks.map((l) => h("option", {value: String(l.look_id)}, l.title))) : null)));
  }
  m.append(h("div", {class: "cal"}, cells));
}

async function viewOutfits(m) {
  m.append(h("h3", {}, "Outfit suggestions"));
  const box = h("div", {}, "loading...");
  m.append(box);
  try {
    const o = await api("/api/outfits");
    box.replaceChildren();
    if (o.status !== "available") {
      box.append(h("div", {class: "card"}, h("b", {}, o.status === "unavailable" ? "Outfit engine not connected" : "Outfit engine error"), h("p", {class: "mut"}, o.reason)));
      return;
    }
    box.append(h("p", {class: "mut"}, "Only confirmed garments are used. " + o.dropped_invalid + " invalid suggestion(s) were dropped."));
    const byGroup = Object.fromEntries(S.wardrobe.map((g) => [g.group_id, g]));
    for (const x of o.outfits) box.append(h("div", {class: "card"}, h("b", {}, x.title),
      h("div", {class: "row"}, x.group_ids.map((id) => cut(byGroup[id].cutouts[0]))), h("div", {class: "mut"}, x.rationale)));
  } catch (e) { box.textContent = e.message; }
}

function viewEvidence(m) {
  m.append(h("h3", {}, "How well does it work? (measured, not claimed)"));
  if (!S.evidence.length) m.append(h("p", {class: "mut"}, "No numbers loaded. Run python scripts/build_numbers.py and start the studio with --numbers docs/reports/numbers.json"));
  for (const e of S.evidence) m.append(h("div", {class: "card"}, h("div", {class: "mut"}, e.title), h("div", {style: "font-size:18px;font-weight:600"}, e.value), h("div", {class: "mut"}, e.note)));
}

function viewPrivacy(m) {
  m.append(h("div", {class: "card"}, h("h3", {}, "Privacy-first processing"), h("ul", {},
    h("li", {}, "Faces are detected and blurred before any output is stored; the original photo is not copied into this batch."),
    h("li", {}, "If face detection fails for a photo, processing stops for that photo (shown as stopped)."),
    h("li", {}, "Blurring reduces but does not guarantee anonymity; the recall-first threshold also blurs some non-faces (see Evidence)."))));
  m.append(h("table", {}, h("tr", {}, h("th", {}, "photo"), h("th", {}, "status"), h("th", {}, "faces blurred"), h("th", {}, "garments")),
    S.photos.map((p) => h("tr", {}, h("td", {}, p.photo), h("td", {}, p.status), h("td", {}, p.faces_redacted ?? 0), h("td", {}, p.items ?? 0)))));
  m.append(h("h3", {}, "Audit log (latest first)"), h("p", {}, h("a", {href: "/api/export", target: "_blank"}, "Download all decisions and the audit log (JSON)")));
  m.append(h("table", {}, S.events.map((e) => h("tr", {}, h("td", {}, e.ts), h("td", {}, e.kind), h("td", {}, JSON.stringify(e.payload))))));
}

function render() {
  const nav = $("#nav");
  nav.replaceChildren(...TABS.map(([id, name]) => h("button", {class: id === tab ? "on" : "", onclick: () => { tab = id; render(); }}, name)));
  const m = $("#main");
  m.replaceChildren();
  ({review: viewReview, wardrobe: viewWardrobe, playground: viewPlayground, calendar: viewCalendar, outfits: viewOutfits, evidence: viewEvidence, privacy: viewPrivacy})[tab](m);
  const s = S.stats;
  $("#stats").textContent = s.pending + " to review | " + s.garments_in_wardrobe + " garments in wardrobe | " + s.rejected + " rejected | " + s.faces_blurred + " faces blurred";
}
load().catch((e) => toast(e.message, true));
</script></body></html>
"""