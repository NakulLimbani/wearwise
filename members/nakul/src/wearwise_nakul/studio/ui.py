INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WearWise Studio</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2128;--mut:#667085;--line:#e4e7ec;--acc:#3b5bdb;--ok:#2b8a3e;--bad:#c92a2a;--warn:#e67700}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2229;--ink:#e8ebf0;--mut:#98a2b3;--line:#2d343e;--acc:#748ffc;--ok:#51cf66;--bad:#ff6b6b;--warn:#fcc419}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 24px;border-bottom:1px solid var(--line);background:var(--card);display:flex;gap:22px;align-items:center;flex-wrap:wrap}
h1{font-size:20px;margin:0}h3{margin:18px 0 8px}nav{display:flex;gap:6px;flex-wrap:wrap}a{color:var(--acc)}
nav button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 14px;border-radius:20px;cursor:pointer}
nav button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
main{padding:20px 24px;max-width:1240px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:4px 0}.row.top{align-items:flex-start}
.mut{color:var(--mut)}
.chip{display:inline-block;margin:0 4px 4px 0;padding:2px 9px;border:1px solid var(--line);border-radius:12px;font-size:12px;background:var(--bg);color:var(--ink)}
.chip.bad{border-color:var(--bad);color:var(--bad)}button.chip{cursor:pointer}
.btn{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 12px;border-radius:8px;cursor:pointer}
.btn:disabled{opacity:.45;cursor:not-allowed}.btn.sm{padding:2px 7px;font-size:11px}
.btn.ok{background:var(--ok);border-color:var(--ok);color:#fff}.btn.no{border-color:var(--bad);color:var(--bad)}
.badge{font-size:12px;font-weight:600;padding:2px 8px;border-radius:10px;border:1px solid var(--line)}
.badge.accepted,.badge.relabeled{color:var(--ok);border-color:var(--ok)}.badge.rejected{color:var(--bad);border-color:var(--bad)}
.badge.pending{color:var(--warn);border-color:var(--warn)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--acc)}
.cut{height:120px;max-width:100%;object-fit:contain;background:repeating-conic-gradient(#0000000d 0% 25%,#0000 0% 50%) 50%/16px 16px;border-radius:8px}
.thumb{height:72px;border:2px solid transparent;border-radius:8px;cursor:pointer;background:repeating-conic-gradient(#0000000d 0% 25%,#0000 0% 50%) 50%/12px 12px}
.thumb.on{border-color:var(--acc)}.mini{height:34px;border-radius:4px}.thumb.partial{outline:2px dashed var(--warn);outline-offset:-2px}
.ov{max-height:260px;border-radius:8px}.manq{background:var(--card);border:1px solid var(--line);border-radius:12px}
.look{cursor:pointer}.look:hover{border-color:var(--acc)}
.cal{display:grid;grid-template-columns:repeat(7,1fr);gap:6px}
.day{min-height:120px;border:1px solid var(--line);border-radius:8px;padding:6px;background:var(--card);font-size:12px}
.day select{max-width:100%;font-size:11px}.day.empty{background:transparent;border:none}.day.today{border-color:var(--acc)}
.toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:10px;opacity:0;pointer-events:none;transition:opacity .2s}
.toast.show{opacity:1}.toast.bad{background:var(--bad);color:#fff}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
select,input[type=text],input[type=date],input[type=number]{padding:5px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
</style></head>
<body>
<header><h1>WearWise Studio</h1><nav id="nav"></nav><span id="stats" class="mut"></span></header>
<main id="main"></main><div id="toast" class="toast"></div>
<script>
const $ = (s) => document.querySelector(s);
const TABS = [["review", "Review inbox"], ["wardrobe", "Wardrobe"], ["playground", "Playground"], ["calendar", "Calendar"], ["outfits", "Outfits"], ["evidence", "Evidence"], ["privacy", "Privacy and audit"], ["upload", "Upload"]];
const SLOT_OF = {tops: "top", knitwear: "top", outerwear: "outer", trousers: "bottom", shorts: "bottom", skirts: "bottom", dresses: "full", jumpsuits: "full"};
const SLOTS = [["outer", "Outerwear"], ["top", "Top"], ["bottom", "Bottom"], ["full", "Dress / jumpsuit"]];
// target width, top y, max height inside the 300 x 540 mannequin box
const FIT = {tops: [152, 84, 200], knitwear: [160, 84, 214], outerwear: [178, 80, 236], trousers: [110, 246, 272], shorts: [112, 246, 132], skirts: [118, 246, 190], dresses: [144, 84, 330], jumpsuits: [152, 84, 430]};
let S = null, tab = "review", busy = false, lookTitle = "", lookOcc = "", sel = {}, editingLook = null, editingDay = null, afResult = null;
let cal = new Date(); cal.setDate(1);
const af = {start: "", end: "", mode: "empty", source: "generate", seed: 1, repeat_look_days: 4, repeat_garment_days: 2, outerwear_every: 0, weekday_occasion: "", weekend_occasion: "", pool: null, includePartial: false};
const pending = {}, own = {};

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
const mini = (p) => h("img", {class: "mini", src: "/files/" + p});
const iso = (d) => d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
const addDays = (d, n) => { const x = new Date(d); x.setDate(x.getDate() + n); return x; };
const daysBetween = (a, b) => Math.round((new Date(b + "T00:00:00") - new Date(a + "T00:00:00")) / 86400000);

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
  const attrs = (i.attributes || []).filter((a) => a.status !== "unknown").map((a) => h("span", {class: "chip"},
    a.status === "unknown" ? a.name + ": unknown" : a.name + " " + Number(a.probability).toFixed(2)));
  const label = i.decision === "pending" ? "needs review" : (i.decision === "relabeled" ? "relabeled to " + i.final_class : i.decision);
  const accept = () => act("/api/review", {item_id: i.item_id, action: sel2.value === i.garment_class ? "accept" : "relabel",
    garment_class: sel2.value, ownership_confirmed: chk.checked}, "saved");
  return h("div", {class: "card"}, cut(i.cutout),
    h("div", {class: "row"}, h("span", {class: "badge " + i.decision}, label), h("span", {class: "mut"}, "model score " + i.score.toFixed(2))),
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
  m.append(h("h3", {}, "Wardrobe (" + S.wardrobe.length + " garments)"),
    h("p", {class: "mut"}, "Each garment shows its most complete view (flat-lay, then hanger, then worn)."));
  if (!S.wardrobe.length) m.append(h("p", {class: "mut"}, "Empty: confirm some garments first."));
  m.append(h("div", {class: "grid"}, S.wardrobe.map((g) => h("div", {class: "card"}, cut(g.display),
    h("b", {}, g.classes.join(" / ")), h("div", {class: "mut"}, g.members.length + " photo" + (g.members.length > 1 ? "s" : "")), g.partial ? h("span", {class: "chip bad"}, "worn view only: may be cut off") : null))));
}

// ---- mannequin: garments are scaled to the body and anchored, not stuck on --------------------------
const BB = {};
let bbTimer = null;
function bboxOf(url) {
  if (BB[url]) return BB[url].ready ? BB[url] : null;
  BB[url] = {ready: false};
  const im = new Image();
  im.onload = () => {
    const c = document.createElement("canvas");
    c.width = im.naturalWidth; c.height = im.naturalHeight;
    const g = c.getContext("2d", {willReadFrequently: true});
    g.drawImage(im, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    let x0 = c.width, y0 = c.height, x1 = -1, y1 = -1;
    for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) {
      if (d[(y * c.width + x) * 4 + 3] > 24) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    }
    BB[url] = x1 < 0 ? {ready: true, x: 0, y: 0, w: c.width, h: c.height, W: c.width, H: c.height}
                     : {ready: true, x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, W: c.width, H: c.height};
    clearTimeout(bbTimer);
    bbTimer = setTimeout(() => { if (tab === "playground") render(); }, 60);
  };
  im.src = url;
  return null;
}
function wearSvg(url, cls) {
  const bb = bboxOf(url);
  if (!bb) return null;
  const [tw, ty, mh] = FIT[cls] || FIT.tops;
  const s = Math.min(tw / bb.w, mh / bb.h), w = bb.w * s, hh = bb.h * s;
  return sv("svg", {x: 150 - w / 2, y: ty, width: w, height: hh, viewBox: bb.x + " " + bb.y + " " + bb.w + " " + bb.h,
    preserveAspectRatio: "xMidYMin meet", style: "filter:drop-shadow(0 3px 4px rgba(0,0,0,.35))"},
    sv("image", {href: url, x: 0, y: 0, width: bb.W, height: bb.H}));
}
function mannequin(byGroup) {
  const node = (slot) => { const g = sel[slot] && byGroup[sel[slot]]; return g ? wearSvg("/files/" + g.display, g.classes[0]) : null; };
  const skin = "#c7ccd5", skin2 = "#b9bfc9";
  return sv("svg", {viewBox: "0 0 300 540", width: 270, class: "manq"},
    sv("ellipse", {cx: 150, cy: 530, rx: 70, ry: 7, fill: "#00000022"}),
    sv("path", {d: "M108 284 L148 284 L142 400 L138 504 Q138 516 126 516 Q114 516 114 504 L110 400 Z", fill: skin2}),
    sv("path", {d: "M152 284 L192 284 L190 400 L186 504 Q186 516 174 516 Q162 516 162 504 L158 400 Z", fill: skin2}),
    sv("path", {d: "M96 90 Q74 100 68 160 L60 262 Q58 272 70 274 Q82 274 84 262 L100 170 Z", fill: skin2}),
    sv("path", {d: "M204 90 Q226 100 232 160 L240 262 Q242 272 230 274 Q218 274 216 262 L200 170 Z", fill: skin2}),
    sv("path", {d: "M96 88 Q150 76 204 88 L196 150 Q192 205 186 250 L192 286 L108 286 L114 250 Q108 205 104 150 Z", fill: skin}),
    sv("rect", {x: 140, y: 60, width: 20, height: 24, rx: 6, fill: skin}),
    sv("circle", {cx: 150, cy: 40, r: 24, fill: skin}),
    node("bottom"), node("full"), node("top"), node("outer"));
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
  for (const g of S.wardrobe) { if (g.partial && !af.includePartial) continue; const s = SLOT_OF[g.classes[0]]; if (s) by[s].push(g.group_id); }
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const canSep = by.top.length && by.bottom.length, canFull = by.full.length;
  if (!canSep && !canFull) { toast("Confirm a top and a bottom (or a dress) first", true); return; }
  sel = {};
  if (canFull && (!canSep || Math.random() < 0.3)) sel.full = pick(by.full);
  else { sel.top = pick(by.top); sel.bottom = pick(by.bottom); }
  if (by.outer.length && Math.random() < 0.4) sel.outer = pick(by.outer);
  render();
}
function loadLook(l) {
  const by = Object.fromEntries(S.wardrobe.map((g) => [g.group_id, g]));
  sel = {};
  for (const gid of l.group_ids) { const g = by[gid]; if (g) sel[SLOT_OF[g.classes[0]]] = gid; }
  lookTitle = l.title; lookOcc = l.occasion || ""; editingLook = l.look_id;
  tab = "playground"; render(); window.scrollTo({top: 0, behavior: "smooth"});
}
async function saveLook(asNew) {
  if (busy) return;
  busy = true;
  try {
    const body = {title: lookTitle, item_ids: Object.keys(sel).filter((k) => sel[k]).map((k) => sel[k]), occasion: lookOcc};
    let id = editingLook, msg = "look saved";
    if (editingLook && !asNew) { await api("/api/look", Object.assign({action: "update", look_id: editingLook}, body)); msg = "look updated"; }
    else { const r = await api("/api/look", Object.assign({action: "save"}, body)); id = r.result.look_id; editingLook = id; }
    if (editingDay) { await api("/api/plan", {day: editingDay, look_id: id}); msg = "saved and planned for " + editingDay; editingDay = null; }
    toast(msg);
    await load();
  } catch (e) { toast(e.message, true); } finally { busy = false; }
}
function viewPlayground(m) {
  const byGroup = Object.fromEntries(S.wardrobe.map((g) => [g.group_id, g]));
  for (const k of Object.keys(sel)) if (sel[k] && !byGroup[sel[k]]) delete sel[k];
  const need = problems();

  const categories = S.classes.filter((category) =>
    S.wardrobe.some((g) => g.classes[0] === category && SLOT_OF[category])
  );

  const pickers = categories.map((category) => {
    const slot = SLOT_OF[category];
    const opts = S.wardrobe.filter((g) => g.classes[0] === category);
    const label = category.charAt(0).toUpperCase() + category.slice(1);

    return h("div", {class: "card"}, h("b", {}, label + " (" + opts.length + ")"),
      h("div", {class: "row"}, opts.length ? opts.map((g) => h("img", {
        class: "thumb" + (sel[slot] === g.group_id ? " on" : "") + (g.partial ? " partial" : ""),
        src: "/files/" + g.display,
        title: g.classes.join(" / "),
        onclick: () => pickSlot(slot, g.group_id)
      })) : h("span", {class: "mut"}, "none confirmed yet")));
  });

  const title = h("input", {type: "text", placeholder: "name this look", value: lookTitle, oninput: (e) => { lookTitle = e.target.value; }});
  const occ = h("select", {onchange: (e) => { lookOcc = e.target.value; }}, h("option", {value: ""}, "occasion (optional)"),
    S.occasions.map((o) => h("option", {value: o, selected: o === lookOcc}, o)));
  const banner = editingDay ? h("div", {class: "chip bad"}, "editing " + editingDay + ": saving plans this look for that day")
    : (editingLook ? h("div", {class: "chip"}, "editing saved look #" + editingLook) : null);
  const saveBtns = editingDay ? [h("button", {class: "btn ok", disabled: need.length > 0, onclick: () => saveLook(true)}, "Save and plan for " + editingDay)]
    : (editingLook ? [h("button", {class: "btn ok", disabled: need.length > 0, onclick: () => saveLook(false)}, "Update look"),
        h("button", {class: "btn", disabled: need.length > 0, onclick: () => saveLook(true)}, "Save as new")]
      : [h("button", {class: "btn ok", disabled: need.length > 0, onclick: () => saveLook(true)}, "Save look")]);
  const actions = h("div", {class: "row"}, title, occ,
    h("button", {class: "btn", onclick: randomLook}, "Random valid look"),
    h("button", {class: "btn", onclick: () => { sel = {}; editingLook = null; editingDay = null; lookTitle = ""; lookOcc = ""; render(); }}, "Clear"), saveBtns);
  m.append(h("div", {class: "row top"},
    h("div", {}, mannequin(byGroup), h("p", {class: "mut", style: "max-width:270px"}, "2D preview: garments are scaled and anchored to a body outline. Sleeve and hem lengths come from the photo. Not a try-on and not 3D.")),
    h("div", {style: "flex:1;min-width:320px"}, banner, need.length ? h("p", {class: "mut"}, need.join("; ")) : null, actions,
      h("p", {class: "mut"}, "Random valid look follows the structural rules only; it is not a style recommendation."), pickers)));
  m.append(h("h3", {}, "Saved looks (" + S.looks.length + "): click one to open it above"));
  for (const l of S.looks) m.append(h("div", {class: "card row look", onclick: () => loadLook(l)}, l.cutouts.map(mini), h("b", {}, l.title),
    l.occasion ? h("span", {class: "chip"}, l.occasion) : null, l.source === "auto" ? h("span", {class: "chip"}, "auto") : null,
    l.valid ? null : h("span", {class: "chip bad"}, "a garment changed or was removed"),
    h("button", {class: "btn no sm", onclick: (e) => { e.stopPropagation(); act("/api/look", {action: "delete", look_id: l.look_id}, "look deleted"); }}, "Delete")));
}

// ---- calendar -------------------------------------------------------------------------------------
function preset(name) {
  const t = new Date(); t.setHours(0, 0, 0, 0);
  const dow = (t.getDay() + 6) % 7;
  let a, b;
  if (name === "next7") { a = t; b = addDays(t, 6); }
  else if (name === "thisweek") { a = addDays(t, -dow); b = addDays(a, 6); }
  else if (name === "nextweek") { a = addDays(t, 7 - dow); b = addDays(a, 6); }
  else if (name === "thismonth") { a = new Date(t.getFullYear(), t.getMonth(), 1); b = new Date(t.getFullYear(), t.getMonth() + 1, 0); }
  else if (name === "nextmonth") { a = new Date(t.getFullYear(), t.getMonth() + 1, 1); b = new Date(t.getFullYear(), t.getMonth() + 2, 0); }
  else if (name === "restyear") { a = t; b = new Date(t.getFullYear(), 11, 31); }
  else { a = t; b = addDays(t, 364); }
  af.start = iso(a); af.end = iso(b); afResult = null; render();
}
const afBody = (apply) => ({start: af.start, end: af.end, mode: af.mode, source: af.source, seed: af.seed, repeat_look_days: af.repeat_look_days,
  repeat_garment_days: af.repeat_garment_days, outerwear_every: af.outerwear_every, weekday_occasion: af.weekday_occasion,
  weekend_occasion: af.weekend_occasion, pool: af.pool, include_partial: af.includePartial, apply: apply});
async function runAutofill(apply) {
  if (busy) return;
  if (!af.start || !af.end) { toast("choose a date range first", true); return; }
  busy = true;
  try {
    const r = await api("/api/autofill", afBody(apply));
    afResult = apply ? null : r.result;
    toast((apply ? "planned " : "preview: ") + r.result.filled + " day(s)");
    if (apply) await load(); else render();
  } catch (e) { toast(e.message, true); } finally { busy = false; }
}
function clearRange() {
  if (!af.start || !af.end) { toast("choose a date range first", true); return; }
  if (window.confirm("Clear all plans in this range? Worn history is kept.")) act("/api/plan_clear", {start: af.start, end: af.end}, "plans cleared");
}
function afPreview() {
  const rows = afResult.proposals.map((p) => h("tr", {}, h("td", {}, p.day),
    h("td", {}, h("div", {class: "row"}, (p.cutouts || []).map(mini))),
    h("td", {}, p.group_ids ? p.title + (p.occasion ? " | " + p.occasion : "") : (p.problem || "")),
    h("td", {}, p.relaxed ? h("span", {class: "chip bad"}, "repeat rule relaxed") : "")));
  return h("div", {}, h("p", {class: "mut"}, afResult.filled + " day(s) would be filled, " + afResult.skipped + " skipped; " + afResult.days_considered +
    " of " + afResult.days_in_range + " days considered (worn days are never changed). Nothing is saved until you press Apply."), h("table", {}, rows));
}
function afPanel() {
  const num = (key) => h("input", {type: "number", value: af[key], min: 0, style: "width:56px", onchange: (e) => { af[key] = Number(e.target.value); }});
  const dsel = (key, opts) => h("select", {onchange: (e) => { af[key] = e.target.value; afResult = null; }}, opts.map(([v, t]) => h("option", {value: v, selected: af[key] === v}, t)));
  const occOpts = [["", "any"]].concat(S.occasions.map((o) => [o, o]));
  const presets = [["next7", "Next 7 days"], ["thisweek", "This week"], ["nextweek", "Next week"], ["thismonth", "This month"], ["nextmonth", "Next month"], ["restyear", "Rest of year"], ["year", "Next 12 months"]];
  const cur = new Set(af.pool === null ? S.wardrobe.filter((g) => af.includePartial || !g.partial).map((g) => g.group_id) : af.pool);
  const toggle = (id) => { const s = new Set(cur); if (s.has(id)) s.delete(id); else s.add(id); af.pool = [...s]; afResult = null; render(); };
  const chips = S.wardrobe.map((g) => h("img", {class: "thumb" + (cur.has(g.group_id) ? " on" : "") + (g.partial ? " partial" : ""), src: "/files/" + g.display, title: g.classes.join(" / "), onclick: () => toggle(g.group_id)}));
  return h("div", {class: "card"}, h("b", {}, "Autofill the plan"),
    h("div", {class: "row"}, presets.map(([k, t]) => h("button", {class: "btn", onclick: () => preset(k)}, t))),
    h("div", {class: "row"}, "from ", h("input", {type: "date", value: af.start, onchange: (e) => { af.start = e.target.value; afResult = null; }}),
      " to ", h("input", {type: "date", value: af.end, onchange: (e) => { af.end = e.target.value; afResult = null; }}),
      dsel("mode", [["empty", "only empty days"], ["replace", "replace plans"]]),
      dsel("source", [["generate", "generate looks from the selected garments"], ["saved", "rotate my saved looks"]])),
    h("div", {class: "row"}, "weekdays ", dsel("weekday_occasion", occOpts), " weekends ", dsel("weekend_occasion", occOpts),
      " | same look not within ", num("repeat_look_days"), " days | same garment not within ", num("repeat_garment_days"),
      " days | outerwear every ", num("outerwear_every"), " days (0 = never)"),
    h("div", {class: "mut"}, "Occasion tags only filter your saved looks; generated looks are labeled with the tag but chosen by the rotation rules, not by style."), h("label", {class: "mut"}, h("input", {type: "checkbox", checked: af.includePartial, onchange: (e) => { af.includePartial = e.target.checked; afResult = null; render(); }}), " include garments seen only while worn (dashed outline: may be cut off)"), h("div", {class: "mut"}, "Garments used by autofill (click to include or exclude):"), h("div", {class: "row"}, chips),
    h("div", {class: "row"}, h("button", {class: "btn", onclick: () => { af.pool = null; afResult = null; render(); }}, "all garments"),
      h("button", {class: "btn", onclick: () => runAutofill(false)}, "Preview"),
      h("button", {class: "btn", onclick: () => { af.seed += 1; runAutofill(false); }}, "Reshuffle"),
      h("button", {class: "btn ok", onclick: () => runAutofill(true)}, "Apply to calendar"),
      h("button", {class: "btn no", onclick: clearRange}, "Clear range")),
    afResult ? afPreview() : null);
}
function usageCard() {
  const cnt = {}, byLook = Object.fromEntries(S.looks.map((l) => [l.look_id, l]));
  for (const w of S.worn) { const l = byLook[w.look_id]; if (l) for (const g of l.group_ids) cnt[g] = (cnt[g] || 0) + 1; }
  const rows = S.wardrobe.map((g) => [g, cnt[g.group_id] || 0]).sort((a, b) => b[1] - a[1]);
  const never = rows.filter((r) => r[1] === 0).length;
  const top = rows.filter((r) => r[1] > 0).slice(0, 5);
  return h("div", {class: "card"}, h("b", {}, "Wardrobe usage (from the worn log)"),
    h("p", {class: "mut"}, rows.length + " garments, " + never + " never marked as worn."),
    h("div", {class: "row"}, top.length ? top.map((r) => h("span", {}, mini(r[0].display), " " + r[1] + "x")) : h("span", {class: "mut"}, "nothing worn yet")));
}
function viewCalendar(m) {
  const looks = S.looks.filter((l) => l.valid);
  const byLook = Object.fromEntries(S.looks.map((l) => [l.look_id, l]));
  const today = iso(new Date());
  m.append(h("div", {class: "row"},
    h("button", {class: "btn", onclick: () => { cal.setMonth(cal.getMonth() - 1); render(); }}, "<"),
    h("b", {}, cal.toLocaleString("default", {month: "long", year: "numeric"})),
    h("button", {class: "btn", onclick: () => { cal.setMonth(cal.getMonth() + 1); render(); }}, ">"),
    h("a", {href: "/api/calendar.ics", download: "wearwise_plan.ics"}, "Export plan (.ics)")),
    h("p", {class: "mut"}, "A plan is only a plan: nothing counts as worn until you mark it. Looks use confirmed garments only."));
  m.append(afPanel());
  const cells = [];
  for (let i = 0; i < new Date(cal.getFullYear(), cal.getMonth(), 1).getDay(); i++) cells.push(h("div", {class: "day empty"}));
  const n = new Date(cal.getFullYear(), cal.getMonth() + 1, 0).getDate();
  for (let d = 1; d <= n; d++) {
    const date = iso(new Date(cal.getFullYear(), cal.getMonth(), d));
    const p = S.plan[date], look = p ? byLook[p.look_id] : null;
    const wornHere = S.worn.filter((w) => w.day === date);
    const recent = look ? S.worn.find((w) => w.look_id === look.look_id && daysBetween(w.day, date) > 0 && daysBetween(w.day, date) <= 3) : null;
    const reroll = () => act("/api/autofill", Object.assign(afBody(true), {start: date, end: date, mode: "replace", seed: Math.floor(Math.random() * 1000000)}), "new look planned");
    const replace = h("select", {onchange: (e) => { if (e.target.value) act("/api/plan", {day: date, look_id: Number(e.target.value)}, look ? "replaced" : "planned"); }},
      h("option", {value: ""}, look ? "replace..." : "plan..."), looks.map((l) => h("option", {value: String(l.look_id)}, l.title)));
    cells.push(h("div", {class: "day" + (date === today ? " today" : "")}, h("b", {}, d),
      look ? h("div", {}, h("span", {class: "chip"}, look.title), h("div", {class: "row"}, look.cutouts.slice(0, 4).map(mini))) : null,
      recent ? h("div", {class: "chip bad"}, "worn " + daysBetween(recent.day, date) + " day(s) before") : null,
      wornHere.map((w) => h("div", {class: "chip"}, "worn: " + (byLook[w.look_id] ? byLook[w.look_id].title : "look #" + w.look_id))),
      look ? h("div", {class: "row"},
        h("button", {class: "btn sm", onclick: () => { editingDay = date; loadLook(look); }}, "Edit"),
        h("button", {class: "btn sm", onclick: reroll}, "Reroll"),
        h("button", {class: "btn sm", onclick: () => act("/api/plan", {day: date, look_id: null}, "plan cleared")}, "Clear"),
        date <= today ? h("button", {class: "btn sm ok", onclick: () => act("/api/worn", {day: date, look_id: look.look_id}, "marked as worn")}, "Worn") : null) : null,
      looks.length ? replace : null));
  }
  m.append(h("div", {class: "cal"}, cells), usageCard());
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
      h("div", {class: "row"}, x.group_ids.map((id) => cut(byGroup[id].display))), h("div", {class: "mut"}, x.rationale)));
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
let jobsCache = null, jobsTimer = null, wasActive = false;
async function refreshJobs() {
  try { jobsCache = await api("/api/jobs"); } catch (e) { jobsCache = {enabled: false, jobs: []}; }
  const active = jobsCache.jobs.some((j) => j.status === "queued" || j.status === "running");
  if (tab === "upload") render();
  if (active) { wasActive = true; clearTimeout(jobsTimer); jobsTimer = setTimeout(refreshJobs, 2000); }
  else if (wasActive) { wasActive = false; await load(); toast("processing finished: new items are at the bottom of the Review inbox"); }
}
async function uploadFiles(files, consent) {
  if (!consent) { toast("tick the consent box first", true); return; }
  if (!files.length) { toast("choose at least one photo", true); return; }
  let accepted = 0;
  for (const f of files) {
    try {
      const r = await fetch("/api/upload", {method: "POST", body: f, headers: {"Content-Type": f.type || "image/jpeg",
        "X-Filename": encodeURIComponent(f.name), "X-Upload-Consent": "confirmed"}});
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.statusText);
      accepted += 1;
    } catch (e) { toast(f.name + ": " + e.message, true); }
  }
  if (accepted === 0) return;
  wasActive = true;
  refreshJobs();
}
function viewUpload(m) {
  if (!S.upload_enabled) {
    m.append(h("div", {class: "card"}, h("b", {}, "Uploads are not enabled"), h("p", {class: "mut"},
      "Start with: wearwise-nakul studio live --batch <folder> --checkpoint <rf-detr .pth> --yunet-model <onnx>")));
    return;
  }
  if (jobsCache === null) refreshJobs();
  const chk = h("input", {type: "checkbox"});
  const inp = h("input", {type: "file", accept: "image/jpeg,image/png,image/webp", multiple: true});
  m.append(h("div", {class: "card"}, h("h3", {}, "Add photos"),
    h("ol", {class: "mut"}, h("li", {}, "Faces are detected and blurred first. If that step fails, the photo is dropped."),
      h("li", {}, "Garments are found and cut out from the blurred copy. Everything runs on this computer."),
      h("li", {}, "The original is deleted as soon as processing ends (success or failure). New items need your review.")),
    h("label", {}, chk, " I own these photos or have permission, and anyone recognisable agrees. Blurring does not guarantee anonymity."),
    h("div", {class: "row"}, inp, h("button", {class: "btn ok", onclick: () => uploadFiles(Array.from(inp.files), chk.checked)}, "Upload and process"))));
  const jobs = (jobsCache && jobsCache.jobs) || [];
  m.append(h("h3", {}, "Processing queue"));
  if (!jobs.length) m.append(h("p", {class: "mut"}, "No uploads yet."));
  else m.append(h("table", {}, h("tr", {}, h("th", {}, "file"), h("th", {}, "status"), h("th", {}, "stage"), h("th", {}, "garments"), h("th", {}, "error")),
    jobs.map((j) => h("tr", {}, h("td", {}, j.filename), h("td", {}, j.status), h("td", {}, j.stage), h("td", {}, j.items), h("td", {}, j.error)))));
}
function render() {
  $("#nav").replaceChildren(...TABS.map(([id, name]) => h("button", {class: id === tab ? "on" : "", onclick: () => { tab = id; render(); }}, name)));
  const m = $("#main");
  m.replaceChildren();
  ({review: viewReview, wardrobe: viewWardrobe, playground: viewPlayground, calendar: viewCalendar, outfits: viewOutfits, evidence: viewEvidence, privacy: viewPrivacy, upload: viewUpload})[tab](m);
  const s = S.stats;
  $("#stats").textContent = s.pending + " to review | " + s.garments_in_wardrobe + " garments in wardrobe | " + s.rejected + " rejected | " + s.faces_blurred + " faces blurred";
}
load().catch((e) => toast(e.message, true));
</script></body></html>
"""