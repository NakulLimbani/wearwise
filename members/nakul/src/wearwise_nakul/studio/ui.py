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
.chip{display:inline-block;padding:2px 9px;border:1px solid var(--line);border-radius:12px;font-size:12px;background:var(--bg);color:var(--ink)}
.chip.bad{border-color:var(--bad);color:var(--bad)}button.chip{cursor:pointer}
.btn{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 12px;border-radius:8px;cursor:pointer}
.btn.ok{background:var(--ok);border-color:var(--ok);color:#fff}.btn.no{border-color:var(--bad);color:var(--bad)}
.badge{font-size:12px;font-weight:600;padding:2px 8px;border-radius:10px;border:1px solid var(--line)}
.badge.accepted,.badge.relabeled{color:var(--ok);border-color:var(--ok)}.badge.rejected{color:var(--bad);border-color:var(--bad)}
.badge.pending{color:var(--warn);border-color:var(--warn)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--acc)}
.cut{height:120px;max-width:100%;object-fit:contain;background:repeating-conic-gradient(#0000000d 0% 25%,#0000 0% 50%) 50%/16px 16px;border-radius:8px}
.ov{max-height:260px;border-radius:8px}
.toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:10px;opacity:0;pointer-events:none;transition:opacity .2s}
.toast.show{opacity:1}.toast.bad{background:var(--bad);color:#fff}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
select{padding:4px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
</style></head>
<body>
<header><h1>WearWise Studio</h1><nav id="nav"></nav><span id="stats" class="mut"></span></header>
<main id="main"></main><div id="toast" class="toast"></div>
<script>
const $ = (s) => document.querySelector(s);
const TABS = [["review", "Review inbox"], ["wardrobe", "Wardrobe"], ["outfits", "Outfits"], ["evidence", "Evidence"], ["privacy", "Privacy and audit"]];
let S = null, tab = "review";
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
  try { await api(path, body); if (okMsg) toast(okMsg); await load(); }
  catch (e) { toast(e.message, true); }
}
async function load() { S = await api("/api/state"); render(); }
const cut = (p) => h("img", {class: "cut", src: "/files/" + p, loading: "lazy"});

function itemCard(i) {
  const cls = pending[i.item_id] || i.final_class;
  const sel = h("select", {onchange: (e) => { pending[i.item_id] = e.target.value; }},
    S.classes.map((c) => h("option", {value: c, selected: c === cls}, c)));
  const chk = h("input", {type: "checkbox", checked: !!(own[i.item_id] ?? i.ownership_confirmed),
    onchange: (e) => { own[i.item_id] = e.target.checked; }});
  const alts = (i.alternatives || []).map((a) => h("button", {class: "chip", title: "use this label",
    onclick: () => { pending[i.item_id] = a.garment_class; render(); }}, a.garment_class + " " + a.score));
  const attrs = (i.attributes || []).map((a) => h("span", {class: "chip"},
    a.status === "unknown" ? a.name + ": unknown" : a.name + " " + Number(a.probability).toFixed(2)));
  const label = i.decision === "pending" ? "needs review" : (i.decision === "relabeled" ? "relabeled to " + i.final_class : i.decision);
  const accept = () => act("/api/review", {item_id: i.item_id, action: sel.value === i.garment_class ? "accept" : "relabel",
    garment_class: sel.value, ownership_confirmed: chk.checked}, "saved");
  return h("div", {class: "card"}, cut(i.cutout),
    h("div", {class: "row"}, h("span", {class: "badge " + i.decision}, label),
      h("span", {class: "mut"}, "model score " + i.score.toFixed(2))),
    h("div", {class: "bar"}, h("i", {style: "width:" + Math.round(i.score * 100) + "%"})),
    h("div", {}, sel), alts.length ? h("div", {class: "mut"}, "other labels: ", alts) : null,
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
    h("li", {}, "Blurring reduces but does not guarantee anonymity; detector recall and leak rates are in Evidence."))));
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
  ({review: viewReview, wardrobe: viewWardrobe, outfits: viewOutfits, evidence: viewEvidence, privacy: viewPrivacy})[tab](m);
  const s = S.stats;
  $("#stats").textContent = s.pending + " to review | " + s.garments_in_wardrobe + " garments in wardrobe | " + s.rejected + " rejected | " + s.faces_blurred + " faces blurred";
}
load().catch((e) => toast(e.message, true));
</script></body></html>
"""