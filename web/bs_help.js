// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
// Quick help for every node of the pack: a "?" on the node's title bar opens a small panel with how to use it.
// The text is the node's page in docs/<node>.md, the same page ComfyUI's node info panel shows.
// The task prompts also show, on the node, the references the chosen task takes, and add that task's own help to the panel.
// Nothing here touches a value, a link or what the node computes: the boxes it adds are never saved with the workflow.
// The same file ships in every Bone-Studio pack: each copy serves only the nodes of the pack it was loaded from.
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// The pack this copy belongs to: the folder ComfyUI serves it from, /extensions/<folder>/bs_help.js.
const FOLDER = decodeURIComponent(new URL(".", import.meta.url).pathname.split("/").filter(Boolean).pop() ?? "");
const TYPES = new Set(); // the node types of this pack

function ownsDefinition(nodeData) {
  const module = nodeData?.python_module ?? "";
  return !!FOLDER && (module === `custom_nodes.${FOLDER}` || module.startsWith(`custom_nodes.${FOLDER}.`));
}

function owns(node) {
  return !!node && TYPES.has(node.comfyClass ?? node.type);
}
const DOCS = new URL("./docs/", import.meta.url);
const TASKS = new Map(); // node type -> { task: { refs, help } }
const NAMES = new Map(); // node type -> { task: { field: name shown, with the picture it describes } }
const pages = new Map(); // node type -> Promise<string>
const REFS = "bs_task_refs";
const ICON = 14;
const MARGIN = 6;

function pageOf(type) {
  if (!pages.has(type)) {
    pages.set(
      type,
      fetch(new URL(`${type}.md`, DOCS))
        .then((r) => (r.ok ? r.text() : ""))
        .catch(() => "")
    );
  }
  return pages.get(type);
}

// ── markdown: ComfyUI's own renderer when it has one, otherwise a small one for headings, lists, bold, code
function escape(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function inline(text) {
  return escape(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>");
}

function render(markdown) {
  if (app.extensionManager?.renderMarkdownToHtml) {
    try {
      return app.extensionManager.renderMarkdownToHtml(markdown);
    } catch (error) {
      /* fall back to the small renderer */
    }
  }
  const out = [];
  let list = null;
  let code = null;
  const close = () => {
    if (list) out.push(`</${list}>`);
    list = null;
  };
  for (const line of markdown.split("\n")) {
    if (line.startsWith("```")) {
      if (code === null) {
        close();
        code = [];
      } else {
        out.push(`<pre>${escape(code.join("\n"))}</pre>`);
        code = null;
      }
      continue;
    }
    if (code !== null) {
      code.push(line);
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const number = line.match(/^\s*\d+\.\s+(.*)$/);
    if (heading) {
      close();
      out.push(`<h${heading[1].length + 1}>${inline(heading[2])}</h${heading[1].length + 1}>`);
    } else if (bullet || number) {
      const kind = bullet ? "ul" : "ol";
      if (list !== kind) {
        close();
        out.push(`<${kind}>`);
        list = kind;
      }
      out.push(`<li>${inline((bullet || number)[1])}</li>`);
    } else if (line.trim()) {
      close();
      out.push(`<p>${inline(line)}</p>`);
    } else {
      close();
    }
  }
  close();
  if (code !== null) out.push(`<pre>${escape(code.join("\n"))}</pre>`);
  return out.join("\n");
}

// ── the panel
function style() {
  if (document.getElementById("bs-help-style")) return;
  const tag = document.createElement("style");
  tag.id = "bs-help-style";
  tag.textContent = `
    .bs-help { position: fixed; z-index: 1000; width: 440px; max-height: 70vh; display: flex; flex-direction: column;
      background: var(--comfy-menu-bg, #202020); color: var(--fg-color, #ddd); border: 1px solid var(--border-color, #555);
      border-radius: 8px; box-shadow: 0 6px 24px rgba(0,0,0,.45); font: 13px/1.5 system-ui, sans-serif; resize: both; overflow: hidden; }
    .bs-help-bar { display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-bottom: 1px solid var(--border-color, #555);
      font-weight: 600; cursor: move; user-select: none; }
    .bs-help-bar span { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .bs-help-bar button { background: none; border: 0; color: inherit; font-size: 16px; cursor: pointer; padding: 0 2px; }
    .bs-help-body { overflow: auto; padding: 4px 14px 12px; }
    .bs-help-body h2 { font-size: 15px; margin: 10px 0 4px; } .bs-help-body h3 { font-size: 13px; margin: 12px 0 4px; }
    .bs-help-body h4 { font-size: 13px; margin: 10px 0 4px; } .bs-help-body p { margin: 4px 0; }
    .bs-help-body ul, .bs-help-body ol { margin: 4px 0; padding-left: 20px; } .bs-help-body li { margin: 2px 0; display: list-item; }
    .bs-help-body ul { list-style: disc outside; } .bs-help-body ol { list-style: decimal outside; }
    .bs-help-body code { font-size: 12px; } .bs-help-body pre { white-space: pre-wrap; font-size: 12px; margin: 6px 0;
      padding: 6px 8px; border-radius: 6px; background: rgba(127,127,127,.12); }
    .bs-help-task { margin-top: 10px; padding-top: 4px; border-top: 1px dashed var(--border-color, #555); }
    .bs-help-btn { color: orange; font-weight: bold; font-size: 14px; cursor: pointer; padding: 2px 5px; margin-right: 14px; line-height: 1;
      user-select: none; flex-shrink: 0; position: relative; z-index: 40; }
  `;
  document.head.appendChild(tag);
}

let panel = null;

function closePanel() {
  panel?.element.remove();
  panel = null;
}

function taskOf(node) {
  return node.widgets?.find((w) => w.name === "task")?.value;
}

async function openPanel(node, x, y) {
  if (panel?.node === node) return closePanel();
  closePanel();
  style();
  const type = node.comfyClass ?? node.type;
  const element = document.createElement("div");
  element.className = "bs-help";
  element.innerHTML = `<div class="bs-help-bar"><span></span><button title="Close">×</button></div><div class="bs-help-body">…</div>`;
  element.querySelector(".bs-help-bar span").textContent = (node.title || type).replace(/\s*\[Bone-Studio\]$/, "");
  element.querySelector("button").addEventListener("click", closePanel);
  const width = 440;
  element.style.left = `${Math.max(8, Math.min(x, window.innerWidth - width - 8))}px`;
  element.style.top = `${Math.max(8, Math.min(y, window.innerHeight - 200))}px`;
  drag(element);
  document.body.appendChild(element);
  panel = { node, element };

  const body = element.querySelector(".bs-help-body");
  const page = await pageOf(type);
  const tasks = TASKS.get(type);
  const task = tasks?.[taskOf(node)];
  let html = page ? render(page) : `<p>${escape(node.constructor?.nodeData?.description || "")}</p>`;
  if (task?.help) html += `<div class="bs-help-task">${render(task.help)}</div>`;
  if (panel?.element === element) body.innerHTML = html;
}

function drag(element) {
  const bar = element.querySelector(".bs-help-bar");
  bar.addEventListener("pointerdown", (event) => {
    if (event.target.tagName === "BUTTON") return;
    const dx = event.clientX - element.offsetLeft;
    const dy = event.clientY - element.offsetTop;
    const move = (e) => {
      element.style.left = `${e.clientX - dx}px`;
      element.style.top = `${e.clientY - dy}px`;
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
}

// ── the references of the chosen task, on the node
function showReferences(node) {
  const tasks = TASKS.get(node.comfyClass ?? node.type);
  if (!tasks || !node.widgets) return;
  const task = taskOf(node);
  const text = tasks[task]?.refs ?? "";
  // The node interface shows a field's id under a task menu; give it the name that says which picture it describes.
  const names = NAMES.get(node.comfyClass ?? node.type)?.[task] ?? {};
  for (const w of node.widgets) {
    const field = w.name?.startsWith("task.") ? w.name.slice(5) : null;
    if (field && names[field] && w.label !== names[field]) w.label = names[field];
  }
  let widget = node.widgets.find((w) => w.name === REFS);
  if (!widget) {
    widget = ComfyWidgets["STRING"](node, REFS, ["STRING", { multiline: true }], app).widget;
    widget.label = "references of this task";
    widget.options = widget.options || {};
    widget.options.serialize = false;
    widget.options.read_only = true;
    widget.serialize = false;
    if (widget.inputEl) {
      widget.inputEl.readOnly = true;
      widget.inputEl.style.opacity = "0.85";
      widget.inputEl.style.fontFamily = "monospace";
      widget.inputEl.style.fontSize = "11px";
    }
  }
  if (widget.value === text) return app.graph?.setDirtyCanvas(true, true);
  const lines = text.split("\n").reduce((n, line) => n + 1 + Math.floor(line.length / 60), 0);
  const height = 26 + Math.min(12, Math.max(2, lines)) * 15;
  widget.options.getMinHeight = () => height;
  widget.value = text;
  requestAnimationFrame(() => {
    const wanted = node.computeSize();
    node.setSize([Math.max(node.size[0], wanted[0], 420), Math.max(node.size[1], wanted[1])]);
    app.graph?.setDirtyCanvas(true, true);
  });
}

function watchTask(node) {
  // A workflow being loaded fills the node right after it is created: wait for that, then follow every change of the task.
  setTimeout(() => {
    showReferences(node);
    const menu = node.widgets?.find((w) => w.name === "task");
    if (!menu || menu.__bsWatched) return;
    menu.__bsWatched = true;
    const callback = menu.callback;
    menu.callback = function () {
      const r = callback?.apply(this, arguments);
      setTimeout(() => showReferences(node), 0);
      return r;
    };
  }, 0);
}

// ── the "?" on the classic canvas
function addCanvasIcon(nodeType) {
  const draw = nodeType.prototype.onDrawForeground;
  nodeType.prototype.onDrawForeground = function (ctx) {
    const r = draw?.apply(this, arguments);
    if (this.flags?.collapsed) return r;
    ctx.save();
    ctx.font = `bold ${ICON + 2}px sans-serif`;
    ctx.fillStyle = "orange";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("?", this.size[0] - ICON / 2 - MARGIN, -(globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30) / 2);
    ctx.restore();
    return r;
  };
  const down = nodeType.prototype.onMouseDown;
  nodeType.prototype.onMouseDown = function (event, pos) {
    const title = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    const x0 = this.size[0] - ICON - MARGIN - 3;
    if (pos[0] >= x0 && pos[0] <= this.size[0] - MARGIN + 3 && pos[1] < 0 && pos[1] > -title) {
      openPanel(this, event.clientX + 12, event.clientY);
      return true;
    }
    return down?.apply(this, arguments);
  };
  const removed = nodeType.prototype.onRemoved;
  nodeType.prototype.onRemoved = function () {
    if (panel?.node === this) closePanel();
    return removed?.apply(this, arguments);
  };
}

// ── the "?" on the node interface built of page elements (Nodes 2.0)
function nodeById(id) {
  return (app.canvas?.graph ?? app.graph)?.getNodeById?.(Number(id)) ?? null;
}

function addHeaderButton(header) {
  if (header.querySelector(".bs-help-btn")) return;
  const id = header.closest("[data-node-id]")?.dataset.nodeId;
  const node = id !== undefined ? nodeById(id) : null;
  if (!owns(node)) return;
  const row = header.querySelector(":scope > div") ?? header;
  style();
  const button = document.createElement("span");
  button.className = "bs-help-btn";
  button.textContent = "?";
  button.title = "How to use this node";
  // Opened on the press itself: the node redraws its header when it is selected, so a click would never arrive.
  button.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    // The node interface reuses a header for another node with the same id: read the node at the moment of the press.
    const now = nodeById(button.closest("[data-node-id]")?.dataset.nodeId);
    if (!owns(now)) return button.remove();
    const box = header.getBoundingClientRect();
    openPanel(now, box.right + 10, box.top);
  });
  button.addEventListener("click", (e) => e.stopPropagation());
  row.appendChild(button);
}

function watchHeaders() {
  if (typeof MutationObserver === "undefined" || !document.body) return;
  const scan = () => document.querySelectorAll(".lg-node-header:not(:has(.bs-help-btn))").forEach(addHeaderButton);
  let waiting = false;
  new MutationObserver(() => {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => {
      waiting = false;
      try {
        scan();
      } catch (error) {
        /* a page built another way simply goes without the button */
      }
    });
  }).observe(document.body, { childList: true, subtree: true });
  scan();
}

app.registerExtension({
  name: `BoneStudio.Help.${FOLDER}`,
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!ownsDefinition(nodeData)) return;
    TYPES.add(nodeData.name);
    const menu = nodeData.input?.required?.task?.[1];
    if (menu?.bs_tasks) {
      TASKS.set(nodeData.name, menu.bs_tasks);
      const names = {};
      for (const option of menu.options ?? []) {
        names[option.key] = {};
        for (const group of [option.inputs?.required, option.inputs?.optional]) {
          for (const [id, spec] of Object.entries(group ?? {})) {
            const shown = Array.isArray(spec) ? spec[1]?.display_name : null;
            if (shown && shown !== id) names[option.key][id] = shown;
          }
        }
      }
      NAMES.set(nodeData.name, names);
    }
    addCanvasIcon(nodeType);
  },
  nodeCreated(node) {
    if (TASKS.has(node.comfyClass ?? node.type)) watchTask(node);
  },
  setup() {
    watchHeaders();
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closePanel();
    });
  },
});
