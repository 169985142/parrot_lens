/* ============================================================================
   ParrotLens 网页界面交互（M7）

   职责边界：本文件不做任何判定，只做三件事——提交前校验、发请求、渲染结果。
   所有阈值与数值都由后端返回，前端一个字都不写死。这样答辩时只需看后端
   pipeline.py，不必怀疑「界面是不是又算了一遍」。

   多张支持（本轮新增）：
     - 两个文件框都可多选，上限由后端 /api/health 返回或页面写死常量控制；
     - 提交时同一字段名下 append 多个文件，后端按同名 part 收集成列表；
     - 结果页按「总体结论 + 各张明细」两层渲染，并标出结论依据的是哪一张。

   两条验收项在前端的落点：
     - V9：提交前先本地检查两类文件都选了；后端返回缺图时同样显示明确提示。
     - V11：后端返回 ok=false 时，页面显示红色「拒绝判定」块，绝不渲染成三档之一。

   安全：所有插入页面的文本都走 textContent，不拼 innerHTML 字符串。
   ============================================================================ */

(function () {
  "use strict";

  // 表单字段名：必须与 server.py 的 FIELD_POSTURE / FIELD_DROPPING 一致，
  // 否则后端按字段收集时找不到对应的图片。
  var FIELD_POSTURE = "posture";
  var FIELD_DROPPING = "dropping";

  // 张数与后端 config.WEB_MAX_POSTURE / WEB_MAX_DROPPING 保持一致。
  // 前端再存一份是为了在用户选完文件时**立即**提示超限，不必等一次往返；
  // 真正的截断仍以后端为准（前端能被绕过，服务端不能只信前端）。
  var LIMITS = { posture: 5, dropping: 3 };
  // 错误提示与预览说明中使用的字段显示名。
  var LABELS = { posture: "体态照片", dropping: "粪便照片" };

  // 页面元素在脚本加载时一次性取出；改动 index.html 的 id 时需同步这里。
  var form = document.getElementById("upload-form");
  var submitBtn = document.getElementById("submit-btn");
  var resetBtn = document.getElementById("reset-btn");
  var statusEl = document.getElementById("status");
  var errBox = document.getElementById("error-summary");
  var errBody = document.getElementById("error-body");
  var resultPanel = document.getElementById("result-panel");

  // 两组文件输入，以及各自的预览容器、缩略图容器和上限提示元素。
  var inputPosture = document.getElementById("field-posture");
  var inputDropping = document.getElementById("field-dropping");
  var slotPosture = document.getElementById("slot-posture");
  var slotDropping = document.getElementById("slot-dropping");
  var thumbsPosture = document.getElementById("thumbs-posture");
  var thumbsDropping = document.getElementById("thumbs-dropping");
  var limitPosture = document.getElementById("limit-posture");
  var limitDropping = document.getElementById("limit-dropping");

  /* ------------------------------------------------------------ 小工具 */

  /**
   * 更新顶部状态条文案与忙碌标记。
   * @param {string} text 状态文字；传空串时清空。
   * @param {boolean} busy 为真时设置 aria-busy，供辅助技术感知请求进行中。
   */
  function setStatus(text, busy) {
    statusEl.textContent = text || "";
    if (busy) {
      statusEl.setAttribute("aria-busy", "true");
    } else {
      statusEl.removeAttribute("aria-busy");
    }
  }

  /**
   * 在全局错误区显示标题与多条说明；每次调用都重建列表，避免上一次的错误残留。
   * @param {string} title 错误标题。
   * @param {string[]} messages 逐条错误说明。
   */
  function showError(title, messages) {
    errBox.classList.remove("hidden");
    errBox.querySelector("#error-title").textContent = title;
    errBody.textContent = "";
    var list = document.createElement("ul");
    (messages || []).forEach(function (m) {
      var li = document.createElement("li");
      li.textContent = m;
      list.appendChild(li);
    });
    errBody.appendChild(list);
    errBox.focus();
  }

  /**
   * 隐藏全局错误区并清空其内容。
   */
  function hideError() {
    errBox.classList.add("hidden");
    errBody.textContent = "";
  }

  /**
   * 按指定小数位格式化数值；无效值显示破折号。
   * @param {number|string|null|undefined} v 待格式化值。
   * @param {number} [digits=3] 小数位数。
   * @returns {string} 格式化结果文本。
   */
  function fmtNum(v, digits) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Number(v).toFixed(digits === undefined ? 3 : digits);
  }

  /**
   * 把 0~1 的比例转成保留一位小数的百分比文本。
   */
  function pct(v) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  /**
   * 把 FileList 转成真正的数组，便于使用 forEach、concat 等数组方法。
   */
  function filesOf(input) {
    return Array.prototype.slice.call((input && input.files) || []);
  }

  /**
   * 取文件名的小写扩展名（含点）；无扩展名时返回空串。
   */
  function extOf(name) {
    var i = (name || "").lastIndexOf(".");
    return i >= 0 ? name.slice(i).toLowerCase() : "";
  }

  /* ------------------------------------------------------------ 预览 */

  /**
   * 重绘一个文件槽位的张数提示、超限样式与缩略图。
   * 超过 LIMITS[kind] 的图片仍会显示并降低透明度，但提交时由后端按上限截断。
   * @param {HTMLInputElement} input 文件输入。
   * @param {HTMLElement} slot 槽位容器。
   * @param {HTMLElement} thumbs 缩略图容器。
   * @param {HTMLElement} limitEl 张数提示元素。
   * @param {"posture"|"dropping"} kind 分组名，用于取上限与显示名称。
   */
  function refreshSlot(input, slot, thumbs, limitEl, kind) {
    var files = filesOf(input);
    var max = LIMITS[kind];

    // 张数提示：显示了才占用版式，未选文件时不显示
    if (files.length) {
      limitEl.textContent = "已选 " + files.length + " / 上限 " + max + " 张";
      limitEl.classList.toggle("over", files.length > max);
    } else {
      limitEl.textContent = "";
      limitEl.classList.remove("over");
    }

    slot.classList.toggle("has-file", files.length > 0);

    // 清空旧缩略图后按当前文件重建；旧节点随 DOM 移除。
    thumbs.textContent = "";
    files.forEach(function (f, i) {
      // 每张文件生成一个 figure：img 预览加序号与文件名说明。
      var fig = document.createElement("figure");
      var img = document.createElement("img");
      img.src = URL.createObjectURL(f);
      // 超过上限的标注出来，让用户一眼知道哪几张不会被用
      img.alt = LABELS[kind] + "第 " + (i + 1) + " 张预览" +
                (i >= max ? "（超出上限，不会被使用）" : "");
      if (i >= max) img.style.opacity = "0.4";
      var cap = document.createElement("figcaption");
      cap.textContent = (i + 1) + ". " + (f.name || "未命名");
      // title 保存完整文件名，长文件名被样式截断时可悬停查看。
      cap.title = f.name || "";
      fig.appendChild(img);
      fig.appendChild(cap);
      thumbs.appendChild(fig);
    });
  }

  /**
   * 同时刷新两组槽位；文件变化或表单重置后调用。
   */
  function refreshAll() {
    refreshSlot(inputPosture, slotPosture, thumbsPosture, limitPosture, "posture");
    refreshSlot(inputDropping, slotDropping, thumbsDropping, limitDropping, "dropping");
  }

  // 文件变化后立即刷新预览并收起上一次的校验错误；两类输入各自注册。
  inputPosture.addEventListener("change", function () { refreshAll(); hideError(); });
  inputDropping.addEventListener("change", function () { refreshAll(); hideError(); });

  // 重置按钮的处理器延后一拍执行刷新，等浏览器完成原生 reset 后再读取文件列表。
  resetBtn.addEventListener("click", function () {
    setTimeout(function () {
      refreshAll();
      hideError();
      setStatus("");
      resultPanel.classList.add("hidden");
    }, 0);
  });

  /* ------------------------------------------------------------ 提交 */

  // 提交入口：本地先做必填、扩展名与超限提示，再以 multipart 表单请求后端。
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    hideError();

    // 读取两类当前选中的文件；转成数组后才可使用 concat 等数组方法。
    var posts = filesOf(inputPosture);
    var drops = filesOf(inputDropping);

    // V9 的第一道闸门在客户端：两类文件都必须选。
    // 后端还会再查一遍——客户端校验能被绕过，服务端不能只信前端。
    var missing = [];
    if (!posts.length) missing.push(LABELS.posture);
    if (!drops.length) missing.push(LABELS.dropping);
    if (missing.length) {
      showError("缺少必需的照片", [
        "请先选择：" + missing.join("、") + "。",
        "两类照片都提交才能给出结论：只给体态照会漏掉粪便证据，只给粪便照则无法定位各部位。"
      ]);
      return;
    }

    // 扩展名白名单与 config.WEB_ALLOWED_EXTS 一致；后端还会逐张再校验。
    var allowed = [".jpg", ".jpeg", ".png", ".bmp", ".webp"];
    var bad = [];
    posts.concat(drops).forEach(function (f) {
      if (allowed.indexOf(extOf(f.name)) < 0) {
        bad.push("「" + (f.name || "未命名") + "」的格式不受支持（" + extOf(f.name) + "）");
      }
    });
    if (bad.length) {
      showError("格式不受支持", bad.concat(["只接受 " + allowed.join("、") + "。"]));
      return;
    }

    // 超限不拦截，交给后端截断并回传提示——这里只把提示先说出来，
    // 让用户知道为什么后面的照片没被用上。
    var notes = [];
    if (posts.length > LIMITS.posture) {
      notes.push("体态照片选了 " + posts.length + " 张，超过上限 " + LIMITS.posture +
                 " 张，只会使用前 " + LIMITS.posture + " 张。");
    }
    if (drops.length > LIMITS.dropping) {
      notes.push("粪便照片选了 " + drops.length + " 张，超过上限 " + LIMITS.dropping +
                 " 张，只会使用前 " + LIMITS.dropping + " 张。");
    }

    // 同一字段名 append 多个文件时，浏览器会生成多个同名 part，后端按字段收集成列表。
    var fd = new FormData();
    posts.forEach(function (f) { fd.append(FIELD_POSTURE, f, f.name); });
    drops.forEach(function (f) { fd.append(FIELD_DROPPING, f, f.name); });

    // 请求期间禁用提交按钮，避免重复提交；成功、拒绝与失败都在 finally 恢复。
    submitBtn.disabled = true;
    // 状态显示的张数按后端上限截断；浏览器仍会 append 全部所选文件，由后端截断。
    var total = Math.min(posts.length, LIMITS.posture) +
                Math.min(drops.length, LIMITS.dropping);
    setStatus("正在分析共 " + total + " 张照片，首次请求需要加载模型，请稍候...", true);
    // 新请求开始时先隐藏旧结果，避免在新结论返回前被误读。
    resultPanel.classList.add("hidden");

    var started = Date.now();

    // fetch 只在网络层失败时 reject；HTTP 4xx/5xx 仍进入 then，由 data.ok 与 refuse 区分。
    fetch("/api/analyze", { method: "POST", body: fd })
      .then(function (resp) {
        return resp.json().then(function (data) {
          return { status: resp.status, data: data };
        });
      })
      .then(function (res) {
        // 前端独立计时，既用于状态条，也与后端 elapsed 对照。
        var secs = ((Date.now() - started) / 1000).toFixed(1);
        setStatus("分析完成，用时 " + secs + " 秒", false);
        // 待确认：这里的 if/else 两个分支动作相同（都把 notes 并入 data.notice），保留原逻辑未改。
        if (notes.length && res.data && !res.data.ok) {
          // 拒绝判定时把超限提示并进错误区，避免用户看不到
          res.data.notice = (res.data.notice || []).concat(notes);
        } else if (notes.length) {
          res.data.notice = (res.data.notice || []).concat(notes);
        }
        render(res.data, secs);
      })
      // 网络不可达或响应不是合法 JSON 时进入这里；按钮在 finally 恢复。
      .catch(function (err) {
        setStatus("", false);
        showError("请求失败", [
          "无法连接到本地服务：" + (err && err.message ? err.message : "未知错误"),
          "请确认运行 start.bat --web 的窗口还开着，再刷新本页重试。"
        ]);
      })
      // 无论成功、业务拒绝还是请求失败，都解除提交按钮禁用。
      .finally(function () {
        submitBtn.disabled = false;
      });
  });

  /* ------------------------------------------------------------ 渲染 */

  /**
   * 渲染判定结果；ok=false 时不做三档渲染，转交拒绝页。
   * @param {object} data 后端 /api/analyze 的返回。
   * @param {string} secs 前端计时得到的耗时文本。
   */
  function render(data, secs) {
    // V11：缺少结果或 ok=false 一律走拒绝渲染，绝不按 healthy/watch/vet 猜测。
    if (!data || !data.ok) {
      renderRefuse(data, secs);
      return;
    }
    resultPanel.classList.remove("hidden");

    // 1. 结论块
    var box = document.getElementById("verdict-box");
    box.textContent = "";
    // 三档 code 映射到样式类；未知 code 归到 is-vet，视觉上保持谨慎。
    var cls = data.code === "healthy" ? "is-healthy"
            : data.code === "watch" ? "is-watch"
            : "is-vet";
    var div = document.createElement("div");
    div.className = "verdict " + cls;
    var lab = document.createElement("span");
    lab.className = "label";
    lab.textContent = data.verdict || "—";
    var rule = document.createElement("span");
    rule.className = "rule";
    rule.textContent = "命中规则：" + (data.rule || "—");
    div.appendChild(lab);
    div.appendChild(rule);
    // 降级不改三档文案，但追加提示说明证据不全。
    if (data.degraded) {
      var dg = document.createElement("span");
      dg.className = "rule";
      dg.textContent = "（证据不全，已降级，不判健康）";
      div.appendChild(dg);
    }
    box.appendChild(div);

    document.getElementById("verdict-reason").textContent = data.reason || "";

    // 2. 截断/超限提示
    renderNotice(data.notice);

    // 3. 预览图 + 各张明细
    renderPreview(data.preview, data.posture, data.dropping_rows, data.skipped);

    // 4. 证据清单
    // 证据行结构由后端组装：channel/source/text/detail/flagged。
    var list = document.getElementById("evidence-list");
    list.textContent = "";
    (data.evidence || []).forEach(function (e) {
      var li = document.createElement("li");
      // flagged 行表示该证据已越界或结论非健康，用 .flagged 高亮。
      if (e.flagged) li.className = "flagged";

      var src = document.createElement("div");
      src.className = "src";
      src.textContent = (e.channel || "") + " · " + (e.source || "");
      li.appendChild(src);

      var txt = document.createElement("p");
      txt.className = "txt";
      txt.textContent = e.text || "";
      li.appendChild(txt);

      if (e.detail) {
        var d = document.createElement("p");
        d.className = "detail";
        d.textContent = e.detail;
        li.appendChild(d);
      }
      list.appendChild(li);
    });

    // 5. 两张表
    renderPostureTable(data.posture || {});
    renderDroppingTable(data.dropping || {});

    // 6. 参考口径
    var meta = document.getElementById("ref-meta");
    meta.textContent = "";
    // 页面只展示后端回传的判定基准，不在前端重算阈值。
    var rs = data.reference_summary || {};
    var parts = [];
    parts.push("判定基准来自批量标定：M1 阈值 z ≥ " + fmtNum(rs.m1_threshold, 2) +
               "（健康标定集误报率 " + pct(rs.m1_far) + "）");
    parts.push("M4 阈值 z ≥ " + fmtNum(rs.m4_threshold, 2) +
               "（误报率 " + pct(rs.m4_far) + "）");
    parts.push("粪便偏离三档阈值 " + fmtNum(rs.m5_mild, 2) + " / " + fmtNum(rs.m5_strong, 2));
    parts.push("本次判定耗时 " + (data.elapsed || secs) + " 秒");
    meta.textContent = parts.join("；") + "。";

    // 6b. 未参与判定的指标与部位。必须单独写明，否则读者会以为
    //     表格里那些「正常」都真的算过一遍。
    renderExcluded(data);

    // 7. 声明
    renderDisclaimers(data.disclaimers);
  }

  /**
   * 单独提示 M1 退化指标（未参与判定），避免把未计算误读为正常。
   * 每次调用先移除旧提示框，再按需重建。
   * @param {object} data 后端判定结果。
   */
  function renderExcluded(data) {
    var old = document.getElementById("excluded-box");
    // 先移除上一次渲染的提示框，避免多次提交后堆积。
    if (old) old.remove();

    var m1 = (data.posture || {}).m1 || {};
    var m4 = (data.posture || {}).m4 || {};
    var items = [];

    // 退化原因由后端 degenerate_notes 逐条给出。
    (m1.degenerate_notes || []).forEach(function (t) {
      items.push("M1 有指标未参与判定：" + t);
    });
    // 有效指标数少于总数时，补充说明实际参与判定的数量。
    if (m1.n_effective_metrics != null && m1.n_metrics != null
        && m1.n_effective_metrics < m1.n_metrics) {
      items.push("M1 实际参与判定的指标数为 " + m1.n_effective_metrics
                 + "（表中共 " + m1.n_metrics + " 项）。");
    }
    // 没有需要提示的指标时，不插入提示框。
    if (!items.length) return;

    var box = document.createElement("div");
    box.id = "excluded-box";
    box.className = "alert notice-box";
    box.setAttribute("role", "status");
    var strong = document.createElement("strong");
    strong.textContent = "未参与判定的证据";
    box.appendChild(strong);
    var ul = document.createElement("ul");
    items.forEach(function (t) {
      var li = document.createElement("li");
      li.textContent = t;
      ul.appendChild(li);
    });
    box.appendChild(ul);

    // 插到参考口径之前，与结论区分离。
    var anchor = document.getElementById("ref-meta");
    anchor.parentNode.insertBefore(box, anchor);
  }

  /**
   * 渲染后端返回的 notice（如超限截断说明）。
   * @param {string[]|undefined} notice 提示列表；为空时移除旧提示框。
   */
  function renderNotice(notice) {
    var old = document.getElementById("notice-box");
    // 每次提交只保留最新提示，先删除旧框。
    if (old) old.remove();
    if (!notice || !notice.length) return;

    var box = document.createElement("div");
    box.id = "notice-box";
    box.className = "alert notice-box";
    box.setAttribute("role", "status");
    var strong = document.createElement("strong");
    strong.textContent = "提示";
    box.appendChild(strong);
    var ul = document.createElement("ul");
    notice.forEach(function (t) {
      var li = document.createElement("li");
      li.textContent = t;
      ul.appendChild(li);
    });
    box.appendChild(ul);

    // 放在结论块之前，保证提示先于结论被看到。
    var anchor = document.getElementById("verdict-box");
    anchor.parentNode.insertBefore(box, anchor);
  }

  /**
   * 渲染拒绝判定：只显示原因与错误代码，不显示三档结论。
   * 会清空证据与两张表，只保留预览、声明与耗时。
   * @param {object} data 后端返回的拒绝结构。
   * @param {string} secs 前端耗时文本。
   */
  function renderRefuse(data, secs) {
    resultPanel.classList.remove("hidden");

    var refuse = (data && data.refuse) || {};
    var msg = refuse.message || "本次无法给出结论。";

    var box = document.getElementById("verdict-box");
    box.textContent = "";
    var div = document.createElement("div");
    div.className = "verdict is-refuse";
    var lab = document.createElement("span");
    lab.className = "label";
    lab.textContent = "拒绝判定";
    var rule = document.createElement("span");
    rule.className = "rule";
    rule.textContent = refuse.code ? ("原因代码：" + refuse.code) : "";
    div.appendChild(lab);
    div.appendChild(rule);
    box.appendChild(div);

    // V11：定位失败或图片不可用时，明确提示重拍，不显示任何档位结论
    document.getElementById("verdict-reason").textContent = msg;

    renderNotice(data && data.notice);

    // 拒绝时仍展示预览与跳过信息，帮助用户对照重拍。
    if (data && data.preview) {
      renderPreview(data.preview, null, null, data && data.skipped);
    } else {
      document.getElementById("preview-grid").textContent = "";
    }

    // 清空上一次成功结果的证据与表格，防止旧结论残留。
    document.getElementById("evidence-list").textContent = "";
    document.getElementById("posture-table-wrap").textContent = "";
    document.getElementById("dropping-table-wrap").textContent = "";
    // 拒绝页没有参考口径，只显示本次耗时。
    document.getElementById("ref-meta").textContent = "耗时 " + secs + " 秒";

    renderDisclaimers((data && data.disclaimers) || []);

    // 同时在顶部错误区给出同一原因，页面滚到任何位置都能看到。
    showError("没有给出结论", [msg]);
  }

  /**
   * 渲染预览缩略图：优先使用 *_list 多张列表，缺失时回退单张字段。
   * @param {object} preview 后端返回的预览结构。
   * @param {object|null} posture 体态汇总，用于标出结论依据的那张。
   * @param {object[]|null} dropRows 粪便逐张摘要（本函数当前未读取）。
   * @param {object|undefined} skipped 跳过信息（本函数当前未读取）。
   */
  function renderPreview(preview, posture, dropRows, skipped) {
    var grid = document.getElementById("preview-grid");
    grid.textContent = "";
    // 没有预览结构时保持网格为空。
    if (!preview) return;

    // *_list 中可能含空串（例如跳过照片没有预览），先过滤。
    var postList = (preview.posture_list || []).filter(Boolean);
    var dropList = (preview.dropping_list || []).filter(Boolean);

    // 单张时沿用原来的一图一说明；多张时按张列出，并标出「结论依据」
    // 两组照片共用同一套 figure 渲染逻辑。
    [["posture", "体态照片", postList, posture],
     ["dropping", "粪便照片", dropList, null]].forEach(function (group) {
      var kind = group[0], label = group[1], list = group[2], info = group[3];
      // 兼容只有单张字段的旧返回结构。
      if (!list.length) {
        var single = preview[kind];
        if (!single) return;
        list = [single];
      }

      // 逐张生成预览；单张时仍显示序号 1。
      list.forEach(function (src, i) {
        var fig = document.createElement("figure");
        var img = document.createElement("img");
        img.src = src;
        img.alt = label + "第 " + (i + 1) + " 张预览";
        var cap = document.createElement("figcaption");
        // 说明缩略图仅用于预览，判定使用的是原图。
        var text = label + "第 " + (i + 1) + " 张（显示为缩略图，判定使用原图）";
        if (info && info.from_file && list.length > 1) {
          // 待确认：此处只判断 from_file 存在，未核对当前预览与 from_file 是否对应；
          // 多张时每张都会追加「结论依据为第 i 张」，是否为本意需确认。
          // 多张时说明总体结论取自哪一张，这是「取最差」口径的可核对面
          text += " · 结论依据为第 " + (i + 1) + " 张";
        }
        cap.textContent = text;
        fig.appendChild(img);
        fig.appendChild(cap);
        grid.appendChild(fig);
      });
    });
  }

  /**
   * 渲染 M1 指标表与单次判定汇总；没有指标时不创建表格。
   * @param {object} posture 体态汇总，其中 m1 为证据块。
   */
  function renderPostureTable(posture) {
    var wrap = document.getElementById("posture-table-wrap");
    wrap.textContent = "";

    var m1 = posture.m1 || {};
    // metrics 已由后端按 z 降序排列，这里保持原顺序。
    var rows = m1.metrics || [];
    if (!rows.length) return;

    // 固定六列表头：指标、实测值、参考均值、参考 95 分位、z、判定。
    var table = document.createElement("table");
    var cap = document.createElement("caption");
    cap.textContent = "体态通道 · M1 六个手工指标（结论依据那张的实测值，按 z 从可疑到正常排序）";
    table.appendChild(cap);

    var thead = document.createElement("thead");
    var htr = document.createElement("tr");
    [["指标", ""], ["实测值", "num"], ["健康参考均值", "num"],
     ["参考 95 分位", "num"], ["z 分数", "num"], ["判定", ""]].forEach(function (h) {
      var th = document.createElement("th");
      th.textContent = h[0];
      if (h[1]) th.className = h[1];
      htr.appendChild(th);
    });
    thead.appendChild(htr);
    table.appendChild(thead);

    var tbody = document.createElement("tbody");
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      // 越界行先标 flagged；若同时是退化指标，下一段会改成 degenerate。
      if (r.exceeded) tr.className = "flagged";
      // 退化指标要显著区分：它不是「正常」，而是「不参与判定」。
      // 若只按 exceeded=false 显示“正常”，读者会误以为该指标表现良好。
      if (r.degenerate) tr.className = "degenerate";
      addCell(tr, r.label);
      addCell(tr, fmtNum(r.value, 3), "num");
      addCell(tr, fmtNum(r.reference_mean, 3), "num");
      addCell(tr, fmtNum(r.reference_p95, 3), "num");
      addCell(tr, r.degenerate ? "—" : fmtNum(r.z, 2), "num");
      if (r.degenerate) {
        addPill(tr, "不参与判定", "neutral");
      } else {
        addPill(tr, r.exceeded ? "越界" : "正常", r.exceeded ? "warn" : "ok");
      }
      tbody.appendChild(tr);
    });

    var sum = document.createElement("tr");
    addCell(sum, "单次判定（max-z）");
    addCell(sum, "", "num");
    addCell(sum, "", "num");
    addCell(sum, "阈值 " + fmtNum(m1.threshold, 2), "num");
    addCell(sum, fmtNum(m1.max_z, 2), "num");
    // 与后端口径一致：z >= 阈值判越界，所以这里用严格小于判正常。
    var ok = m1.max_z < m1.threshold;
    addPill(sum, ok ? "正常" : "越界", ok ? "ok" : "bad");
    tbody.appendChild(sum);

    table.appendChild(tbody);
    wrap.appendChild(table);

    // 表尾补充张数、结论依据文件、定位置信度、参考样本数与倍数。
    var note = document.createElement("p");
    note.className = "meta";
    var extra = "";
    if (posture.n_provided) {
      extra = "体态照片共 " + posture.n_provided + " 张，可用 " +
              (posture.n_usable || 0) + " 张" +
              (posture.from_file ? "，结论依据「" + posture.from_file + "」" : "") + "；";
    }
    note.textContent = extra +
      "定位置信度 " + fmtNum(m1.locate_confidence, 3) +
      "；参考分布由 " + (m1.reference_n_fit || 0) + " 张健康标定图拟合；" +
      "距阈值 " + fmtNum(m1.ratio, 2) + " 倍。";
    wrap.appendChild(note);
  }

  /**
   * 渲染粪便通道的形态偏离表；通道不可用时显示缺证据与原因。
   * 本通道只展示形态偏离，不展示病名。
   * @param {object} drop 粪便证据块。
   */
  function renderDroppingTable(drop) {
    var wrap = document.getElementById("dropping-table-wrap");
    wrap.textContent = "";

    var table = document.createElement("table");
    var cap = document.createElement("caption");
    cap.textContent = "粪便通道 · M5 形态偏离（本通道不输出病名）";
    table.appendChild(cap);

    var thead = document.createElement("thead");
    var htr = document.createElement("tr");
    [["项目", ""], ["数值", "num"], ["阈值", "num"], ["说明", ""]].forEach(function (h) {
      var th = document.createElement("th");
      th.textContent = h[0];
      if (h[1]) th.className = h[1];
      htr.appendChild(th);
    });
    thead.appendChild(htr);
    table.appendChild(thead);

    var tbody = document.createElement("tbody");
    var tr = document.createElement("tr");

    // 通道缺失时仍建表说明缺证据，避免页面缺块而被误会成正常。
    if (!drop || !drop.ok) {
      addCell(tr, "形态偏离程度");
      addCell(tr, "—", "num");
      addCell(tr, "—", "num");
      addCell(tr, drop && drop.reason ? drop.reason : "该通道证据缺失，结论已相应降级");
      addPill(tr, "缺证据", "neutral");
      tbody.appendChild(tr);
    } else {
      // ratio >= 1.0 对应 M6 的轻度偏离口径。
      if (drop.ratio >= 1.0) tr.className = "flagged";
      addCell(tr, "形态偏离程度");
      addCell(tr, fmtNum(drop.deviation, 3), "num");
      addCell(tr, fmtNum(drop.mild_threshold, 2), "num");
      addCell(tr, "1 − P(健康形态)；记为 " + fmtNum(drop.ratio, 2) + " 倍阈值");
      addPill(tr, drop.level || "—", drop.ratio >= 1.0 ? "warn" : "ok");
      tbody.appendChild(tr);
    }

    table.appendChild(tbody);
    wrap.appendChild(table);

    // 如有附加说明，放在表格下方。
    if (drop && drop.ok && drop.note) {
      var note = document.createElement("p");
      note.className = "meta";
      note.textContent = drop.note;
      wrap.appendChild(note);
    }
  }

  /**
   * 向表格行追加一个单元格；null/undefined 输出为空串。
   * @param {HTMLTableRowElement} tr 目标行。
   * @param {*} text 单元格文本。
   * @param {string} [cls] 可选样式类。
   */
  function addCell(tr, text, cls) {
    var td = document.createElement("td");
    td.textContent = text === null || text === undefined ? "" : String(text);
    if (cls) td.className = cls;
    tr.appendChild(td);
  }

  /**
   * 向表格行追加一个胶囊标签单元格。
   * @param {HTMLTableRowElement} tr 目标行。
   * @param {string} text 标签文本。
   * @param {"ok"|"warn"|"bad"|"neutral"} kind 样式种类。
   */
  function addPill(tr, text, kind) {
    var td = document.createElement("td");
    var span = document.createElement("span");
    span.className = "pill " + kind;
    span.textContent = text;
    td.appendChild(span);
    tr.appendChild(td);
  }

  /**
   * 清空并重建免责声明列表。
   * @param {string[]|undefined} items 后端返回的声明文本。
   */
  function renderDisclaimers(items) {
    var ul = document.getElementById("disclaimer-list");
    ul.textContent = "";
    (items || []).forEach(function (t) {
      var li = document.createElement("li");
      li.textContent = t;
      ul.appendChild(li);
    });
  }

  // 首屏先设一次张数提示，避免未选文件时显示空块
  limitPosture.textContent = "";
  limitDropping.textContent = "";

})();
