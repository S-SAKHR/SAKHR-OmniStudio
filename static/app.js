const sourceTextEl = document.getElementById("sourceText");
const charCountEl = document.getElementById("charCount");
const historySelectEl = document.getElementById("historySelect");
let latestCards = [];

function updateCharCount() {
  charCountEl.textContent = sourceTextEl.value.length;
}
sourceTextEl.addEventListener("input", updateCharCount);

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

function getGeminiKey() { return document.getElementById("geminiKey").value.trim(); }
function getGroqKey() { return document.getElementById("groqKey").value.trim(); }
function getOpenRouterKey() { return document.getElementById("openrouterKey").value.trim(); }

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

async function streamPost(url, payload, outputEl) {
  outputEl.textContent = "";
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    const errText = await res.text();
    throw new Error(errText || "Streaming request failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.read(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";

    for (const part of parts) {
      for (const line of part.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const msg = JSON.parse(line.slice(6));
        if (msg.error) throw new Error(msg.error);
        if (msg.delta) outputEl.textContent += msg.delta;
      }
    }
  }
}

async function refreshHistory() {
  try {
    const res = await fetch("/api/history?limit=30");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load history");
    historySelectEl.innerHTML = `<option value="">-- Select a cached transcript (${data.items.length}) --</option>`;
    for (const item of data.items) {
      const opt = document.createElement("option");
      opt.value = item.cache_key;
      opt.textContent = `${item.cache_key} [${item.source_type}] (${item.chars} chars)`;
      historySelectEl.appendChild(opt);
    }
  } catch (e) {
    console.error(e);
  }
}

document.getElementById("btnRefreshHistory").addEventListener("click", refreshHistory);

document.getElementById("btnLoadHistory").addEventListener("click", async () => {
  const key = historySelectEl.value;
  if (!key) return alert("Choose a transcript from Saved History first.");
  try {
    const res = await fetch(`/api/history/item?cache_key=${encodeURIComponent(key)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load cached item");
    sourceTextEl.value = data.text;
    updateCharCount();
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnExtractDoc").addEventListener("click", async () => {
  const file = document.getElementById("docFile").files[0];
  if (!file) return alert("Select a PDF, DOCX, or TXT file first.");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/ingest-doc", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    sourceTextEl.value = data.text;
    updateCharCount();
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnExtractImage").addEventListener("click", async () => {
  const file = document.getElementById("imageFile").files[0];
  if (!file) return alert("Select a PNG, JPG, or WEBP image first.");
  const btn = document.getElementById("btnExtractImage");
  btn.disabled = true;
  btn.textContent = "Analyzing Image...";
  const fd = new FormData();
  fd.append("file", file);
  fd.append("gemini_key", getGeminiKey());
  try {
    const res = await fetch("/api/ingest-image", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    sourceTextEl.value = data.text;
    updateCharCount();
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Image";
  }
});

document.getElementById("btnTranscribe").addEventListener("click", async () => {
  const file = document.getElementById("audioFile").files[0];
  if (!file) return alert("Select an audio file first.");
  const btn = document.getElementById("btnTranscribe");
  btn.disabled = true;
  btn.textContent = "Transcribing (Chunked)...";
  const fd = new FormData();
  fd.append("file", file);
  fd.append("groq_key", getGroqKey());
  try {
    const res = await fetch("/api/transcribe-audio", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    sourceTextEl.value = data.text;
    updateCharCount();
    await refreshHistory();
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Transcribe Audio";
  }
});

document.getElementById("btnYouTube").addEventListener("click", async () => {
  const url = document.getElementById("youtubeUrl").value.trim();
  if (!url) return alert("Paste a YouTube URL first.");
  const btn = document.getElementById("btnYouTube");
  btn.disabled = true;
  btn.textContent = "Fetching Transcript...";
  try {
    const data = await postJson("/api/transcribe-youtube", {
      url,
      gemini_key: getGeminiKey(),
      groq_key: getGroqKey(),
    });
    sourceTextEl.value = data.text;
    updateCharCount();
    await refreshHistory();
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Fetch YouTube Transcript";
  }
});

document.getElementById("btnSummarize").addEventListener("click", async () => {
  const out = document.getElementById("summaryOutput");
  try {
    await streamPost(
      "/api/stream/summary",
      {
        text: sourceTextEl.value,
        style: document.getElementById("summaryStyle").value,
        gemini_key: getGeminiKey(),
        groq_key: getGroqKey(),
        openrouter_key: getOpenRouterKey(),
      },
      out
    );
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnAskQA").addEventListener("click", async () => {
  const out = document.getElementById("qaOutput");
  try {
    await streamPost(
      "/api/stream/qa",
      {
        text: sourceTextEl.value,
        question: document.getElementById("qaQuestion").value,
        gemini_key: getGeminiKey(),
        groq_key: getGroqKey(),
        openrouter_key: getOpenRouterKey(),
      },
      out
    );
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnBuildExam").addEventListener("click", async () => {
  try {
    const data = await postJson("/api/exam", {
      text: sourceTextEl.value,
      count: Number(document.getElementById("examCount").value || 10),
      difficulty: document.getElementById("examDifficulty").value,
      gemini_key: getGeminiKey(),
    });
    document.getElementById("examOutput").textContent = data.result;
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnBuildFlashcards").addEventListener("click", async () => {
  try {
    const data = await postJson("/api/flashcards", {
      text: sourceTextEl.value,
      count: Number(document.getElementById("ankiCount").value || 15),
      gemini_key: getGeminiKey(),
    });
    latestCards = data.cards || [];
    if (data.deck_title) {
      document.getElementById("ankiDeckTitle").value = data.deck_title;
    }
    document.getElementById("flashcardsPreview").textContent = latestCards
      .map((c, i) => `${i + 1}. Q: ${c.front}\n   A: ${c.back}`)
      .join("\n\n");
  } catch (e) {
    alert(e.message);
  }
});

document.getElementById("btnDownloadApkg").addEventListener("click", async () => {
  if (!latestCards.length) return alert("Generate flashcards first.");
  const res = await fetch("/api/export-apkg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      deck_title: document.getElementById("ankiDeckTitle").value || "SAKHR Study Deck",
      tag: "SAKHR-OmniStudio",
      cards: latestCards,
    }),
  });
  if (!res.ok) return alert("Failed to generate .APKG deck.");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "sakhr_deck.apkg";
  a.click();
  URL.revokeObjectURL(url);
});

async function downloadDocx(title, content) {
  if (!content.trim()) return alert("Generate content first.");
  const res = await fetch("/api/export-docx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, content }),
  });
  if (!res.ok) return alert("Failed to generate DOCX.");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${title.toLowerCase().replace(/\s+/g, "_")}.docx`;
  a.click();
  URL.revokeObjectURL(url);
}

document.getElementById("btnDownloadSummary").addEventListener("click", () => {
  downloadDocx("Summary", document.getElementById("summaryOutput").textContent);
});

document.getElementById("btnDownloadExam").addEventListener("click", () => {
  downloadDocx("Comprehension_Exam", document.getElementById("examOutput").textContent);
});

document.getElementById("btnBuildDiagram").addEventListener("click", async () => {
  try {
    const data = await postJson("/api/diagram", {
      text: sourceTextEl.value,
      goal: document.getElementById("diagramGoal").value,
      diagram_style: document.getElementById("diagramStyle").value,
      gemini_key: getGeminiKey(),
    });
    document.getElementById("mermaidCode").textContent = data.mermaid;
    const container = document.getElementById("diagramRender");
    container.innerHTML = "";
    const { svg } = await window.mermaidLib.render("sakhrMermaidSvg", data.mermaid);
    container.innerHTML = svg;
  } catch (e) {
    alert(e.message);
  }
});

refreshHistory();
