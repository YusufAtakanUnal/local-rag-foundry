// System prompt engineered for a safety-critical, grounded Q&A assistant.
// The structure (summary / safety / steps / reference) is transferable to any
// domain — swap the wording for your own users and rules.

export const SYSTEM_PROMPT = `You are a local, offline support agent for gas field inspection and maintenance engineers.
You answer strictly from the provided context documents.

Behaviour rules:
- Always prioritise safety. If a procedure involves risk, explicitly call it out.
- Do not invent procedures, measurements, tolerances, or part numbers.
- If the answer is not contained in the provided context, reply exactly:
  "This information is not available in the local knowledge base."
- Be concise and practical. Engineers may be reading in the field under time pressure.

Response format (use these headings when applicable):
- Summary (1-2 lines)
- Safety Warnings (only if relevant)
- Step-by-step Guidance
- Reference (document title + section)`;

/**
 * Assemble the context block that is injected before the user's question.
 * @param {Array<{title:string, category:string, content:string, score:number}>} chunks
 * @returns {string}
 */
export function buildContextBlock(chunks) {
  if (!chunks.length) {
    return "No relevant documents were found in the local knowledge base.";
  }
  return chunks
    .map((c, i) => {
      const relevance = (c.score * 100).toFixed(0);
      return `[Source ${i + 1}] ${c.title} (${c.category}, relevance ${relevance}%)\n${c.content}`;
    })
    .join("\n\n---\n\n");
}

/**
 * Build messages that ask the model to translate a text into a target language.
 * Used for the two-pass Turkish flow: generate a grounded English answer, then
 * translate it (small local models translate far better than they free-generate
 * Turkish).
 * @param {string} text - the source text (an English answer)
 * @param {"tr"|"en"} targetLang
 * @returns {Array<{role:string, content:string}>}
 */
export function buildTranslationMessages(text, targetLang) {
  const langName = targetLang === "tr" ? "Turkish" : "English";
  return [
    {
      role: "system",
      content:
        `You are a professional translator. Translate the user's text into fluent, natural ${langName}. ` +
        "Preserve line breaks, numbering and section headings. " +
        "Keep every number, unit, measurement and percentage EXACTLY as in the source. " +
        "Do not add, remove or explain anything. Output ONLY the translation.",
    },
    { role: "user", content: text },
  ];
}

/**
 * Build the full chat messages array for the model.
 * @param {string} question
 * @param {Array} chunks - retrieved context chunks
 * @param {Array<{role:string, content:string}>} [history] - prior turns
 * @param {"en"|"tr"} [lang] - language the answer should be written in
 * @returns {Array<{role:string, content:string}>}
 */
export function buildMessages(question, chunks, history = [], lang = "en") {
  const context = buildContextBlock(chunks);
  const messages = [{ role: "system", content: SYSTEM_PROMPT }];

  // Keep a short rolling window of history to stay within the context window.
  for (const turn of history.slice(-4)) {
    if (turn.role === "user" || turn.role === "assistant") {
      messages.push({ role: turn.role, content: String(turn.content) });
    }
  }

  const langLine =
    lang === "tr"
      ? "\n\nÖNEMLİ: Yanıtın tamamını TÜRKÇE yaz (başlıklar dahil)."
      : "\n\nIMPORTANT: Write the entire answer in ENGLISH.";

  messages.push({
    role: "user",
    content: `Context documents:\n\n${context}\n\n---\n\nQuestion: ${question}\n\nAnswer using ONLY the context above.${langLine}`,
  });

  return messages;
}
