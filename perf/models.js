// The same short test for every model that people load on phones, not only the one in the app. The example app runs it
// with the Phone Models button, cpp/tests/test-js-perf.cpp on a Mac. Plain JavaScript without imports, as cases.js.

// Files on https://huggingface.co. mb: together. maker: what the maker recommends for short answers without thinking.
const MODELS = [
  // For every phone.
  { name: 'LFM2.5-VL-450M', mb: 322, file: 'LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main/LFM2.5-VL-450M-Q4_0.gguf', mmproj: 'LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main/mmproj-LFM2.5-VL-450m-Q8_0.gguf', maker: { temperature: 0.1, top_p: 1, top_k: 0, min_p: 0.15, repeat_penalty: 1.05 } },
  { name: 'Qwen3.5-0.8B', mb: 623, file: 'unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf', mmproj: 'ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-Qwen3.5-0.8B-Q8_0.gguf', maker: { temperature: 1, top_p: 1, top_k: 20, min_p: 0, repeat_penalty: 1, presence_penalty: 2 } },
  { name: 'Qwen3-0.6B', mb: 382, file: 'unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf', maker: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0, repeat_penalty: 1 } },
  { name: 'LFM2.5-1.2B', mb: 696, file: 'LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_0.gguf', maker: { temperature: 0.1, top_p: 1, top_k: 50, min_p: 0, repeat_penalty: 1.05 } },
  { name: 'Llama-3.2-1B', mb: 773, file: 'bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf', maker: { temperature: 0.6, top_p: 0.9, top_k: 0, min_p: 0, repeat_penalty: 1 } },
  // For phones with enough memory.
  { name: 'Qwen3.5-2B', large: true, mb: 1215, file: 'unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf', maker: { temperature: 1, top_p: 1, top_k: 20, min_p: 0, repeat_penalty: 1, presence_penalty: 2 } },
  { name: 'LFM3-1.7B', large: true, mb: 1050, file: 'LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf', maker: { temperature: 0.1, top_p: 1, top_k: 50, min_p: 0, repeat_penalty: 1.1 } },
  { name: 'LFM3-VL-2B', large: true, mb: 1253, file: 'LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-QAD-Q4_0.gguf', mmproj: 'LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-Q8_0.gguf', maker: { temperature: 0.1, top_p: 1, top_k: 50, min_p: 0, repeat_penalty: 1.1 } },
  { name: 'MiniCPM5-2B', large: true, mb: 1561, file: 'openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q4_K_M.gguf', maker: { temperature: 1, top_p: 0.95, top_k: 0, min_p: 0, repeat_penalty: 1 } },
  { name: 'Gemma4-E2B', large: true, mb: 3399, file: 'ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf', mmproj: 'ggml-org/gemma-4-E2B-it-GGUF/resolve/main/mmproj-gemma-4-E2B-it-Q8_0.gguf', maker: { temperature: 1, top_p: 0.95, top_k: 64, min_p: 0, repeat_penalty: 1 } },
  { name: 'Qwen2-VL-2B', large: true, mb: 1696, file: 'ggml-org/Qwen2-VL-2B-Instruct-GGUF/resolve/main/Qwen2-VL-2B-Instruct-Q4_K_M.gguf', mmproj: 'ggml-org/Qwen2-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf', maker: { temperature: 0.01, top_p: 0.001, top_k: 1, min_p: 0, repeat_penalty: 1 } },
  // Only on a computer.
  { name: 'Qwen3.5-4B', desk: true, mb: 2583, file: 'unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_0.gguf', maker: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0, repeat_penalty: 1, presence_penalty: 1.5 } },
  { name: 'Gemma3-4B', desk: true, mb: 3341, file: 'ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf', mmproj: 'ggml-org/gemma-3-4b-it-GGUF/resolve/main/mmproj-model-f16.gguf', maker: { temperature: 1, top_p: 0.95, top_k: 64, min_p: 0, repeat_penalty: 1 } },
  { name: 'GLM-OCR', desk: true, reads: true, mb: 1435, file: 'ggml-org/GLM-OCR-GGUF/resolve/main/GLM-OCR-Q8_0.gguf', mmproj: 'ggml-org/GLM-OCR-GGUF/resolve/main/mmproj-GLM-OCR-Q8_0.gguf', maker: { temperature: 0 } },
];

const ORDER_TOOL = [{ type: 'function', function: {
  name: 'get_order', description: 'Get one order by its number: status, customer, carrier and delivery date.',
  parameters: { type: 'object', properties: { order_id: { type: 'integer', description: 'The order number' } }, required: ['order_id'] },
} }];
const ORDER = '{"order_id":4512,"status":"in transit","carrier":"NordPost","expected_delivery":"2026-12-28"}';
const PHOTOS = {
  sign_fr_12mp: ['Marché', 'mardi au samedi', '7 h 30', '19 h', 'dimanche', 'lundi', '04 55 01 42 88'],
  receipt_fr_12mp: ['CAFÉ DES QUAIS', '14 rue des Tisserands', '69005', '04 55 01 73 26', '13:42', 'Inès', "Soupe à l'oignon", '17,80', 'Quiche lorraine', '12,50',
    'Salade niçoise', '14,90', 'Eau gazeuse', '11,40', 'Tarte aux pommes', '7,20', 'Café crème', '6,60', '70,40', '6,40', '4471', 'Merci et à bientôt'],
};

const round = (value, digits = 1) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);
const letters = (value) => value.toLowerCase().normalize('NFKC').replace(/[^\p{L}\p{N}]+/gu, '');

/**
 * @param find     async (file) => path of a file of MODELS, downloaded when it is not there
 * @param forget   async (file) => removes it again, so that a phone has room for the next one
 * @param layers   async (path) => layers for the graphics processor, as the library says
 * @param photos   { name: path } of the pictures in PHOTOS
 * @param only     names of models, or null: those that fit this phone
 * @param until    no new model starts after this time (Date.now()): a hosted phone is only there for a while
 * @param report   gets each row as soon as it is known
 * The other parameters are those of cases.js.
 */
module.exports = async function runModels({ initLlama, find, forget = async () => {}, layers, photos, cpuMs, freeMB, only = null, options = {}, until = Infinity, log, report }) {
  const start_free = await freeMB();
  // A phone with much memory shows the large ones first, because it may not have time for all.
  const order = start_free > 4000 ? [...MODELS.filter((one) => one.large), ...MODELS.filter((one) => !one.large)] : MODELS;
  for (const one of order.filter(({ name, desk }) => (only ? only.includes(name) : !desk))) {
    const row = { case: `model-${one.name}` };
    if (Date.now() > until) {
      log(`${one.name}: no time left`);
      continue;
    }
    const free = await freeMB();
    if (!only && free < one.mb * 1.1 + 400) {
      log(`${one.name}: needs more memory, ${Math.round(free)} MB are free`);
      report({ ...row, skipped: `${Math.round(free)} MB free` });
      continue;
    }
    let model = null;
    try {
      const downloading = Date.now();
      const path = await find(one.file);
      const mmproj = one.mmproj && await find(one.mmproj);
      row.download_s = round((Date.now() - downloading) / 1000);
      const loading = Date.now();
      const n_gpu_layers = await layers(path);
      model = await initLlama({
        model: path, n_ctx: 4096, n_gpu_layers, is_cpu_only: n_gpu_layers === 0, use_jinja: true, reasoning_format: 'auto', reasoning_budget: 0,
        ...(mmproj ? { mmproj, capabilities: ['vision-chat'] } : {}), ...options,
      });
      Object.assign(row, { backend: model.backend, load_s: round((Date.now() - loading) / 1000), takes_mb: Math.round(free - (await freeMB())), asks: {} });

      const ask = async (name, messages, right, more = {}) => {
        const [cpu, start] = [await cpuMs(), Date.now()];
        let first = 0;
        const reply = await model.completion({ messages, temperature: 0, repeat_penalty: 1, max_tokens: 120, ...more }, (chunk) => {
          if (chunk.content) first = first || Date.now() - start;
        });
        const ms = Date.now() - start;
        if (!reply.success) throw new Error(`${name}: ${reply.error}`);
        const message = reply.choices[0].message;
        const { prompt_n, prompt_ms, predicted_n, predicted_ms } = reply.timings;
        const said = `${message.content || ''}${(message.tool_calls || []).map((call) => `[${call.function.name} ${call.function.arguments}]`).join('')}`.trim();
        const result = right(said, message);
        row.asks[name] = {
          first_word_s: round((first || ms) / 1000, 2), all_s: round(ms / 1000, 2), read_n: prompt_n, read_per_s: round((prompt_n * 1000) / prompt_ms),
          written: predicted_n, write_per_s: round((predicted_n * 1000) / predicted_ms), cpu_ms: cpu === null ? null : Math.round((await cpuMs()) - cpu), right: result, text: said,
        };
        log(`${one.name} ${name}: ${JSON.stringify(row.asks[name])}`);
        return message;
      };

      if (!one.reads) {
        const chat = [{ role: 'system', content: 'Answer in one short sentence.' }, { role: 'user', content: 'What is the capital of Portugal, and which river does it lie on?' }];
        const { content } = await ask('question', chat, (said) => /Lisbon/.test(said) && /Tagus|Tejo/.test(said));
        chat.push({ role: 'assistant', content }, { role: 'user', content: 'Translate your answer into French.' });
        await ask('french', chat, (said) => /Lisbonne/.test(said));

        const agent = [{ role: 'system', content: 'You are the assistant of a small shop. Use a tool when the answer is in the data of the shop.' }, { role: 'user', content: 'Where is my order 4512?' }];
        const { tool_calls } = await ask('tool', agent, (said, message) => (message.tool_calls || []).some((call) => call.function.name === 'get_order' && /4512/.test(call.function.arguments)), { tools: ORDER_TOOL });
        const call = (tool_calls || [])[0] || { id: 'call00001', type: 'function', function: { name: 'get_order', arguments: '{"order_id":4512}' } };
        agent.push({ role: 'assistant', content: '', tool_calls: [call] }, { role: 'tool', tool_call_id: call.id, name: 'get_order', content: ORDER });
        await ask('answer', agent, (said) => /transit/i.test(said) && /28/.test(said), { tools: ORDER_TOOL });
      }
      for (const [name, facts] of one.mmproj ? Object.entries(PHOTOS) : []) {
        await ask(name, [{ role: 'user', content: [
          { type: 'image_url', image_url: { url: `file://${photos[name]}` } },
          { type: 'text', text: 'Write down the text in this photo exactly, line by line, in its language. Nothing else.' },
        ] }], (said) => `${facts.filter((fact) => letters(said).includes(letters(fact))).length} of ${facts.length}`, { max_tokens: 400 });
      }
      row.free_mb = Math.round(await freeMB());
    } catch (error) {
      row.failed = error instanceof Error ? error.message : String(error);
      log(`${one.name} FAILED: ${row.failed}`);
    }
    if (model) await model.release();
    report(row);
    if (one.mmproj) await forget(one.mmproj);
    await forget(one.file);
  }
};
module.exports.MODELS = MODELS;
