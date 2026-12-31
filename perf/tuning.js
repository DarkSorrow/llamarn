// Measurements that decide the library's defaults, not part of the check before a release. The example app runs
// them with the Phone Tuning button. Plain JavaScript, as cases.js.

// What to run: 'write' (guessing ahead), 'cores', 'photos', 'cache' (the chat memory in q8_0), 'loop' (answers until the time
// is over), 'toolarge' (a model the phone has no room for, iPhones only), and from earlier rounds 'tail' and 'chunk'.
const WHAT = ['toolarge', 'cache', 'loop'];
// A model that keeps the whole chat in memory, unlike Qwen3.5 and LFM.
const KEEPS_ALL = 'unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf';
const TOO_LARGE = 'unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_0.gguf';
const CHUNKS = [64, 128, 256, 512];
const GUESSES = { off: [], ngram: ['ngram'], mtp: ['mtp'], both: ['ngram', 'mtp'] };
const KINDS = ['off', 'ngram']; // which of them. 'mtp' and 'both' need an app with --model MTP
const CORES = [0, 2, 3, 4]; // 0 = what the library picks
// How many tokens a photo may take, and what has to be read on each photo.
const PHOTO_TOKENS = [256, 512, 1024];
const SIGN = ['Marché', 'mardi au samedi', '7 h 30', '19 h', 'dimanche', 'lundi', '04 55 01 42 88'];
const PHOTOS = {
  sign_fr_12mp: SIGN,
  sign_fr_sideways: SIGN,
  sign_fr_heic: SIGN,
  receipt_fr_12mp: ['CAFÉ DES QUAIS', '14 rue des Tisserands', '69005', '04 55 01 73 26', '20817', '13:42', 'Inès', "Soupe à l'oignon", '17,80', 'Quiche lorraine', '12,50',
    'Salade niçoise', '14,90', 'Eau gazeuse 50 cl', '11,40', 'Tarte aux pommes', '7,20', 'Café crème', '6,60', '70,40', '10,0', '6,40', '4471', '14 jours', '000 111 222 00033', 'Merci et à bientôt'],
};
const SENTENCES = [
  'The river starts as a small stream high in the mountains and grows with every valley it passes.',
  'Rain and melting snow carry sand and stones down the slopes, and the water cuts deeper each year.',
  'Near the sea the land is flat, the river slows down, and the sand it carried settles on both sides.',
  'People built towns there early, because the ground is rich and boats reach the villages upstream.',
];
// A short talk with everything an app writes: tool calls, answers from their results, a message, plain sentences.
const text = (description) => ({ type: 'string', description });
const tool = (name, description, properties) => ({
  type: 'function', function: { name, description, parameters: { type: 'object', properties, required: Object.keys(properties) } },
});
const TOOLS = [
  tool('get_order', 'Get one order by its number: status, customer, carrier and delivery date.', { order_id: { type: 'integer', description: 'The order number' } }),
  tool('create_task', 'Create a task for the user.', { title: text('What to do'), due: text('When, as the user said it, for example "Monday 09:00"') }),
];
const ORDER = { order_id: 4512, status: 'in transit', customer: { name: 'Clara Moreau', phone: '+33 4 55 01 42 88', city: 'Lyon' }, carrier: 'NordPost', expected_delivery: '2026-12-28', items: [{ sku: 'LMP-20', name: 'Desk lamp', quantity: 2 }] };
const INSTRUCTIONS = `You are the assistant of a small company's app. Use a tool when the answer is in the company's data, and never guess such data.
Answer in one or two short sentences, in the user's language.
When the user names an order number, call the tool with it at once. Make only the calls the user asked for.`;
const calls = (id, name, args) => ({ role: 'assistant', content: '', tool_calls: [{ id, type: 'function', function: { name, arguments: JSON.stringify(args) } }] });
const returns = (id, name, result) => ({ role: 'tool', tool_call_id: id, name, content: JSON.stringify(result) });
// The model answers wherever an assistant message with `part` stands. What it writes is measured, and the talk goes on with
// the message from here, so that every setting gets the same questions.
const TALK = [
  { role: 'system', content: INSTRUCTIONS },
  { role: 'user', content: 'Where is order 4498?' },
  calls('call_1', 'get_order', { order_id: 4498 }),
  returns('call_1', 'get_order', { order_id: 4498, status: 'delivered', customer: { name: 'Tom Baker', phone: '+33 4 55 01 77 12', city: 'Nice' }, carrier: 'NordPost', delivered: '2026-12-18' }),
  { role: 'assistant', content: 'Order 4498 was delivered to Tom Baker in Nice on 18 December 2026.' },
  { role: 'user', content: 'And where is my order 4512?' },
  { part: 'tool', ...calls('call_2', 'get_order', { order_id: 4512 }) },
  returns('call_2', 'get_order', ORDER),
  { part: 'tool', role: 'assistant', content: 'Order 4512 is in transit with NordPost and should arrive on 28 December 2026.' },
  { role: 'user', content: 'Which customer is it for, and what is the phone number?' },
  { part: 'tool', role: 'assistant', content: 'It is for Clara Moreau in Lyon. Her phone number is +33 4 55 01 42 88.' },
  { role: 'user', content: 'Create a task to call her on Monday at 9.' },
  { part: 'tool', ...calls('call_3', 'create_task', { title: 'Call Clara Moreau at +33 4 55 01 42 88', due: 'Monday 09:00' }) },
  returns('call_3', 'create_task', { task_id: 301, created: true, title: 'Call Clara Moreau at +33 4 55 01 42 88', due: 'Monday 09:00' }),
  { part: 'tool', role: 'assistant', content: 'The task to call Clara Moreau on Monday at 09:00 is created.' },
  { role: 'user', content: 'Write her a friendly message in French, three sentences, that says when the lamps arrive.' },
  { part: 'text', role: 'assistant', content: 'Bonjour Clara, vos deux lampes de bureau sont en route. Elles arriveront le 28 décembre 2026. Merci beaucoup pour votre commande !' },
  { role: 'user', content: 'Explain in four sentences how a warm light helps to sell furniture.' },
  { part: 'text', role: 'assistant', content: 'A warm light makes a room feel calm and lived in. Wood and fabric look richer under it. Customers stay longer and picture the furniture at home. That makes it easier to decide.' },
  // Everyday questions: nothing to copy, so every guess here is likely a wrong one.
  { role: 'user', content: 'How do rivers shape a valley? Use three sentences.' },
  { part: 'plain', role: 'assistant', content: 'Rivers cut into the ground and carry stones and sand away. Over thousands of years the cut becomes a deep valley. Near the sea the river slows down and drops what it carried.' },
  { role: 'user', content: 'And how do glaciers?' },
  { part: 'plain', role: 'assistant', content: 'Glaciers are heavy masses of ice that slide slowly downhill. They scrape the rock on both sides and leave a wide valley with steep walls.' },
  { role: 'user', content: 'Give me three ideas to get more customers into my shop.' },
  { part: 'plain', role: 'assistant', content: '' },
];

const round = (value, digits = 1) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);

/**
 * @param gapMs   () => function that ends the measurement and returns the longest time between two screen frames in ms
 * @param photos  { name: path } of the pictures in PHOTOS, and mmproj, the image part of the chat model
 * @param find    async (file) => path of a file of https://huggingface.co, downloaded when it is not there
 * @param ios     true on an iPhone
 * @param larger  async () => path of a second, larger model for 'write', or null
 * @param until   no new measurement starts after this time (Date.now()): a hosted phone is only there for a while
 * @param report  gets each row as soon as it is known
 * The other parameters are those of cases.js.
 */
module.exports = async function runTuning({ initLlama, chat, find, ios = false, larger, photos, mmproj, gpuLayers, cpuMs, gapMs, freeMB, what = WHAT, until = Infinity, log, report = () => {} }) {
  const rows = { push: report };
  const load = (n_gpu_layers, chunk_size, more = {}) => initLlama({
    model: chat, n_ctx: 2048, n_batch: 512, n_gpu_layers, chunk_size, is_cpu_only: n_gpu_layers === 0, ...more,
  });
  const ask = (model, prompt, max_tokens, onWord) =>
    model.completion({ prompt, temperature: 0, max_tokens, reset_kv_cache: true }, onWord);

  // Every size twice, the second time backwards: a phone that gets warm must not decide which one is best.
  const chunkCase = async (name, layers) => {
    // Numbered, so that no part of the text repeats.
    const prompt = Array.from({ length: 50 }, (_, i) => `${i + 1}. ${SENTENCES[i % SENTENCES.length]}`).join('\n') + '\nIn short,';
    const row = { case: `chunk-${name}`, sizes: [] };
    for (const chunk_size of [...CHUNKS, ...[...CHUNKS].reverse()]) {
      const model = await load(layers, chunk_size);
      const [cpu, stop, start] = [await cpuMs(), gapMs(), Date.now()];
      let first = 0;
      const reply = await ask(model, prompt, 4, () => { first = first || Date.now() - start; });
      const ms = Date.now() - start;
      const size = {
        chunk_size,
        first_word_s: round(first / 1000, 3),
        read_n: reply.timings.prompt_n,
        read_per_s: round((reply.timings.prompt_n * 1000) / reply.timings.prompt_ms),
        cpu_load: cpu === null ? null : round(((await cpuMs()) - cpu) / ms, 2),
        gap_ms: Math.round(stop()),
      };
      row.sizes.push(size);
      log(`${row.case} ${chunk_size}: first word ${size.first_word_s} s, read ${size.read_n} at ${size.read_per_s}/s, cores busy ${size.cpu_load}, longest frame gap ${size.gap_ms} ms`);
      await model.release();
    }
    rows.push(row);
  };

  // The last piece of a prompt is often only a few tokens, and GPU kernels have their own code for that.
  const tailCase = async (name, layers) => {
    const model = await load(layers, 128);
    const row = { case: `tail-${name}`, texts: {} };
    for (const tail of [1, 2, 3, 4, 5]) {
      let prompt = SENTENCES.join(' ');
      for (let words = 0; words < 300; words++) {
        if ((await model.tokenize({ content: prompt })).tokens.length % 128 === tail) break;
        prompt = `Read this. ${prompt}`;
      }
      const reply = await ask(model, prompt, 24);
      // Not timings.prompt_n, which can be one too high.
      const read = reply.promptTokens;
      if (read % 128 !== tail) throw new Error(`the last piece has ${read % 128} tokens, not ${tail}`);
      row.texts[tail] = reply.text;
      log(`${row.case} ${read} tokens, last piece ${tail}: "${reply.text}"`);
    }
    await model.release();
    rows.push(row);
  };

  // The same talk with each kind of guessing, then backwards. Whatever the text, the time per token is comparable.
  const writeCase = async (name, path, layers) => {
    let first = null;
    const order = [...KINDS, ...[...KINDS].reverse()];
    // Twice with the small model, so that a phone that gets warm does not decide. A slow phone has no time for more.
    for (const kind of name === 'larger' ? order : [...order, ...order]) {
      if (Date.now() > until) return log(`write-${name}: no time left for ${kind}`);
      const free = await freeMB();
      const model = await initLlama({
        model: path, n_ctx: 4096, n_gpu_layers: layers, is_cpu_only: layers === 0, use_jinja: true,
        reasoning_format: 'auto', reasoning_budget: 0, parallel_tool_calls: false, speculative: { types: GUESSES[kind] },
      });
      const row = { case: `write-${name}`, guess: kind, backend: model.backend, parts: {} };
      const messages = [];
      const texts = [];
      for (const { part, ...message } of TALK) {
        if (part) {
          const [cpu, start] = [await cpuMs(), Date.now()];
          const reply = await model.completion({ messages, tools: TOOLS, tool_choice: 'auto', temperature: 0, repeat_penalty: 1.05, repeat_last_n: 64, max_tokens: 160 });
          const ms = Date.now() - start;
          if (!reply.success) throw new Error(reply.error);
          const sum = row.parts[part] = row.parts[part] || { written: 0, write_ms: 0, read_n: 0, read_ms: 0, guessed: 0, right: 0, cpu_ms: 0 };
          sum.written += reply.usage.completion_tokens;
          sum.write_ms += Math.round(ms - reply.timings.prompt_ms);
          sum.read_n += reply.timings.prompt_n;
          sum.read_ms += Math.round(reply.timings.prompt_ms);
          sum.guessed += reply.draft_tokens || 0;
          sum.right += reply.draft_tokens_accepted || 0;
          sum.cpu_ms = cpu === null ? null : Math.round(sum.cpu_ms + (await cpuMs()) - cpu);
          const { content, tool_calls } = reply.choices[0].message;
          texts.push(`${content || ''}${(tool_calls || []).map((call) => `[${call.function.name} ${call.function.arguments}]`).join('')}`);
        }
        messages.push(message);
      }
      row.takes_mb = Math.round(free - (await freeMB()));
      await model.release();
      const all = texts.join(' | ');
      row.same_text = first === null || all === first;
      if (first === null) row.text = first = all;
      else if (!row.same_text) row.text = all;
      for (const sum of Object.values(row.parts)) sum.ms_per_token = round(sum.write_ms / sum.written);
      log(`${row.case} ${kind} on ${row.backend}: ${Object.entries(row.parts).map(([part, sum]) => `${part} ${sum.ms_per_token} ms a token, ${sum.right} of ${sum.guessed} right, cores ${sum.cpu_ms} ms`).join('; ')}, takes ${row.takes_mb} MB${row.same_text ? '' : ', other text'}`);
      rows.push(row);
    }
  };

  // The same text read and answered with more and more threads, then backwards. Loaded anew each time, because that is
  // when the threads get their cores.
  const coresCase = async (name, layers) => {
    const row = { case: `cores-${name}`, runs: [] };
    const prompt = `${SENTENCES.join(' ')} ${SENTENCES.join(' ')} The history of rivers is long:`;
    for (const cores of [...CORES, ...[...CORES].reverse()]) {
      const [before_mb, loading] = [Math.round(await freeMB()), Date.now()];
      const model = await load(layers, undefined, cores ? { n_threads: cores } : {});
      const load_s = round((Date.now() - loading) / 1000);
      row.backend = model.backend;
      const [cpu, start] = [await cpuMs(), Date.now()];
      const reply = await model.completion({ prompt, temperature: 0, max_tokens: 64, ignore_eos: true, reset_kv_cache: true });
      const { prompt_n, prompt_ms, predicted_n, predicted_ms } = reply.timings;
      const run = { cores: model.n_threads, own: !cores, before_mb, load_s, read_per_s: round((prompt_n * 1000) / prompt_ms), per_s: round((predicted_n * 1000) / predicted_ms), ms: Date.now() - start, cpu_ms: cpu === null ? null : Math.round((await cpuMs()) - cpu) };
      row.runs.push(run);
      log(`${row.case} on ${row.backend}, ${run.cores} threads${run.own ? ' (own choice)' : ''}: reads ${run.read_per_s}, writes ${run.per_s} tokens/s, cores busy for ${run.cpu_ms} ms`);
      await model.release();
    }
    rows.push(row);
  };

  const letters = (value) => value.toLowerCase().normalize('NFKC').replace(/[^\p{L}\p{N}]+/gu, '');
  // Reads every photo with less and more tokens. The time to the first word is the wait after taking a photo.
  const photosCase = async (layers) => {
    for (const image_max_tokens of PHOTO_TOKENS) {
      const model = await initLlama({
        model: chat, mmproj, capabilities: ['vision-chat'], image_max_tokens, n_ctx: 4096, n_gpu_layers: layers, is_cpu_only: layers === 0,
        use_jinja: true, reasoning_budget: 0,
      });
      for (const [name, facts] of Object.entries(PHOTOS)) {
        if (Date.now() > until) return log(`photos: no time left for ${image_max_tokens} ${name}`);
        const start = Date.now();
        let first = 0;
        const reply = await model.completion({
          messages: [{ role: 'user', content: [
            { type: 'image_url', image_url: { url: `file://${photos[name]}` } },
            { type: 'text', text: 'Write down the text in this photo exactly, line by line, in its language. Nothing else.' },
          ] }],
          temperature: 0, repeat_penalty: 1, max_tokens: 400,
        }, (chunk) => { if (chunk.content) first = first || Date.now() - start; });
        const found = reply.success ? reply.choices[0].message.content || '' : reply.error;
        const missing = facts.filter((fact) => !letters(found).includes(letters(fact)));
        const row = { case: `photo-${name}`, max: image_max_tokens, backend: model.backend, read_n: reply.usage ? reply.usage.prompt_tokens : null, first_word_s: round(first / 1000, 2), all_s: round((Date.now() - start) / 1000, 2), right: `${facts.length - missing.length} of ${facts.length}`, missing, text: found, free_mb: Math.round(await freeMB()) };
        log(`${row.case} at most ${image_max_tokens}: ${row.read_n} tokens, first word ${row.first_word_s} s, ${row.right} right${missing.length ? `, missing ${missing.join(' / ')}` : ''}`);
        rows.push(row);
      }
      await model.release();
    }
  };

  // A long chat with a tool call at its end, with the memory of the chat in full and in half. Then again, backwards.
  const cacheCase = async (path, layers) => {
    for (const kind of ['f16', 'q8_0', 'q8_0', 'f16']) {
      if (Date.now() > until) return log(`cache: no time left for ${kind}`);
      const free = await freeMB();
      const model = await initLlama({
        model: path, n_ctx: 8192, n_gpu_layers: layers, is_cpu_only: layers === 0, use_jinja: true,
        reasoning_format: 'auto', reasoning_budget: 0, cache_type_k: kind, cache_type_v: kind,
      });
      const row = { case: 'cache', kind, backend: model.backend, turns: [] };
      // About 3,000 tokens before the first question, with one fact to find again.
      const notes = Array.from({ length: 110 }, (_, i) => `${i + 1}. ${i === 40 ? 'The key to the boat house is under the blue flower pot.' : SENTENCES[i % SENTENCES.length]}`).join('\n');
      const messages = [{ role: 'system', content: `${INSTRUCTIONS}\n\nNotes of the user:\n${notes}` }];
      const turn = async (content, right) => {
        messages.push({ role: 'user', content });
        const start = Date.now();
        let first = 0;
        const reply = await model.completion({ messages, tools: TOOLS, tool_choice: 'auto', temperature: 0, repeat_penalty: 1, max_tokens: 100 },
          () => { first = first || Date.now() - start; });
        if (!reply.success) throw new Error(`cache ${kind}: ${reply.error}`);
        const { content: words, tool_calls } = reply.choices[0].message;
        const said = `${words || ''}${(tool_calls || []).map((call) => `[${call.function.name} ${call.function.arguments}]`).join('')}`;
        const { prompt_n, prompt_ms, predicted_n, predicted_ms } = reply.timings;
        row.turns.push({ first_word_s: round((first || Date.now() - start) / 1000, 2), read_n: prompt_n, read_per_s: round((prompt_n * 1000) / prompt_ms), write_per_s: round((predicted_n * 1000) / predicted_ms), right: right.test(said), text: said });
        messages.push({ role: 'assistant', content: words || '', ...(tool_calls && tool_calls.length ? { tool_calls } : {}) });
        if (tool_calls && tool_calls.length) messages.push(...tool_calls.map((call) => returns(call.id, call.function.name, ORDER)));
      };
      await turn('Where is the key to the boat house?', /blue|flower/i);
      await turn('Where is order 4512?', /get_order.*4512/);
      await turn('How do rivers shape a valley? Use three sentences.', /valley|water|river/i);
      row.free_mb = Math.round(await freeMB());
      row.takes_mb = Math.round(free - row.free_mb);
      await model.release();
      log(`cache ${kind} on ${row.backend}: takes ${row.takes_mb} MB, ${row.turns.map((one) => `${one.first_word_s} s ${one.right ? 'right' : 'WRONG'}`).join(', ')}`);
      rows.push(row);
    }
  };

  // Answers without a pause until the time is over. A phone that crashes under load does not reach the end.
  const loopCase = async (path, layers) => {
    const model = await initLlama({ model: path, n_ctx: 2048, n_gpu_layers: layers, is_cpu_only: layers === 0, use_jinja: true, reasoning_budget: 0 });
    const row = { case: 'loop', backend: model.backend, answers: 0, empty: 0, different: 0, per_s: [] };
    const known = {};
    for (let start = Date.now(); Date.now() < until; row.loop_s = Math.round((Date.now() - start) / 1000)) {
      const content = [`${SENTENCES.join(' ')} Say this in one sentence.`, 'Explain in four sentences how a warm light helps to sell furniture.', 'And how do glaciers shape a valley?'][row.answers % 3];
      const reply = await model.completion({ messages: [{ role: 'user', content }], temperature: 0, max_tokens: 160 });
      if (!reply.success) throw new Error(`loop, answer ${row.answers + 1}: ${reply.error}`);
      const said = reply.choices[0].message.content || '';
      known[content] = known[content] || said;
      row.answers += 1;
      row.empty += said.trim() ? 0 : 1;
      row.different += said === known[content] ? 0 : 1;
      row.per_s.push(round((reply.timings.predicted_n * 1000) / reply.timings.predicted_ms));
    }
    await model.release();
    log(`loop on ${row.backend}: ${row.answers} answers in ${row.loop_s} s, ${row.empty} empty, ${row.different} different from the first time, ${row.per_s[0]} to ${row.per_s[row.per_s.length - 1]} tokens/s`);
    rows.push(row);
  };

  // Everything on the GPU of a phone that has no room for it: fewer layers or a clear no, never an empty answer that says it is fine.
  const tooLargeCase = async () => {
    const row = { case: 'toolarge', free_mb: Math.round(await freeMB()) };
    const path = await find(TOO_LARGE);
    const start = Date.now();
    try {
      const model = await initLlama({ model: path, n_ctx: 8192, n_gpu_layers: 99, use_jinja: true, reasoning_budget: 0 });
      Object.assign(row, { load_s: round((Date.now() - start) / 1000), backend: model.backend, gpu_layers: model.n_gpu_layers, left_mb: Math.round(await freeMB()), texts: {} });
      for (const content of ['What is the capital of Portugal?', `${SENTENCES.join(' ')} ${SENTENCES.join(' ')} Say this in one sentence.`]) {
        const reply = await model.completion({ messages: [{ role: 'user', content }], temperature: 0, max_tokens: 40 });
        const said = reply.success ? reply.choices[0].message.content || '' : '';
        row.texts[content.slice(0, 20)] = reply.success ? said : `ERROR ${reply.error}`;
        row.right = row.right !== false && (reply.success ? said.trim().length > 0 : Boolean(reply.error));
      }
      await model.release();
    } catch (error) {
      row.rejected = String(error && error.message || error);
      row.right = true;
    }
    log(`toolarge: ${JSON.stringify(row)}`);
    rows.push(row);
  };

  const layers = await gpuLayers();
  for (const [name, n] of layers > 0 ? [['cpu', 0], ['gpu', layers]] : [['cpu', 0]]) {
    if (what.includes('tail')) await tailCase(name, n);
    if (what.includes('chunk')) await chunkCase(name, n);
    if (what.includes('cores')) await coresCase(name, n);
  }
  if (what.includes('photos')) await photosCase(layers);
  if (what.includes('toolarge') && ios) await tooLargeCase();
  if (what.includes('cache') || what.includes('loop')) {
    const path = await find(KEEPS_ALL);
    if (what.includes('cache')) await cacheCase(path, layers);
    if (what.includes('loop')) await loopCase(path, layers);
  }
  if (what.includes('write')) {
    await writeCase('small', chat, layers);
    const path = larger && Date.now() < until ? await larger() : null;
    if (path) await writeCase('larger', path, layers);
  }
};
module.exports.WHAT = WHAT;
