// What we measure before a release. The example app runs this on phones (Phone Check) and
// cpp/tests/test-js-perf.cpp on a Mac, so every number in perf/results was made the same way.
// Plain JavaScript without imports, because the Mac runs this file directly.

const TOOLS = ['calendar', 'mail', 'contacts', 'notes', 'files', 'maps', 'weather', 'reminders'];
// About 450 tokens, as a small agent's instructions are.
const SYSTEM = 'You are an assistant on a phone. Answer in short sentences.\n' + TOOLS.map((tool) =>
  `The ${tool} tool reads and changes the ${tool} on this phone. Call it only when the question needs it, ` +
  `ask before it deletes or sends anything, and say in plain words what it did and what is still open.`).join('\n');
const QUESTIONS = ['How do rivers shape a valley? Use three sentences.', 'And how do glaciers?'];

const round = (value, digits = 1) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);

/**
 * @param initLlama  the library's function
 * @param chat       path of the chat model
 * @param speech     { model, mmproj, clips: [{ name, path, seconds, language }] }, or null to leave speech out
 * @param vision     { mmproj, path } of the chat model's image part and a picture of a newspaper, or null
 * @param gpuLayers  async () => number of layers for the GPU cases, 0 to leave them out
 * @param cpuMs      async () => processor time this app has used so far in ms, or null where it cannot be read
 * @param freeMB     async () => free memory in MB
 * @param log        (line) => void, gets each result in words as soon as it is known
 * @returns one row per case. cpu_load is processor time per second: 1 = one core busy. It stands in for the battery.
 */
module.exports = async function runCases({ initLlama, chat, speech, vision, gpuLayers, cpuMs, freeMB, log }) {
  const rows = [];

  const measured = async (work) => {
    const [cpu, start] = [await cpuMs(), Date.now()];
    const result = await work();
    const ms = Date.now() - start;
    const used = cpu === null ? null : (await cpuMs()) - cpu;
    // `at` lets perf/run.py look up the energy used in that time.
    return { result, seconds: ms / 1000, at: [start, start + ms], cpu_load: used === null ? null : round(used / ms, 2) };
  };

  const loadChat = (n_gpu_layers) => initLlama({
    model: chat,
    n_ctx: 2048,
    n_batch: 512,
    n_gpu_layers,
    is_cpu_only: n_gpu_layers === 0,
    use_jinja: true,
  });
  const loadSpeech = (n_gpu_layers) => initLlama({
    model: speech.model,
    mmproj: speech.mmproj,
    n_ctx: 1024,
    n_batch: 512,
    n_gpu_layers,
    capabilities: ['audio-transcribe'],
  });

  // Two questions: the second one shows whether the first is read again.
  const chatCase = async (name, layers) => {
    const load = await measured(() => loadChat(layers));
    const model = load.result;
    const messages = [{ role: 'system', content: SYSTEM }];
    const row = { case: name, backend: model.backend, load_s: round(load.seconds), turns: [] };
    const talk = await measured(async () => {
      for (const question of QUESTIONS) {
        messages.push({ role: 'user', content: question });
        const start = Date.now();
        let first = 0;
        const reply = await model.completion({ messages, temperature: 0, max_tokens: 64 }, () => {
          first = first || Date.now() - start;
        });
        const { prompt_n, prompt_ms, predicted_n, predicted_ms } = reply.timings;
        const text = (reply.choices[0].message.content || '').trim();
        messages.push({ role: 'assistant', content: text });
        row.turns.push({
          first_word_s: round(first / 1000, 2),
          read_n: prompt_n,
          read_per_s: round((prompt_n * 1000) / prompt_ms),
          write_per_s: round((predicted_n * 1000) / predicted_ms),
          text,
        });
        const turn = row.turns[row.turns.length - 1];
        log(`${name}: first word ${turn.first_word_s} s, read ${prompt_n} at ${turn.read_per_s}/s, wrote ${predicted_n} at ${turn.write_per_s}/s`);
        log(`"${text}"`);
      }
    });
    row.cpu_load = talk.cpu_load;
    row.at = talk.at;
    row.free_mb = Math.round(await freeMB());
    log(`${name}: load ${row.load_s} s, cores busy ${row.cpu_load === null ? '?' : row.cpu_load}, free ${row.free_mb} MB`);
    await model.release();
    rows.push(row);
  };

  // Every clip twice: a GPU is slow the first time, and the second round shows a phone getting warm.
  const speechCase = async (name, layers) => {
    const load = await measured(() => loadSpeech(layers));
    const model = load.result;
    const row = { case: name, backend: model.backend, load_s: round(load.seconds), texts: {} };
    const total = speech.clips.reduce((sum, clip) => sum + clip.seconds, 0);
    for (const key of ['first_round', 'times_real_time']) {
      const all = await measured(async () => {
        for (const clip of speech.clips) {
          row.texts[clip.name] = (await model.transcribeAudio(clip.path, { language: clip.language })).text;
        }
      });
      row[key] = round(total / all.seconds);
      row.cpu_load = all.cpu_load;
      row.at = all.at;
    }
    row.free_mb = Math.round(await freeMB());
    log(`${name}: ${Math.round(total)} s of speech at ${row.first_round}x, then ${row.times_real_time}x real time`);
    log(`${name}: load ${row.load_s} s, cores busy ${row.cpu_load === null ? '?' : row.cpu_load}, free ${row.free_mb} MB`);
    await model.release();
    rows.push(row);
  };

  // As a voice assistant works: both models loaded, the recording goes to one and its text to the other.
  const bothCase = async (name, layers) => {
    const [voice, model] = [await loadSpeech(layers), await loadChat(layers)];
    const clip = speech.clips[0];
    const start = Date.now();
    const { text } = await voice.transcribeAudio(clip.path, { language: clip.language });
    let first = 0;
    const reply = await model.completion(
      { messages: [{ role: 'user', content: `Which device is this about? "${text}"` }], temperature: 0, max_tokens: 24 },
      () => { first = first || Date.now() - start; });
    const row = {
      case: name,
      backend: model.backend,
      first_word_s: round(first / 1000, 2),
      free_mb: Math.round(await freeMB()),
      text: (reply.choices[0].message.content || '').trim(),
    };
    log(`${name}: ${Math.round(clip.seconds)} s of speech to first word of the answer ${row.first_word_s} s, free ${row.free_mb} MB`);
    log(`"${row.text}"`);
    await voice.release();
    await model.release();
    rows.push(row);
  };

  // A picture with each question: reading it is most of the wait, and nothing of it is reused.
  const imageCase = async (name, layers) => {
    const load = await measured(() => initLlama({
      model: chat,
      mmproj: vision.mmproj,
      n_ctx: 2048,
      n_batch: 512,
      n_gpu_layers: layers,
      is_cpu_only: layers === 0,
      use_jinja: true,
      capabilities: ['vision-chat'],
    }));
    const model = load.result;
    const row = { case: name, backend: model.backend, load_s: round(load.seconds), turns: [] };
    const talk = await measured(async () => {
      for (const question of ['Which newspaper is this? Answer with its name only.', 'What is the main headline?']) {
        const content = [{ type: 'image_url', image_url: { url: `file://${vision.path}` } }, { type: 'text', text: question }];
        const start = Date.now();
        let first = 0;
        const reply = await model.completion({ messages: [{ role: 'user', content }], temperature: 0, max_tokens: 32 }, () => {
          first = first || Date.now() - start;
        });
        const text = (reply.choices[0].message.content || '').trim();
        row.turns.push({ first_word_s: round(first / 1000, 2), read_n: reply.usage.prompt_tokens, text });
        log(`${name}: first word ${round(first / 1000, 2)} s, picture and question ${reply.usage.prompt_tokens} tokens`);
        log(`"${text}"`);
      }
    });
    row.cpu_load = talk.cpu_load;
    row.at = talk.at;
    row.free_mb = Math.round(await freeMB());
    log(`${name}: load ${row.load_s} s, cores busy ${row.cpu_load === null ? '?' : row.cpu_load}, free ${row.free_mb} MB`);
    await model.release();
    rows.push(row);
  };

  // The CPU first, because a bad GPU driver ends the app.
  await chatCase('chat-cpu', 0);
  if (vision) await imageCase('image-cpu', 0);
  if (speech) {
    await speechCase('speech-cpu', 0);
    await bothCase('both-cpu', 0);
  }
  const layers = await gpuLayers();
  if (layers > 0) {
    await chatCase('chat-gpu', layers);
    if (vision) await imageCase('image-gpu', layers);
    if (speech) {
      await speechCase('speech-gpu', layers);
      await bothCase('both-gpu', layers);
    }
  }
  // Again, now that the phone has worked for a while: how much slower it is when warm.
  await chatCase('chat-warm', layers);
  return rows;
};
