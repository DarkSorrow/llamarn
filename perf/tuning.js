// Measurements that decide the library's defaults, not part of the check before a release. The example app runs
// them with the Phone Tuning button. Plain JavaScript, as cases.js.

const CHUNKS = [64, 128, 256, 512];
const SENTENCES = [
  'The river starts as a small stream high in the mountains and grows with every valley it passes.',
  'Rain and melting snow carry sand and stones down the slopes, and the water cuts deeper each year.',
  'Near the sea the land is flat, the river slows down, and the sand it carried settles on both sides.',
  'People built towns there early, because the ground is rich and boats reach the villages upstream.',
];
const round = (value, digits = 1) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);

/**
 * @param gapMs  () => function that ends the measurement and returns the longest time between two screen frames in ms
 * The other parameters are those of cases.js.
 */
module.exports = async function runTuning({ initLlama, chat, gpuLayers, cpuMs, gapMs, log }) {
  const rows = [];
  const load = (n_gpu_layers, chunk_size) => initLlama({
    model: chat, n_ctx: 2048, n_batch: 512, n_gpu_layers, chunk_size, is_cpu_only: n_gpu_layers === 0,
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

  await tailCase('cpu', 0);
  await chunkCase('cpu', 0);
  const layers = await gpuLayers();
  if (layers > 0) {
    await tailCase('gpu', layers);
    await chunkCase('gpu', layers);
  }
  return rows;
};
