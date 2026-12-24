import { useEffect, useRef, useState } from 'react';
import { Platform, ScrollView, StyleSheet, Text } from 'react-native';
import * as RNFS from '@dr.pogodin/react-native-fs';
import { initLlama, loadLlamaModelInfo } from '@novastera-oss/llamarn';
import type { LlamaMessage } from '@novastera-oss/llamarn';

// Runs by itself in about a minute, for phones that are only available for a moment (BrowserStack).
// Every line stays on the screen, so a screenshot is the result, also when the time runs out early.

// The small model first: hosted phones take apps up to 1 GB.
const MODELS = ['Qwen3.5-0.8B-Q4_K_M.gguf', 'Qwen3.5-2B-Q4_K_M.gguf'];

const TOOLS = ['calendar', 'mail', 'contacts', 'notes', 'files', 'maps', 'weather', 'reminders'];
// About 450 tokens, as a small agent's instructions are.
const SYSTEM = 'You are an assistant on a phone. Answer in short sentences.\n' + TOOLS.map((tool) =>
  `The ${tool} tool reads and changes the ${tool} on this phone. Call it only when the question needs it, ` +
  `ask before it deletes or sends anything, and say in plain words what it did and what is still open.`).join('\n');
const QUESTIONS = ['How do rivers shape a valley? Use three sentences.', 'And how do glaciers?'];

async function findModel(): Promise<string> {
  if (Platform.OS === 'ios') {
    for (const name of MODELS) {
      const path = `${RNFS.MainBundlePath}/${name}`;
      if (await RNFS.exists(path)) return path;
    }
    throw new Error('no model in the app');
  }
  const path = `${RNFS.CachesDirectoryPath}/${MODELS[0]}`;
  if (!(await RNFS.exists(path))) await RNFS.copyFileAssets(MODELS[0]!, path);
  return path;
}

function phoneName(): string {
  const c = Platform.constants as { Manufacturer?: string; Model?: string; Release?: string };
  return Platform.OS === 'android' ? `${c.Manufacturer} ${c.Model}, Android ${c.Release}` : `iPhone/iPad, iOS ${Platform.Version}`;
}

const seconds = (since: number) => ((Date.now() - since) / 1000).toFixed(1);
const speed = (tokens: number, ms: number) => (ms > 0 ? ((tokens * 1000) / ms).toFixed(0) : '?');

async function runCheck(log: (line: string) => void) {
  log(phoneName());
  const path = await findModel();

  // A file that does not exist: only what happens once per app start is left to wait for.
  const begin = Date.now();
  let start = begin;
  await loadLlamaModelInfo(`${path}.none`).catch(() => {});
  log(`start ${seconds(start)} s`);

  // A download that went wrong has to end in a message, not in a closed app.
  const broken = `${RNFS.CachesDirectoryPath}/broken.gguf`;
  await RNFS.writeFile(broken, '<html>404 not found</html>');
  const reason = await initLlama({ model: broken, n_ctx: 512 }).then(() => 'loaded', String);
  if (!reason.includes("expected 'GGUF'")) throw new Error(`broken file: ${reason}`);
  log(`broken file: ${reason}`);

  start = Date.now();
  let info = await loadLlamaModelInfo(path);
  log(`${info.description}, info ${seconds(start)} s`);
  log(`GPU ${info.gpuSupported ? 'yes' : 'no'}, layers ${info.optimalGpuLayers} of ${info.n_layers + 1}, free ${Math.round(info.availableMemoryMB)} MB of ${Math.round(info.totalMemoryBytes / 1048576)}`);

  const load = (n_gpu_layers: number) => initLlama({
    model: path,
    n_ctx: 2048,
    n_batch: 512,
    n_gpu_layers,
    chunk_size: n_gpu_layers > 0 ? 128 : 64,
    is_cpu_only: n_gpu_layers === 0,
    use_jinja: true,
  });
  // The CPU, then the GPU if the library recommends it. In this order because a bad GPU driver ends the app.
  for (const processor of ['CPU', 'GPU']) {
    if (processor === 'GPU') {
      // On its first start an Android phone compiles its GPU kernels, and the library says 0 layers until then.
      for (start = Date.now(); info.gpuSupported && info.optimalGpuLayers === 0 && Date.now() - start < 60000;) {
        await new Promise<void>((next) => setTimeout(next, 500));
        info = await loadLlamaModelInfo(path);
      }
      if (info.optimalGpuLayers === 0) break;
      log(`GPU ready ${seconds(begin)} s after the start, layers ${info.optimalGpuLayers}`);
    }
    const n_gpu_layers = processor === 'GPU' ? info.optimalGpuLayers : 0;
    start = Date.now();
    const model = await load(n_gpu_layers);
    log(`${processor}: load ${seconds(start)} s`);
    const messages: LlamaMessage[] = [{ role: 'system', content: SYSTEM }];
    for (const question of QUESTIONS) {
      messages.push({ role: 'user', content: question });
      start = Date.now();
      let first = '';
      const result = await model.completion({ messages, temperature: 0, max_tokens: 64 }, () => {
        first = first || seconds(start);
      });
      const { prompt_n, prompt_ms, predicted_n, predicted_ms } = result.timings;
      log(`${processor}: first word ${first} s, read ${prompt_n} at ${speed(prompt_n, prompt_ms)}/s, wrote ${predicted_n} at ${speed(predicted_n, predicted_ms)}/s`);
      const reply = result.choices?.[0]?.message.content ?? '';
      log(`"${reply.trim()}"`);
      messages.push({ role: 'assistant', content: reply });
    }
    await model.release();
  }

  // Everything is known now.
  start = Date.now();
  info = await loadLlamaModelInfo(path);
  const known = seconds(start);
  start = Date.now();
  const model = await load(info.optimalGpuLayers);
  log(`again: info ${known} s, load ${seconds(start)} s`);
  await model.release();
}

export default function PhoneCheckScreen() {
  const [status, setStatus] = useState('Checking this phone, about a minute…');
  const [lines, setLines] = useState<string[]>([]);
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const start = Date.now();
    const log = (line: string) => setLines((all) => [...all, line]);
    runCheck(log).then(
      () => setStatus(`DONE in ${seconds(start)} s`),
      (error) => setStatus(`FAILED: ${error instanceof Error ? error.message : String(error)}`),
    );
  }, []);

  return (
    <ScrollView contentContainerStyle={styles.page}>
      {/* One text: test tools on Android only read what is on the screen, and all of a text that starts there. */}
      <Text style={styles.line}>{status}</Text>
      <Text style={styles.line}>{lines.join('\n')}</Text>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  page: { padding: 16 },
  line: { fontSize: 16, color: '#111', marginBottom: 6 },
});
