import { useEffect, useRef, useState } from 'react';
import { Image, Platform, ScrollView, StyleSheet, Text } from 'react-native';
import * as RNFS from '@dr.pogodin/react-native-fs';
import { initLlama, loadLlamaModelInfo } from '@novastera-oss/llamarn';

// Runs the measurements of perf/cases.js by itself, for phones that are only available for a moment.
// Every line stays on the screen, and perf/run.py reads the PERF lines from the phone's log.

const runCases = require('../../perf/cases.js');
const REFS: Record<string, { language: string; seconds: number }> = require('../../perf/audio/refs.json');
const CLIPS: Record<string, number> = {
  'en-0': require('../../perf/audio/en-0.flac'),
  'en-1': require('../../perf/audio/en-1.flac'),
  'fr-0': require('../../perf/audio/fr-0.flac'),
  'es-0': require('../../perf/audio/es-0.flac'),
  'de-0': require('../../perf/audio/de-0.flac'),
  'ja-0': require('../../perf/audio/ja-0.flac'),
  'long-en': require('../../perf/audio/long-en.flac'),
};

const PICTURE: number = require('../../cpp/llama.cpp/tools/mtmd/test-1.jpeg');

const HUGGING_FACE = 'https://huggingface.co/ggml-org/cohere-transcribe-2.0-nano-GGUF/resolve/main';
const IMAGE_PART = 'https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-Qwen3.5-0.8B-Q8_0.gguf';
const SPEECH = 'cohere-transcribe-2.0-nano-Q8_0.gguf';
// The small model first: hosted phones take apps up to 1 GB.
const MODELS = ['Qwen3.5-0.8B-Q4_K_M.gguf', 'Qwen3.5-2B-Q4_K_M.gguf'];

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

async function download(url: string, path: string) {
  // Under another name until it is complete.
  const { statusCode } = await RNFS.downloadFile({ fromUrl: url, toFile: `${path}.part` }).promise;
  if (statusCode !== 200) throw new Error(`download ${url}: ${statusCode}`);
  await RNFS.moveFile(`${path}.part`, path);
}

// Not in the app, because that would make it too large for hosted phones.
async function findDownload(url: string): Promise<string> {
  const path = `${RNFS.CachesDirectoryPath}/${url.slice(url.lastIndexOf('/') + 1)}`;
  if (!(await RNFS.exists(path))) await download(url, path);
  return path;
}

async function findAsset(asset: number, name: string): Promise<string> {
  const { uri } = Image.resolveAssetSource(asset)!;
  if (uri.startsWith('file:')) return uri.slice('file://'.length);
  const path = `${RNFS.CachesDirectoryPath}/${name}`;
  if (await RNFS.exists(path)) return path;
  // From Metro in a debug build, from the app's resources in a release build.
  if (uri.startsWith('http')) await download(uri, path);
  else if (name.endsWith('.flac')) await RNFS.copyFileRes(`${uri}.flac`, path);
  else await RNFS.copyFileRes(`${uri}.jpeg`, path);
  return path;
}

function phoneName(): string {
  const c = Platform.constants as { Manufacturer?: string; Model?: string; Release?: string };
  return Platform.OS === 'android' ? `${c.Manufacturer} ${c.Model}, Android ${c.Release}` : `iPhone/iPad, iOS ${Platform.Version}`;
}

/** Processor time of this app. An iPhone does not tell. */
async function cpuMs(): Promise<number | null> {
  if (Platform.OS !== 'android') return null;
  const stat = await RNFS.readFile('/proc/self/stat');
  // After the name in brackets: utime and stime, in hundredths of a second.
  const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
  return (Number(fields[11]) + Number(fields[12])) * 10;
}

const seconds = (since: number) => ((Date.now() - since) / 1000).toFixed(1);

async function runCheck(log: (line: string) => void) {
  const report = (row: object) => {
    const line = `PERF ${JSON.stringify(row)}`;
    console.log(line);
    if (Platform.OS === 'ios') log(line); // a release build's console is not in an iPhone's log
  };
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
  const ram = Math.round(info.totalMemoryBytes / 1048576);
  log(`${info.description}, info ${seconds(start)} s`);
  log(`GPU ${info.gpuSupported ? 'yes' : 'no'}, layers ${info.optimalGpuLayers} of ${info.n_layers + 1}, free ${Math.round(info.availableMemoryMB)} MB of ${ram}`);
  report({ device: phoneName(), ram_mb: ram, chat_model: info.description });

  start = Date.now();
  const speech = { model: await findDownload(`${HUGGING_FACE}/${SPEECH}`), mmproj: await findDownload(`${HUGGING_FACE}/mmproj-${SPEECH}`) };
  const clips = [];
  for (const [name, ref] of Object.entries(REFS)) clips.push({ ...ref, name, path: await findAsset(CLIPS[name]!, `${name}.flac`) });
  const vision = info.description.includes('0.8B')
    ? { mmproj: await findDownload(IMAGE_PART), path: await findAsset(PICTURE, 'newspaper.jpeg') } : null;
  log(`image part, speech model and recordings ready ${seconds(start)} s`);

  const rows: object[] = await runCases({
    initLlama,
    chat: path,
    speech: { ...speech, clips },
    vision,
    gpuLayers: async () => {
      // On its first start an Android phone compiles its GPU kernels, and the library says 0 layers until then.
      for (start = Date.now(); info.gpuSupported && info.optimalGpuLayers === 0 && Date.now() - start < 60000;) {
        await new Promise<void>((next) => setTimeout(next, 500));
        info = await loadLlamaModelInfo(path);
      }
      if (info.optimalGpuLayers > 0) log(`GPU ready ${seconds(begin)} s after the start, layers ${info.optimalGpuLayers}`);
      return info.optimalGpuLayers;
    },
    cpuMs,
    freeMB: async () => (await loadLlamaModelInfo(path)).availableMemoryMB,
    log,
  });
  rows.forEach(report);

  // Everything is known now.
  start = Date.now();
  info = await loadLlamaModelInfo(path);
  const known = seconds(start);
  start = Date.now();
  const model = await initLlama({ model: path, n_ctx: 2048, n_gpu_layers: info.optimalGpuLayers });
  log(`again: info ${known} s, load ${seconds(start)} s`);
  await model.release();
  report({ done: true });
}

export default function PhoneCheckScreen() {
  const [status, setStatus] = useState('Checking this phone, a few minutes…');
  const [lines, setLines] = useState<string[]>([]);
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const start = Date.now();
    const log = (line: string) => setLines((all) => [...all, line]);
    runCheck(log).then(
      () => setStatus(`DONE in ${seconds(start)} s`),
      (error) => {
        const message = error instanceof Error ? error.message : String(error);
        console.log(`PHONE CHECK FAILED: ${message}`);
        setStatus(`FAILED: ${message}`);
      },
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
