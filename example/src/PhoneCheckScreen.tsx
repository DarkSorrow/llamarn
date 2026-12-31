import { useEffect, useRef, useState } from 'react';
import { Image, Platform, ScrollView, StyleSheet, Text } from 'react-native';
import * as RNFS from '@dr.pogodin/react-native-fs';
import { initLlama, loadLlamaModelInfo } from '@novastera-oss/llamarn';

// Runs perf/cases.js, perf/dialogs.js, perf/tuning.js or perf/models.js by itself, for phones that are only available for a moment.
// Every line stays on the screen, and perf/run.py reads the PERF lines from the phone's log.

const runCases = require('../../perf/cases.js');
const runDialogs = require('../../perf/dialogs.js');
const runTuning = require('../../perf/tuning.js');
const runModels = require('../../perf/models.js');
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

const PHOTOS: Record<string, number> = {
  sign_fr_640: require('../../perf/pictures/sign_fr_640.jpeg'),
  sign_fr_1024: require('../../perf/pictures/sign_fr_1024.jpeg'),
  menu_ja_640: require('../../perf/pictures/menu_ja_640.jpeg'),
};
// As a camera saves them: 12 megapixels, one lying on its side, one HEIC.
const CAMERA_PHOTOS: Record<string, number> = {
  sign_fr_12mp: require('../../perf/pictures/sign_fr_12mp.jpeg'),
  sign_fr_sideways: require('../../perf/pictures/sign_fr_sideways.jpeg'),
  sign_fr_heic: require('../../perf/pictures/sign_fr_heic.photo'),
  receipt_fr_12mp: require('../../perf/pictures/receipt_fr_12mp.jpeg'),
};

const HUGGING_FACE = 'https://huggingface.co/ggml-org/cohere-transcribe-2.0-nano-GGUF/resolve/main';
const IMAGE_PART = 'https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-Qwen3.5-0.8B-Q8_0.gguf';
const LARGER = 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf';
// The same model with the part that guesses ahead.
const LARGER_MTP = 'https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf';
const SPEECH = 'cohere-transcribe-2.0-nano-Q8_0.gguf';
// perf/build_app.py packs one of the first three. The 2B one is what a normal iPhone build carries.
const MODELS = ['Qwen3.5-0.8B-Q4_0.gguf', 'Qwen3.5-0.8B-MTP-Q4_0.gguf', 'Qwen3.5-0.8B-Q4_K_M.gguf', 'Qwen3.5-2B-Q4_K_M.gguf'];

/** Says which code this app was built from. Written by perf/build_app.py, missing in any other build. */
function appId(): string {
  try {
    return (require('./app-id.json') as { id: string }).id.replace('llamarn-app-', '');
  } catch {
    return 'unknown';
  }
}

async function findModel(): Promise<string> {
  if (Platform.OS === 'ios') {
    for (const name of MODELS) {
      const path = `${RNFS.MainBundlePath}/${name}`;
      if (await RNFS.exists(path)) return path;
    }
    throw new Error('no model in the app');
  }
  for (const name of MODELS) {
    if (!(await RNFS.existsAssets(name))) continue;
    const path = `${RNFS.CachesDirectoryPath}/${name}`;
    if (!(await RNFS.exists(path))) await RNFS.copyFileAssets(name, path);
    return path;
  }
  throw new Error('no model in the app');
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
  else await RNFS.copyFileRes(`${uri}${name.slice(name.lastIndexOf('.'))}`, path);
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

/** Watches the screen's frames. The returned function stops it and gives the longest time between two in ms. */
function gapMs(): () => number {
  let [longest, last, running] = [0, Date.now(), true];
  const frame = () => {
    const now = Date.now();
    longest = Math.max(longest, now - last);
    last = now;
    if (running) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  return () => {
    running = false;
    return Math.max(longest, Date.now() - last);
  };
}

export type Check = 'cases' | 'dialogs' | 'talk' | 'tuning' | 'models';

async function runCheck(log: (line: string) => void, check: Check) {
  const report = (row: object) => {
    const line = `PERF ${JSON.stringify(row)}`;
    console.log(line);
    if (Platform.OS === 'ios') log(line); // a release build's console is not in an iPhone's log
  };
  log(`${phoneName()}, app ${appId()}`);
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
  report({ device: phoneName(), app: appId(), ram_mb: ram, chat_model: info.description });

  const gpuLayers = async () => {
    // On its first start an Android phone compiles its GPU kernels, and the library says 0 layers until then.
    for (start = Date.now(); info.gpuSupported && info.optimalGpuLayers === 0 && Date.now() - start < 60000;) {
      await new Promise<void>((next) => setTimeout(next, 500));
      info = await loadLlamaModelInfo(path);
    }
    if (info.optimalGpuLayers > 0) log(`GPU ready ${seconds(begin)} s after the start, layers ${info.optimalGpuLayers}`);
    return info.optimalGpuLayers;
  };
  const freeMB = async () => (await loadLlamaModelInfo(path)).availableMemoryMB;
  // A hosted phone is only there for 10 minutes. One more measurement may take a minute.
  const until = begin + 470000;
  if (check === 'models') {
    await gpuLayers();
    const photos: Record<string, string> = {};
    for (const name of ['sign_fr_12mp', 'receipt_fr_12mp']) photos[name] = await findAsset(CAMERA_PHOTOS[name]!, `${name}.jpeg`);
    const inApp = (file: string) => path.endsWith(file.slice(file.lastIndexOf('/')));
    await runModels({
      initLlama, photos, cpuMs, freeMB, until, log, report,
      find: async (file: string) => (inApp(file) ? path : findDownload(`https://huggingface.co/${file}`)),
      forget: async (file: string) => { if (!inApp(file)) await RNFS.unlink(`${RNFS.CachesDirectoryPath}${file.slice(file.lastIndexOf('/'))}`); },
      layers: async (file: string) => (await loadLlamaModelInfo(file)).optimalGpuLayers,
    });
    report({ done: true });
    return;
  }
  if (check === 'tuning') {
    const larger = async () => {
      start = Date.now();
      const file = await findDownload(LARGER_MTP);
      log(`larger model ready ${seconds(start)} s`);
      return file;
    };
    const photos: Record<string, string> = {};
    for (const [name, asset] of Object.entries(CAMERA_PHOTOS)) photos[name] = await findAsset(asset, `${name}.${name.endsWith('heic') ? 'photo' : 'jpeg'}`);
    const mmproj = runTuning.WHAT.includes('photos') ? await findDownload(IMAGE_PART) : null;
    await runTuning({ initLlama, chat: path, find: (file: string) => findDownload(`https://huggingface.co/${file}`), ios: Platform.OS === 'ios', photos, mmproj, larger, gpuLayers, cpuMs, gapMs, freeMB, until, log, report });
    report({ done: true });
    return;
  }

  if (check === 'talk') {
    // A hosted phone is only there for 10 minutes. Each conversation is reported when it is done, the important one
    // first, and a slow phone leaves out the rest.
    const play = async (talk: string, more: object = {}) =>
      (await runDialogs({ initLlama, chat: path, gpuLayers, cpuMs, freeMB, log, talk, ...more })).forEach(report);
    await play('after');
    if (Date.now() - begin < 240000 && info.description.includes('0.8B')) {
      const sign = 'sign_fr_12mp';
      await play('photo', { vision: { mmproj: await findDownload(IMAGE_PART) }, photos: { [sign]: await findAsset(CAMERA_PHOTOS[sign]!, `${sign}.jpeg`) } });
    }
    if (Date.now() - begin < 240000) await play('after-load');
    if (Date.now() - begin < 200000) {
      start = Date.now();
      const larger = await findDownload(LARGER);
      log(`larger model ready ${seconds(start)} s`);
      const layers = async () => (await loadLlamaModelInfo(larger)).optimalGpuLayers;
      await play('after', { chat: larger, gpuLayers: layers, prefix: '2B-' });
    }
    report({ done: true });
    return;
  }

  start = Date.now();
  const speech = { model: await findDownload(`${HUGGING_FACE}/${SPEECH}`), mmproj: await findDownload(`${HUGGING_FACE}/mmproj-${SPEECH}`) };
  const clips = [];
  for (const [name, ref] of Object.entries(REFS)) clips.push({ ...ref, name, path: await findAsset(CLIPS[name]!, `${name}.flac`) });
  const vision = info.description.includes('0.8B')
    ? { mmproj: await findDownload(IMAGE_PART), path: await findAsset(PICTURE, 'newspaper.jpeg') } : null;
  log(`image part, speech model and recordings ready ${seconds(start)} s`);

  const photos: Record<string, string> = {};
  if (check === 'dialogs') {
    for (const [name, asset] of Object.entries(PHOTOS)) photos[name] = await findAsset(asset, `${name}.jpeg`);
  }

  const rows: object[] = await (check === 'dialogs' ? runDialogs : runCases)({
    initLlama,
    chat: path,
    speech: { ...speech, clips },
    vision,
    photos,
    gpuLayers,
    cpuMs,
    freeMB,
    log,
  });
  rows.forEach(report);
  if (check === 'dialogs') {
    report({ done: true });
    return;
  }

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

export default function PhoneCheckScreen({ check = 'cases' }: { check?: Check }) {
  const [status, setStatus] = useState('Checking this phone, a few minutes…');
  const [lines, setLines] = useState<string[]>([]);
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const start = Date.now();
    const log = (line: string) => setLines((all) => [...all, line]);
    runCheck(log, check).then(
      () => setStatus(`DONE in ${seconds(start)} s`),
      (error) => {
        const message = error instanceof Error ? error.message : String(error);
        console.log(`PHONE CHECK FAILED: ${message}`);
        setStatus(`FAILED: ${message}`);
      },
    );
  }, [check]);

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
