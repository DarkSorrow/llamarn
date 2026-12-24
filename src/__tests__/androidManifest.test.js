const { readFileSync } = require('fs');
const { join } = require('path');

// An app may only open a system library its manifest asks for. Without this entry every Android phone
// silently runs on the CPU, and the app still builds and works.
it('asks Android for the system OpenCL library', () => {
  const android = join(__dirname, '../../android');
  const gradle = readFileSync(join(android, 'build.gradle'), 'utf8');
  const manifestPath = gradle.match(/manifest\.srcFile\s+["'](.+?)["']/)?.[1] ?? 'src/main/AndroidManifest.xml';

  const manifest = readFileSync(join(android, manifestPath), 'utf8').replace(/<!--[\s\S]*?-->/g, '');
  const application = manifest.match(/<application[^>]*>([\s\S]*)<\/application>/)?.[1] ?? '';

  expect(application).toMatch(/<uses-native-library\s+android:name="libOpenCL\.so"\s+android:required="false"\s*\/>/);
});
