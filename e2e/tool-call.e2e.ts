import { test } from '@e2e-dev/mobile';
import { expect } from 'e2e';

// Loads the bundled model (loadLlamaModelInfo + initLlama), sends a question with two tools, and
// needs a tool call that the native parser understood. Taps only: typing is unreliable on the emulator.
test('the model loads and calls a tool', async ({ app, device, platform, screen }) => {
  await device.installApp(undefined, { reinstall: true });
  await app.open();
  if (platform === 'android') {
    // The debug build asks for the nearby-devices permission shortly after the first launch.
    const allow = screen.getByRole('button', 'Allow');
    await expect(allow).toBeVisible({ timeout: 20_000 }).catch(() => {});
    if (await allow.isVisible()) {
      await allow.tap();
    }
  }
  await screen.getByRole('button', /go to model chat test/i).tap();
  await screen.getByText('Tools').tap();

  // Android first copies the 0.5 GB model out of the APK.
  const example = screen.getByText('Weather Example').or(screen.getByLabel('Weather Example')).first();
  await expect(example).toBeVisible({ timeout: 300_000 });
  await example.tap();
  // Send is inactive until the question is in the box, and a tap before that does nothing.
  const sent = screen.getByText(/^You$/).or(screen.getByLabel(/^You\b/)).first();
  for (let attempt = 0; attempt < 3 && !(await sent.isVisible()); attempt++) {
    await screen.getByLabel('Send').tap();
    await expect(sent).toBeVisible({ timeout: 10_000 }).catch(() => {});
  }
  const result = /Tool Response \(get_weather\)/;
  await expect(screen.getByText(result).or(screen.getByLabel(result)).first()).toBeVisible({ timeout: 240_000 });
});
