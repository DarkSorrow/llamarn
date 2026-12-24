import { test } from '@e2e-dev/mobile';
import { expect } from 'e2e';

// One tap runs the whole check and leaves the numbers on the screen. Also meant for hosted real
// phones (BrowserStack), so it uses nothing but the app itself.
test('the phone check runs to the end', async ({ app, device, platform, screen }) => {
  // Otherwise the test opens whatever build is still on the device.
  await device.installApp(undefined, { reinstall: true });
  await app.open();
  if (platform === 'android') {
    // The debug build asks for the nearby-devices permission shortly after the first launch.
    const allow = screen.getByRole('button', 'Allow');
    await expect(allow).toBeVisible({ timeout: 8_000 }).catch(() => {});
    if (await allow.isVisible()) {
      await allow.tap();
    }
  }
  await screen.getByRole('button', /phone check/i).tap();
  const done = /^(DONE|FAILED)/;
  const last = screen.getByText(done).or(screen.getByLabel(done)).first();
  await expect(last).toBeVisible({ timeout: 600_000 });
  await expect(last).toHaveText(/^DONE/);
});
