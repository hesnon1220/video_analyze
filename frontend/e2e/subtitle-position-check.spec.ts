import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

test("independent subtitle rows, alignment, and ruby", async ({ page }) => {
  const id = process.env.E2E_POSITION_PROJECT;
  test.skip(!id, "需要獨立的測試專案");
  test.setTimeout(120000);
  await page.setViewportSize({ width: 1600, height: 1100 });
  const base = `/api/projects/${id}`;
  const get = async () => await (await page.request.get(`${base}/subtitles`)).json();

  await page.goto(`/#/projects/${id}/subtitles`);
  const video = page.getByTestId("subtitle-video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 60000 }).toBeGreaterThanOrEqual(1);
  const seek = async () => {
    await video.evaluate((v: HTMLVideoElement) => {
      v.pause();
      v.currentTime = 3;
    });
  };
  await seek();
  const upper = page.locator('.sub-event[data-row="0"] .sub-main');
  const lower = page.locator('.sub-event[data-row="1"] .sub-main');
  await expect(upper).toBeVisible();
  await expect(lower).toBeVisible();
  const stage = page.locator(".sub-stage");

  await page.getByTestId("subtitle-align-0-left").click();
  await page.getByTestId("subtitle-align-1-right").click();
  await page.getByTestId("subtitle-y-0").fill("25");
  await page.getByTestId("subtitle-y-1").fill("60");
  await expect.poll(async () => {
    const s = (await get()).settings;
    return [s.rows[0].align, s.rows[0].y, s.rows[1].align, s.rows[1].y];
  }).toEqual(["left", 0.25, "right", 0.6]);

  await expect.poll(async () => {
    const s = (await stage.boundingBox())!;
    const a = (await upper.boundingBox())!;
    const b = (await lower.boundingBox())!;
    return [
      Math.abs((a.x - s.x) / s.width - 0.025) < 0.02,
      Math.abs((s.x + s.width - b.x - b.width) / s.width - 0.025) < 0.02,
      Math.abs((a.y + a.height / 2 - s.y) / s.height - 0.25) < 0.02,
      Math.abs((b.y + b.height / 2 - s.y) / s.height - 0.6) < 0.02,
    ];
  }).toEqual([true, true, true, true]);

  const ruby = await page.locator(".sub-ruby-base").evaluateAll((elements) =>
    elements.map((element) => {
      const r = element.querySelector(".sub-ruby")!.getBoundingClientRect();
      const b = element.getBoundingClientRect();
      return {
        base: element.firstElementChild?.textContent + (element.children.length > 2 ? "…" : ""),
        reading: element.querySelector(".sub-ruby")!.textContent,
        dx: Math.abs((r.left + r.right) / 2 - (b.left + b.right) / 2),
        above: (r.top + r.bottom) / 2 < (b.top + b.bottom) / 2,
      };
    }),
  );
  expect(ruby.length).toBe(5);
  for (const item of ruby) {
    expect(item.dx).toBeLessThan(3);
    expect(item.above).toBe(true);
  }
  await stage.screenshot({ path: "test-results/subtitle-position.png" });

  const before = await get();
  const box = (await upper.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.waitForTimeout(500);
  await page.mouse.move(box.x + box.width / 2 + 100, box.y + box.height / 2 + 60, { steps: 5 });
  await page.mouse.up();
  await expect.poll(async () => (await get()).settings.rows[0].y).toBeGreaterThan(0.27);
  const after = await get();
  expect(after.settings.rows[0].x).toBeGreaterThan(0.025);
  expect(after.settings.rows[1]).toEqual(before.settings.rows[1]);

  await page.getByTestId("subtitle-align-0-center").click();
  await expect.poll(async () => {
    const s = (await stage.boundingBox())!;
    const a = (await upper.boundingBox())!;
    return Math.abs((a.x + a.width / 2) - (s.x + s.width / 2));
  }).toBeLessThan(4);
  await expect(page.getByTestId("subtitle-save-state")).toHaveText("已保存");

  await page.reload();
  await expect(page.getByTestId("subtitle-align-0-center")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("subtitle-align-1-right")).toHaveAttribute("aria-pressed", "true");

  await page.getByTestId("subtitle-layout").selectOption("bilingual");
  await expect(page.getByTestId("subtitle-position-1")).toContainText("翻譯");
  await page.getByTestId("subtitle-align-1-left").click();
  await page.getByTestId("subtitle-y-1").fill("75");
  await expect.poll(async () => (await get()).settings.rows[1].y).toBe(0.75);
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
  await seek();
  const translation = page.getByTestId("subtitle-preview-translation").first();
  await expect(translation).toBeVisible();
  await expect.poll(async () => {
    const s = (await stage.boundingBox())!;
    const t = (await translation.boundingBox())!;
    return Math.abs((t.x - s.x) / s.width - 0.025) < 0.02;
  }).toBe(true);

  await page.getByTestId("subtitle-layout").selectOption("single");
  await expect(page.getByTestId("subtitle-position-1")).toHaveCount(0);
  await page.getByTestId("subtitle-align-0-right").click();
  await expect.poll(async () => (await get()).settings.rows[0].align).toBe("right");

  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByTestId("subtitle-position-0").scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(2);
  await page.setViewportSize({ width: 1600, height: 1100 });

  await page.getByTestId("subtitle-layout").selectOption("double");
  await expect(page.getByTestId("subtitle-save-state")).toHaveText("已保存");
  await page.getByRole("button", { name: "返回人工審核" }).click();
  await expect(page.getByTestId("review-page")).toBeVisible();
});
