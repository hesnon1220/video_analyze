import { expect, test } from "@playwright/test";

test.use({ browserName: "firefox", actionTimeout: 10000, screenshot: "only-on-failure" });

test("subtitle layout, grouped tools, and batch dictionary", async ({ page }) => {
  const id = process.env.E2E_POSITION_PROJECT;
  test.skip(!id, "需要獨立的測試專案");
  await page.setViewportSize({ width: 1600, height: 1000 });
  const base = `/api/projects/${id}`;
  const get = async () => await (await page.request.get(`${base}/subtitles`)).json();

  await page.goto(`/#/projects/${id}/subtitles`);
  const video = page.getByTestId("subtitle-video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 60000 }).toBeGreaterThanOrEqual(1);

  // Simulate a rendered preview that includes an end card.
  await video.evaluate((v: HTMLVideoElement) => {
    Object.defineProperty(v, "duration", { configurable: true, get: () => 17 });
    Object.defineProperty(v, "currentTime", { configurable: true, get: () => 16, set: () => undefined });
  });
  await expect(page.getByTestId("subtitle-clock")).toHaveText("00:16.00 / 00:17.00");
  await video.evaluate((v: HTMLVideoElement) => {
    delete (v as any).duration;
    delete (v as any).currentTime;
    v.currentTime = 3;
  });

  const preview = page.locator(".sub-preview-panel");
  const side = page.locator(".sub-style");
  const list = page.locator(".sub-list-panel");
  const p = (await preview.boundingBox())!;
  const s = (await side.boundingBox())!;
  const l = (await list.boundingBox())!;
  expect(Math.abs(p.height - s.height)).toBeLessThan(3);
  expect(l.y - (p.y + p.height)).toBeLessThan(20);
  expect(await side.evaluate((e) => e.scrollHeight > e.clientHeight)).toBe(true);

  await page.getByTestId("subtitle-style-toggle").click();
  await expect(side).toBeHidden();
  expect((await preview.boundingBox())!.width).toBeGreaterThan(p.width + 200);
  await page.reload();
  await expect(side).toBeHidden();
  await page.getByTestId("subtitle-style-toggle").click();
  await expect(side).toBeVisible();

  for (const testId of ["subtitle-auto-open", "subtitle-import-open", "subtitle-add", "subtitle-annotation", "subtitle-karaoke", "subtitle-dictionary-open"]) {
    await expect(list.getByTestId(testId)).toBeVisible();
  }
  await list.getByTestId("subtitle-import-open").click();
  await expect(list.getByTestId("subtitle-import-panel")).toBeVisible();

  await list.getByTestId("subtitle-dictionary-open").click();
  const dictionary = page.getByTestId("subtitle-dictionary");
  await dictionary.getByRole("button", { name: "批次文字編輯" }).click();
  await dictionary.getByLabel("專案讀音字典").fill("私=わたし\n距離\tきょり\n削除=さくじょ");
  await dictionary.getByRole("button", { name: "切換為表格" }).click();
  await expect(dictionary.getByTestId("subtitle-dictionary-row")).toHaveCount(3);
  await dictionary.getByLabel("選取第 3 組讀音").check();
  await dictionary.getByRole("button", { name: /刪除選取/ }).click();
  await expect(dictionary.getByTestId("subtitle-dictionary-row")).toHaveCount(2);
  await dictionary.getByLabel("第 2 組讀音", { exact: true }).fill("きょりー");
  await dictionary.getByTestId("subtitle-dictionary-apply").click();

  await expect.poll(async () => {
    const d = await get();
    return [
      d.settings.reading_dict["私"],
      d.settings.reading_dict["距離"],
      Object.keys(d.settings.reading_dict).length,
      d.lyrics[0].words.some((w: any) => w.reading === "きょりー"),
      d.lyrics[1].words.some((w: any) => w.reading === "わたし"),
    ];
  }, { timeout: 30000 }).toEqual(["わたし", "きょりー", 2, true, true]);

  await expect(list.getByRole("heading", { name: "歌詞清單" })).toBeVisible();
  const heading = (await list.getByRole("heading", { name: "歌詞清單" }).boundingBox())!;
  expect(heading.height).toBeLessThan(35);
  const annotationLabel = (await list.locator(".sub-inline-field > span").boundingBox())!;
  expect(annotationLabel.width).toBeGreaterThan(annotationLabel.height);
  await list.locator(".sub-list-tools").scrollIntoViewIfNeeded();
  await page.screenshot({ path: "test-results/subtitle-layout-desktop.png" });

  await dictionary.getByRole("button", { name: "新增一組" }).click();
  await dictionary.getByLabel("第 3 組詞語", { exact: true }).fill("世界");
  await dictionary.getByLabel("第 3 組讀音", { exact: true }).fill("せかい");
  await expect.poll(async () => (await get()).settings.reading_dict["世界"]).toBe("せかい");
  await dictionary.getByRole("button", { name: "從現有字幕擷取讀音" }).click();
  await dictionary.getByRole("button", { name: "關閉" }).click();
  await expect(dictionary).toBeHidden();
  await page.reload();
  await list.getByTestId("subtitle-dictionary-open").click();
  await expect(dictionary.getByLabel("第 3 組詞語", { exact: true })).toHaveValue("世界");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(2);
  await page.getByTestId("subtitle-style-toggle").click();
  await expect(side).toBeHidden();
  await page.getByTestId("subtitle-style-toggle").click();
  await expect(side).toBeVisible();
  await page.screenshot({ path: "test-results/subtitle-layout-mobile.png", fullPage: true });
});
